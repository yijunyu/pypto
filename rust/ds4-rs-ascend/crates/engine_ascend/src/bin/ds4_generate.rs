// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//! Minimal end-to-end generation for DeepSeek-V4-Flash on the engine_ascend decode
//! surface: tokenize a prompt, prefill, greedy-decode, and stream text out.
//!
//!   ds4_generate <model.gguf> [--prompt "..."] [--max N] [--raw]
//!
//! CPU by default (weights streamed from the GGUF mmap — slow but any size).
//! With the `ascend` feature and `DS4_DEVICE_ELF` set, the proven kernels run on
//! the NPU (device 0). This is the "serving" core the controller plans for.

use anyhow::{bail, Result};
use engine_ascend::decode_runner::{DecodeRunner, DecodeSession};
use engine_ascend::sampling::argmax;
use engine_core::gguf::{GgufFile, MetaValue};
use engine_core::tokenizer::{StreamingDecoder, Vocab};
use std::io::Write as _;
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model = String::new();
    let mut prompt = "Give me a short introduction to large language models.".to_string();
    let mut max_new = 64usize;
    let mut raw = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                prompt = args.get(i).cloned().unwrap_or_default();
            }
            "--max" => {
                i += 1;
                max_new = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(64);
            }
            "--raw" => raw = true,
            s if !s.starts_with("--") => model = s.to_string(),
            other => bail!("unknown flag {other}"),
        }
        i += 1;
    }
    if model.is_empty() {
        bail!("usage: ds4_generate <model.gguf> [--prompt \"...\"] [--max N] [--raw]");
    }
    let path = Path::new(&model);

    // Detect architecture from the GGUF header and route accordingly.
    let g = GgufFile::open(path)?;
    let arch = match g.get_meta("general.architecture") {
        Some(MetaValue::String(s)) => s.clone(),
        _ => "deepseek".to_string(),
    };
    eprintln!("[ds4_generate] architecture: {arch:?}");

    match arch.as_str() {
        "glm5-next" | "glm-dsa" | "glm_moe_dsa" | "kimi-k3" | "laguna" => {
            run_glm5(path, &g, &arch, &prompt, max_new, raw)
        }
        a if a.starts_with("deepseek") => run_ds4(path, &g, &prompt, max_new, raw),
        _ => bail!("unsupported architecture {arch:?}"),
    }
}

/// DS4 decode path — the original DecodeRunner pipeline.
fn run_ds4(path: &Path, g: &GgufFile, prompt: &str, max_new: usize, raw: bool) -> Result<()> {
    let vocab = Vocab::from_gguf(g)?;
    let sp = vocab.special_tokens()?;

    let mut ids: Vec<i32> = Vec::new();
    ids.push(sp.bos);
    if raw {
        ids.extend(vocab.encode(prompt).into_iter().map(|t| t as i32));
    } else {
        ids.push(sp.user);
        ids.extend(vocab.encode(prompt).into_iter().map(|t| t as i32));
        ids.push(sp.assistant);
        ids.push(sp.think_end);
    }

    let runner = DecodeRunner::open(path, 256)?;
    let mut sess = DecodeSession::new(&runner);
    #[cfg(feature = "ascend")]
    if let Ok(elf) = std::env::var("DS4_DEVICE_ELF") {
        let ids = engine_ascend::decode_runner::env_device_ids();
        sess.install_devices(Path::new(&elf), &ids)?;
        eprintln!(
            "[ds4_generate] NPU offload: {:?} on chips {:?}",
            sess.offloaded_by(),
            ids
        );
    }

    eprintln!(
        "[ds4_generate] prefill {} prompt tokens (max_new={max_new})…",
        ids.len()
    );
    let t0 = std::time::Instant::now();
    sess.prefill(&ids)?;
    eprintln!("[ds4_generate] prefill done in {:.1}s", t0.elapsed().as_secs_f64());

    let mut dec = StreamingDecoder::new(&vocab);
    let mut out = std::io::stdout();
    let mut next = argmax(sess.logits());
    let mut n = 0usize;
    let g0 = std::time::Instant::now();
    while n < max_new {
        if next == sp.eos {
            break;
        }
        let piece = dec.push(next as u32);
        print!("{piece}");
        out.flush().ok();
        sess.step(next)?;
        next = argmax(sess.logits());
        n += 1;
    }
    print!("{}", dec.flush());
    println!();
    let dt = g0.elapsed().as_secs_f64();
    eprintln!(
        "[ds4_generate] {n} tokens in {:.1}s ({:.3} tok/s)",
        dt,
        n as f64 / dt.max(1e-9)
    );
    Ok(())
}

/// GLM-5 / Kimi-K3 decode path — uses glm5_stream infrastructure.
/// With `DS4_DEVICE_ELF` set, rms_norm and matvec ops dispatch to the NPU.
fn run_glm5(path: &Path, g: &GgufFile, arch: &str, prompt: &str, max_new: usize, raw: bool) -> Result<()> {
    use engine_core::dispatch::KernelDispatcher;
    use engine_core::glm5_ref::DefaultsGlm5;
    use engine_core::glm5_stream::{generate_greedy_kv_dispatched, ShardedGguf};

    let vocab = Vocab::from_gguf(g)?;
    let is_k3 = arch == "kimi-k3";
    let sp = if is_k3 {
        vocab.special_tokens_k3()?
    } else {
        vocab.special_tokens_glm()?
    };

    let sg = ShardedGguf::open(path)?;
    let mut cfg = DefaultsGlm5::from_gguf(sg.meta_gguf())?;
    sg.fixup_config(&mut cfg);
    eprintln!(
        "[ds4_generate] {} model: hidden={}, layers={}, vocab={}, experts={}",
        if is_k3 { "K3" } else { "GLM" },
        cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size, cfg.n_routed_experts
    );

    // Build prompt tokens — GLM and K3 use different chat templates.
    let mut ids: Vec<usize> = Vec::new();
    if sp.bos >= 0 {
        ids.push(sp.bos as usize);
    }
    if raw {
        ids.extend(vocab.encode(prompt).into_iter().map(|t| t as usize));
    } else if is_k3 {
        // K3 chat: <|open|>message role="user"<|sep|> text <|close|>message<|sep|>
        //          <|end_of_msg|> <|open|>message role="assistant"<|sep|>
        //          <|open|>response<|sep|>
        let open = sp.user as usize;      // <|open|>
        let sep = sp.dsml as usize;       // <|sep|>
        let close = sp.assistant as usize; // <|close|>
        let end_of_msg = vocab.token_id("<|end_of_msg|>") as usize;
        ids.push(open);
        ids.extend(vocab.encode("message role=\"user\"").into_iter().map(|t| t as usize));
        ids.push(sep);
        ids.extend(vocab.encode(prompt).into_iter().map(|t| t as usize));
        ids.push(close);
        ids.extend(vocab.encode("message").into_iter().map(|t| t as usize));
        ids.push(sep);
        ids.push(end_of_msg);
        ids.push(open);
        ids.extend(vocab.encode("message role=\"assistant\"").into_iter().map(|t| t as usize));
        ids.push(sep);
        ids.push(open);
        ids.extend(vocab.encode("response").into_iter().map(|t| t as usize));
        ids.push(sep);
    } else {
        // GLM chat: [gMASK] <|user|> text <|assistant|> [</think>]
        if sp.user >= 0 {
            ids.push(sp.user as usize);
        }
        ids.extend(vocab.encode(prompt).into_iter().map(|t| t as usize));
        if sp.assistant >= 0 {
            ids.push(sp.assistant as usize);
        }
        if sp.think_end >= 0 {
            ids.push(sp.think_end as usize);
        }
    }

    // Set up NPU offload if DS4_DEVICE_ELF is available.
    let dispatch: Option<Box<dyn KernelDispatcher>> = {
        #[cfg(feature = "ascend")]
        {
            if let Ok(elf) = std::env::var("DS4_DEVICE_ELF") {
                let ids = engine_ascend::decode_runner::env_device_ids();
                let d = engine_ascend::dispatcher::AscendDispatcher::new(
                    engine_core::dispatch::CpuDispatcher,
                ).with_devices(std::path::Path::new(&elf), &ids)?;
                eprintln!(
                    "[ds4_generate] NPU offload: {:?} on chips {:?}",
                    d.offloaded_by(),
                    ids
                );
                Some(Box::new(d) as Box<dyn KernelDispatcher>)
            } else {
                None
            }
        }
        #[cfg(not(feature = "ascend"))]
        { None }
    };

    eprintln!(
        "[ds4_generate] prefill {} prompt tokens (max_new={max_new})…",
        ids.len()
    );
    let t0 = std::time::Instant::now();
    let tokens = generate_greedy_kv_dispatched(
        &ids, max_new, &cfg, &sg, true,
        dispatch.as_ref().map(|b| &**b),
    )?;
    let prefill_done = t0.elapsed().as_secs_f64();

    let mut dec = StreamingDecoder::new(&vocab);
    let mut out = std::io::stdout();
    let mut n = 0usize;
    for &tok in &tokens {
        if tok as i32 == sp.eos {
            break;
        }
        print!("{}", dec.push(tok as u32));
        out.flush().ok();
        n += 1;
    }
    print!("{}", dec.flush());
    println!();
    eprintln!(
        "[ds4_generate] {n} tokens in {:.1}s ({:.3} tok/s)",
        prefill_done,
        n as f64 / prefill_done.max(1e-9)
    );
    Ok(())
}
