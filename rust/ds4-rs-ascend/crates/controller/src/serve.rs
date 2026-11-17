// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//! Single-stream serving: open the model once and generate. This is the actual
//! decode surface (`engine_ascend::decode_runner`) the controller plans for — the
//! planned multi-chip split is the throughput path and is not yet wired, so this
//! runs on device 0 (weights resident if they fit host RAM, else SSD-streamed).

use anyhow::{bail, Result};
use engine_ascend::decode_runner::{DecodeRunner, DecodeSession};
use engine_ascend::sampling::argmax;
use engine_core::gguf::{GgufFile, MetaValue};
use engine_core::tokenizer::{StreamingDecoder, Vocab};
use std::io::Write as _;
use std::path::Path;

/// Read `general.architecture` from a GGUF header, defaulting to `"deepseek"`.
fn gguf_arch(g: &GgufFile) -> String {
    match g.get_meta("general.architecture") {
        Some(MetaValue::String(s)) => s.clone(),
        _ => "deepseek".to_string(),
    }
}

/// True when the architecture string identifies a GLM-family or K3 model that
/// should be served through `glm5_stream` rather than the DS4 `DecodeRunner`.
fn is_glm_family(arch: &str) -> bool {
    matches!(
        arch,
        "glm5-next" | "glm-dsa" | "glm_moe_dsa" | "kimi-k3" | "laguna"
    )
}

/// Serve `model`. With `prompt`, answer it once; otherwise read prompts from
/// stdin until EOF. `max_new` bounds tokens generated per prompt.
pub fn run(model: &Path, prompt: Option<&str>, max_new: usize) -> Result<()> {
    let g = GgufFile::open(model)?;
    let arch = gguf_arch(&g);
    eprintln!("detected architecture: {arch:?}");

    if is_glm_family(&arch) {
        run_glm5(model, &g, &arch, prompt, max_new)
    } else if arch.starts_with("deepseek") {
        run_ds4(model, &g, prompt, max_new)
    } else {
        bail!(
            "engine_ascend: unsupported architecture {arch:?}; expected deepseek*, \
             glm5-next, glm-dsa, glm_moe_dsa, kimi-k3, or laguna"
        )
    }
}

/// DS4 serve path — the original `DecodeRunner` pipeline.
fn run_ds4(model: &Path, g: &GgufFile, prompt: Option<&str>, max_new: usize) -> Result<()> {
    let vocab = Vocab::from_gguf(g)?;
    let sp = vocab.special_tokens()?;

    eprintln!("\nloading DS4 model for single-stream serve…");
    if std::env::var("DS4_SSD_STREAM").is_err() {
        std::env::set_var("DS4_SSD_STREAM", "1");
    }
    let runner = DecodeRunner::open(model, 256)?;

    let generate = |text: &str| -> Result<()> {
        // DS4 chat wrap: BOS, User turn, the prompt, Assistant, close </think>.
        let mut ids = vec![sp.bos, sp.user];
        ids.extend(vocab.encode(text).into_iter().map(|t| t as i32));
        ids.push(sp.assistant);
        ids.push(sp.think_end);

        let mut sess = DecodeSession::new(&runner);
        #[cfg(feature = "ascend")]
        if let Ok(elf) = std::env::var("DS4_DEVICE_ELF") {
            let ids = engine_ascend::decode_runner::env_device_ids();
            sess.install_devices(Path::new(&elf), &ids)?;
        }
        sess.prefill(&ids)?;

        let mut dec = StreamingDecoder::new(&vocab);
        let mut out = std::io::stdout();
        let mut next = argmax(sess.logits());
        for _ in 0..max_new {
            if next == sp.eos {
                break;
            }
            print!("{}", dec.push(next as u32));
            out.flush().ok();
            sess.step(next)?;
            next = argmax(sess.logits());
        }
        print!("{}", dec.flush());
        println!();
        Ok(())
    };

    match prompt {
        Some(p) => generate(p)?,
        None => {
            use std::io::BufRead as _;
            eprintln!("interactive — type a prompt and press Enter (Ctrl-D to exit):");
            for line in std::io::stdin().lock().lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                generate(&line)?;
            }
        }
    }
    Ok(())
}

/// GLM-5 / Kimi-K3 serve path — uses `glm5_stream::generate_greedy_kv` directly.
/// CPU-only inference through engine_core's hybrid KDA+MLA pipeline, bypassing
/// the DS4-specific `DecodeRunner` and `ComposedModelWeights`.
fn run_glm5(model: &Path, g: &GgufFile, arch: &str, prompt: Option<&str>, max_new: usize) -> Result<()> {
    use engine_core::glm5_ref::DefaultsGlm5;
    use engine_core::glm5_stream::{generate_greedy_kv, ShardedGguf};

    let vocab = Vocab::from_gguf(g)?;
    let is_k3 = arch == "kimi-k3";
    let sp = if is_k3 {
        vocab.special_tokens_k3()?
    } else {
        vocab.special_tokens_glm()?
    };

    eprintln!(
        "\nloading {} model for single-stream serve…",
        if is_k3 { "K3" } else { "GLM-family" }
    );
    let sg = ShardedGguf::open(model)?;
    let mut cfg = DefaultsGlm5::from_gguf(sg.meta_gguf())?;
    sg.fixup_config(&mut cfg);
    eprintln!(
        "  hidden_size={}, layers={}, vocab={}, experts={}",
        cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size, cfg.n_routed_experts
    );

    let generate = |text: &str| -> Result<()> {
        let mut ids: Vec<usize> = Vec::new();
        if sp.bos >= 0 {
            ids.push(sp.bos as usize);
        }
        if is_k3 {
            // K3 chat: <|open|>message role="user"<|sep|> text <|close|>message<|sep|>
            //          <|end_of_msg|> <|open|>message role="assistant"<|sep|>
            //          <|open|>response<|sep|>
            let open = sp.user as usize;
            let sep = sp.dsml as usize;
            let close = sp.assistant as usize;
            let end_of_msg = vocab.token_id("<|end_of_msg|>") as usize;
            ids.push(open);
            ids.extend(vocab.encode("message role=\"user\"").into_iter().map(|t| t as usize));
            ids.push(sep);
            ids.extend(vocab.encode(text).into_iter().map(|t| t as usize));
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
            // GLM chat wrap: [gMASK] (if present), <|user|>, text, <|assistant|>
            if sp.user >= 0 {
                ids.push(sp.user as usize);
            }
            ids.extend(vocab.encode(text).into_iter().map(|t| t as usize));
            if sp.assistant >= 0 {
                ids.push(sp.assistant as usize);
            }
            if sp.think_end >= 0 {
                ids.push(sp.think_end as usize);
            }
        }

        let tokens = generate_greedy_kv(&ids, max_new, &cfg, &sg, true)?;

        let mut dec = StreamingDecoder::new(&vocab);
        let mut out = std::io::stdout();
        for &tok in &tokens {
            if tok as i32 == sp.eos {
                break;
            }
            print!("{}", dec.push(tok as u32));
            out.flush().ok();
        }
        print!("{}", dec.flush());
        println!();
        Ok(())
    };

    match prompt {
        Some(p) => generate(p)?,
        None => {
            use std::io::BufRead as _;
            eprintln!("interactive — type a prompt and press Enter (Ctrl-D to exit):");
            for line in std::io::stdin().lock().lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                generate(&line)?;
            }
        }
    }
    Ok(())
}
