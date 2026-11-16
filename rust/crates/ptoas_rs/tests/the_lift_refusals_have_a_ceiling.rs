// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//! Most of what the lift refuses, it refuses BY DESIGN -- so the tile-rs axis has
//! a ceiling, and it is far below the corpus.
//!
//! [SUPERSEDED 2026-11-11 -- kept for the derivation trail. The partition below is
//! of the OLD 60-artefact corpus and no class in it still has these counts; read the
//! RE-MEASURED 2026-11-11 block before the arithmetic, and see the note there for why
//! the class that dominated this table is now zero.]
//!
//! Measured 2026-11-09 over the three model corpora: 60 stored `.pto`, of which
//! the lift accepts 20 and refuses 40. Those 40 partition by MECHANISM, and the
//! partition is the point -- a bare refusal count reads like a backlog and most
//! of it is not one:
//!
//! ```text
//!  19  whole-kernel expansion, geometry from an emit-time knob   STRUCTURAL
//!   9  computed tile WRITTEN by several ops (one name, several values)  CONTRACT
//!   3  aic/aiv split pair                                        STRUCTURAL
//!   2  strided partition view                                    STRUCTURAL
//!   2  op not modelled                                           closable
//!   1  barrier over an in-place write                            CONTRACT
//!   1  computed tile read twice ACROSS an in-place write of it   CONTRACT
//! ```
//!
//! RE-MEASURED 2026-11-09, after `Tile` became `Copy` under an operator
//! authorisation to extend `tile_std`. The `Tile`-not-`Copy` class was 10 and is
//! now 7, re-tokened: "read twice" is no longer a refusal, because in PTO a
//! compute op reads its inputs and writes a NEW tile, so nothing was being
//! consumed. What survives is the half `Copy` cannot express -- a tile whose
//! CONTENTS CHANGE between its reads -- and that is a change to the KERNEL, not
//! to the lift.
//!
//! The lift went from 20 of 60 model artefacts to 23 and the ceiling is UNCHANGED
//! at 25/72 = 34.7%, because the kernels `Copy` unblocked were already going to be
//! counted by the two remaining closables. Worth recording that the first
//! relaxation looked much better: it reported 26 lifting and a 28/72 ceiling, and
//! three of those lifts were UNSAFE -- a tile written by several ops, which the
//! lift emits as several shadowed `let` bindings. The tighter condition took them
//! back. A ceiling that moves when a check is relaxed is a sign to re-derive the
//! check, not the ceiling.
//!
//! RE-MEASURED 2026-11-11, and this is the current reading. The corpus is now the
//! full 72 declared kernels (17 deepseek_v41 + 27 glm_5_3 + 28 kimi_k3), every one
//! of which has a stored `.pto` -- the `-12 have no .pto at all` line in the
//! arithmetic below is GONE, and with it the reason the old ceiling was 25. The
//! lift accepts 62 and refuses 10:
//!
//! ```text
//!   4  aic/aiv split pair                                         STRUCTURAL
//!   2  barrier over an in-place write                            CONTRACT
//!   4  op not modelled                                           closable
//! ```
//!
//! That is a partition of TEN, where 2026-11-09 partitioned FORTY. The entire
//! whole-kernel-expansion class (19), the strided-view class (2), the multi-write
//! class (9) and the read-twice class (1) are now ZERO -- closed, not reclassified,
//! which the `unclassified.is_empty()` assertion below is what actually proves. The
//! `by_class` map in a failure message is therefore sparse by design; a class that
//! stops appearing is this file working, not this file rotting.
//!
//! RE-MEASURED 2026-11-12, after `arith.ceildivsi` was implemented (AST variant,
//! parser arm, `MODELLED_OPS` entry, emitter arm producing `(l + r - 1) / r`, and
//! the five exhaustive `PtoOp` matches it forced). The lift count is UNCHANGED at
//! 62 -- `ceildivsi` did NOT convert to a lift, and the reason is the useful part:
//!
//! ```text
//!   4  aic/aiv split pair                                         STRUCTURAL
//!   2  barrier over an in-place write                            CONTRACT
//!   3  pto.trowargmax not modelled                               closable/op-model
//!   1  partition_view of a dynamic-shape tensor view             closable/dyn-shape
//! ```
//!
//! `attention_decode_k3_1x128` used to be `closable/op-model` and still refuses, so
//! the `closable` remainder for it was never one arrow deep. `ceildivsi` was the
//! FIRST refusal on that artefact and hiding at least two more behind it. With the
//! op modelled, the lift now reaches `%pto19 = pto.make_tensor_view %arg1, shape =
//! [%pto15, %pto12]`, whose row extent is `index_cast(fptosi(%pto13))` -- a RUNTIME
//! value. `windows::view_windows` needs `shape[0]` to resolve to a constant to size
//! the window (`len: r * c`), so it silently drops the view at its `let .. else
//! { continue }`, and the `partition_view` on it then hits the `None` arm. Proved
//! by substitution, not inference: replacing `%pto15` with a constant makes the
//! view register and the refusal move to `16x128 window of a 8x128 parent`, i.e.
//! past the view entirely. So this refusal is a PRE-EXISTING dynamic-shape
//! limitation that `ceildivsi` merely unmasked -- it is not a new wall and not a
//! regression. Two further walls sit behind it (`partial or dynamic v_col`).
//!
//! Worth keeping as the general lesson: a refusal that hides further refusals makes
//! its own class look like the whole remaining backlog. Closing one op moved the
//! `closable` count from 4 to 3 plus 1 differently-closable, not to 3.
//!
//! Two consequences the old note got backwards and this one records:
//!
//! 1. `op not modelled` was "down to the two topk kernels". It is not topk -- all
//!    three topk artefacts in the corpus now LIFT. It is `pto.trowargmax` (x3, one
//!    per model: argmax_v41_8x129280, argmax_glm53_1x154880, argmax_k3_1x163840).
//!    `arith.ceildivsi` (x1, attention_decode_k3_1x128) was named here as the
//!    fourth and has since been MODELLED -- see the 2026-11-12 re-measurement
//!    above, which also records why that did not lift the artefact. `trowargmax`
//!    still occurs nowhere in `ptoas_rs` or `tile_std`, so it is ABSENT rather
//!    than refused-by-design, which is exactly the `closable` definition.
//! 2. The four `aic-aiv` refusals are the SAME artefacts named as residual `C_b`
//!    work elsewhere: `gemm_i8_v41_1x5120x2304.pto`, `gemm_i8_v41_16x5120x2304.pto`,
//!    `gemm_f16_lmhead_v41_16x5120x12928.pto`, `gemm_f16_lmhead_v41_16x5120x16160.pto`.
//!    The i8 pair cannot be lifted by wiring anything, because `emit_module` calls
//!    `cross_core_pair(m)` and returns `Err` before emitting a byte whenever a
//!    module carries both a `KernelKind::Cube` and a `KernelKind::Vector` func.
//!    That is the structural refusal, and it is the correct one.
//!
//! The first relaxation's lesson is the one that applies here: this file went red
//! (2026-11-11) on `structural > closable * 2` with 4 vs 4, and the temptation was
//! to relax the ratio. The check was right to fire and wrong in what it asserted --
//! structural stopped dominating because the lift SUCCEEDED, which is the direction
//! the assertion was never written to allow. It is now `by_design > closable` plus a
//! hard `STRUCTURAL/expansion == 0`, so the regression the ratio was really guarding
//! (identical Rust for artefacts that differ) is asserted directly instead of via a
//! proxy that decays as the corpus grows.
//!
//! The arithmetic below is therefore re-derived rather than adjusted -- the `v_row` class is gone entirely (closed earlier the same day)
//! and `op not modelled` is down to the two topk kernels, which need four models
//! and a contract decision, not two arms. [SUPERSEDED 2026-11-11: see above -- the
//! op-model class is `pto.trowargmax` + `arith.ceildivsi`, not topk.]
//!
//! # Why the 19 are not a backlog
//!
//! Each is the expansion of ONE whole-kernel `__tile_*` call, and the call does
//! not determine the artefact: the tiling comes from an emit-time environment
//! knob, so several corpus artefacts are the same call at different geometries.
//! Lifting them would emit IDENTICAL Rust for files that differ -- a lift that is
//! not an inverse, which is the exact shape of defect this corpus exists to
//! catch. The refusal is the lift being right, and closing it would be a
//! regression wearing a KPI's clothes.
//!
//! The same argument already refused `mx4pk_v41_5120x2304` and was accepted
//! there, so this file records it once for the whole class rather than nineteen
//! times.
//!
//! # What that does to the ceiling
//!
//! RE-DERIVED 2026-11-11. The old table is kept below because the way it was wrong
//! is the lesson, but it must not be quoted: it read the corpus as 60 artefacts with
//! 12 having no `.pto`, and the corpus is now all 72 declared kernels with all 72
//! stored. Every line of it moved.
//!
//! The axis is NOT `C_b` any more, and that is the other thing the old table got
//! wrong by the time it was stale. `C_b` is `pto AND tile-rs / K` and it reads
//! **72/72 = 1.0** from the scorer, because it counts whether a `.rs` EXISTS beside
//! the `.pto`, not whether this lift produced it. The lift's own axis is the one this
//! file measures, and it is not a scored KPI at all -- which is precisely why it went
//! red unobserved: no gate compiles `ptoas_rs`.
//!
//! ```text
//! 72   declared kernels, all 72 with a stored .pto            (was: 72 declared, 60 stored)
//!  -0  have no .pto at all                                    (was: -12)
//!  -4  structural: aic/aiv split pair, unliftable by design   (was: -24)
//!  -2  contract: barrier over an in-place write               (was: -11)
//!  ----
//!  66  the ceiling if every closable refusal closes           = 91.7%
//!  62  the value today                                        = 86.1%
//! ```
//!
//! So the reachable headroom on this axis is **4 kernels**, and every one is a
//! missing op rather than a design limit: `pto.trowargmax` (x3) and `arith.ceildivsi`
//! (x1). The old table's headline -- "at most five kernels, already near a 34.7%
//! practical ceiling" -- is off by an order of magnitude in the practical ceiling and
//! is the single most misleading number this file carried. The shape claim the file
//! exists to defend survived the re-derivation; the arithmetic did not.
//!
//! [SUPERSEDED 2026-11-09 -- do not quote.]
//!
//! ```text
//! 72   declared kernels
//! -12  have no .pto at all, so there is nothing to lift
//! -24  structural: unliftable by design (19 + 3 + 2)
//! -11  declared-contract: needs an owner decision, not a session (10 + 1)
//! ----
//!  25  the ceiling if every closable refusal closes   = 34.7%
//!  36  the ceiling if the contracts open too          = 50.0%
//! ```
//!
//! [SUPERSEDED 2026-11-11: the reachable headroom is FOUR kernels, not five, and the
//! practical ceiling is 66/72 = 91.7%, not 34.7%. See the re-derived table above.]
//! So a session can move this axis by at most **five kernels**, and the honest
//! report of a 38.9% reading is that it is already near a 34.7% practical
//! ceiling, not a third of the way to 100%. This file exists so that arithmetic
//! is checked rather than remembered.
//!
//! # What it does NOT assert
//!
//! That the counts above are each correct in their classification -- the regexes
//! below key on wording the lift produces, and wording can drift. It asserts the
//! SHAPE: that the refusals are mostly by design rather than a backlog, and that
//! the closable remainder is small and made of ABSENT OPS rather than unmodelled
//! mechanisms. If a refusal's wording changes, this file goes red with an
//! unclassified count and the reader re-derives the partition, which is the intent.
//!
//! It does NOT assert that structural refusals outnumber closable ones, which it
//! did until 2026-11-11. That held while the whole-kernel-expansion class existed
//! (19 of 40); once the lift closed that class outright the ratio inverted to 4 vs 4
//! and the assertion went red in the GOOD-NEWS direction, which is a shape a gate
//! must not fire on. The dominance it was proxying is now asserted directly as
//! `by_design > closable` plus `STRUCTURAL/expansion == 0`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// `(regex-ish needle, class)`. First match wins, so order matters.
const CLASSES: [(&str, &str); 13] = [
    ("does exist, at the", "STRUCTURAL/expansion"),
    ("written in place by one of them", "CONTRACT/in-place"),
    ("different values", "CONTRACT/multi-write"),
    ("cube and vector halves", "STRUCTURAL/aic-aiv"),
    ("is not modelled", "closable/op-model"),
    ("elements apart in memory", "STRUCTURAL/strided-view"),
    ("window of a", "STRUCTURAL/strided-view"),
    ("partial or dynamic v_row", "closable/v_row"),
    ("cannot be dropped in", "CONTRACT/barrier"),
    // The two the 2026-11-10 attention work exposed, neither structural: a
    // `pto.tmov` refused because tile_std's only copy is a multiply by one
    // (a true move intrinsic would close it), and a fused row-broadcast over
    // an R x 1 column that `tile_row_expand_f32`'s 1x1 source cannot express.
    ("would lift to `tile_copy_f16`", "closable/tile-copy-f16"),
    ("genuine R x 1 column", "closable/row-broadcast"),
    // CEILING. Not the same limitation as `is not modelled`, and it must not be
    // folded into that count: the op IS modelled, the VIEW is dynamic. Closing it
    // means resolving a runtime row extent, or giving the lift a window it can
    // size without one -- a rather larger change than adding a parser arm. It
    // arrives here because `arith.ceildivsi` was the first refusal on this
    // artefact and was masking this one behind it.
    ("contiguous rank-2 tensor view", "closable/dyn-shape"),
    // MEASURED 2026-11-13. `pto.trowargmax` stopped being `not modelled`: it now
    // has an AST variant, a parser arm and an emitter arm -- and the emitter arm
    // REFUSES, because the tile API has no symbol that produces its destination.
    // The class therefore MOVED rather than shrank, and it must not be counted as
    // `closable/op-model` any more: the op is modelled, the DESTINATION is
    // unrepresentable. `tile_argmax_f32` returns an R x 1 u32 tile; the .pto
    // destination is an i32 1x8 block-winner tile. Element type, width and v_col
    // all disagree, and the i32-typed intrinsic takes GM pointers with no safe
    // wrapper. Closing this needs a new tile_std symbol or a different route to
    // the result -- not another parser arm, which is what the old label implied.
    ("has no tile-API lowering", "closable/op-model-typed-dst"),
];

fn bench() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench")
        .canonicalize()
        .expect("the bench must be reachable")
}

#[test]
fn the_refusals_are_mostly_structural_and_the_closable_remainder_is_small() {
    let exe = env!("CARGO_BIN_EXE_ptoas-rs");
    let out_dir = std::env::temp_dir().join("lift_ceiling_probe");
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut total = 0usize;
    let mut lifted = 0usize;
    let mut by_class: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unclassified: Vec<String> = Vec::new();

    for model in ["deepseek_v41", "glm_5_3", "kimi_k3"] {
        let dir = bench().join(model).join("pto");
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.extension().and_then(|e| e.to_str()) != Some("pto") {
                continue;
            }
            total += 1;
            let out = out_dir.join("probe.rs");
            let run = Command::new(exe).arg(&p).arg("-o").arg(&out).output().unwrap();
            let msg = format!(
                "{}{}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
            if !msg.contains("refused") {
                lifted += 1;
                continue;
            }
            match CLASSES.iter().find(|(needle, _)| msg.contains(needle)) {
                Some((_, class)) => *by_class.entry(class).or_default() += 1,
                None => unclassified.push(format!(
                    "{}: {}",
                    p.file_name().unwrap().to_string_lossy(),
                    msg.lines().last().unwrap_or("").chars().take(90).collect::<String>()
                )),
            }
        }
    }

    assert!(
        unclassified.is_empty(),
        "{} refusal(s) match no declared class. A refusal shape changed, or a new \
         one arrived; re-derive the partition in this file's note before trusting \
         the ceiling arithmetic in it.\n  {}",
        unclassified.len(),
        unclassified.join("\n  ")
    );
    // The corpus floor, so the gate cannot pass by finding nothing.
    assert!(
        total >= 55,
        "expected at least 55 stored model .pto, saw {total} -- a census over an \
         empty list satisfies every assertion below it"
    );

    let structural: usize = by_class
        .iter()
        .filter(|(k, _)| k.starts_with("STRUCTURAL"))
        .map(|(_, v)| *v)
        .sum();
    let contract: usize = by_class
        .iter()
        .filter(|(k, _)| k.starts_with("CONTRACT"))
        .map(|(_, v)| *v)
        .sum();
    let closable: usize = by_class
        .iter()
        .filter(|(k, _)| k.starts_with("closable"))
        .map(|(_, v)| *v)
        .sum();
    let refused = structural + contract + closable;

    // THE CLAIM, RE-DERIVED 2026-11-11. It used to read `structural > closable * 2`
    // and it went red -- not because anything regressed, but because the corpus
    // grew from 60 to 72 while the lift closed its whole-kernel-expansion class
    // outright (19 -> 0). A ratio that structural dominance used to satisfy now
    // asserts the opposite of the good news: structural stopped dominating because
    // it SUCCEEDED. The claim worth defending is the one the note spends its length
    // on, and it survives the re-measurement intact:
    //
    //   * the refusals are still mostly not-a-backlog: 6 of 10 are by-design
    //     (4 aic-aiv pairs + 2 barriers over in-place writes), and
    //   * the closable remainder is still small: 4. RE-DERIVED 2026-11-12, because
    //     the composition changed even though the count did not: 3 are ABSENT OPS
    //     (`pto.trowargmax` x3) and 1 is a dynamic-shape view, not an absent op.
    //     `arith.ceildivsi` was the fourth absent op; modelling it moved that
    //     artefact to a DIFFERENT closable wall rather than lifting it, so the
    //     "each is a missing table entry" claim is now one-quarter wrong and is
    //     corrected here rather than left to flatter the count.
    //
    // So the shape claim is kept as an absolute bound rather than a ratio, because
    // a ratio between two shrinking classes is unstable exactly when the work is
    // going well. `by_design > closable` is the same asymmetry stated in the form
    // the measurement can hold: whatever happens to the corpus size, a session
    // cannot make the by-design set smaller by landing kernels, so this only fails
    // if a by-design refusal actually becomes closable or vice versa.
    let by_design = structural + contract;
    assert!(
        by_design > closable,
        "by-design refusals ({by_design} = {structural} structural + {contract} \
         contract) no longer outnumber the closable ones ({closable}). Either a \
         class was mis-recorded -- check whether a by-design refusal became \
         genuinely closable, or a closable one became structural -- or this file's \
         ceiling arithmetic is stale again.\n  {by_class:?}"
    );
    // The expansion class is the one that must stay closed, and it is the specific
    // regression the old ratio was really guarding: if whole-kernel expansions come
    // back, the lift has started emitting identical Rust for artefacts that differ.
    assert_eq!(
        by_class
            .get("STRUCTURAL/expansion")
            .copied()
            .unwrap_or(0),
        0,
        "whole-kernel expansions are being refused again. That was 19 of 40 \
         refusals on 2026-11-09 and it is 0 now; if it is non-zero the lift has \
         regressed into refusing artefacts it used to invert, and several of the \
         refusals would emit IDENTICAL Rust for files that differ.\n  {by_class:?}"
    );
    assert!(
        closable <= 8,
        "{closable} closable refusals, up from the 2 remaining on 2026-11-09. That \
         is good news and makes this file's ceiling wrong: re-measure it.\n  \
         {by_class:?}"
    );
    assert_eq!(
        lifted + refused,
        total,
        "every .pto must either lift or refuse; {lifted} + {refused} != {total}"
    );
}
