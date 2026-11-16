// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//! The two topk kernels are not four missing arms, and `tile_gather_f32` is a trap.
//!
//! `topk_v41_1x384_k6` and `router_sigmoid_topk_k3_1x896_k16` are the last two
//! lift refusals a census called "closable by a session". Each refuses naming ONE
//! op, and each needs FOUR modelled before it lifts: `pto.tci`, `pto.textract`,
//! `pto.tgather` and `pto.tsort32`. A refusal reports the first blocker it
//! reaches, not the set, so a census built from refusal text understates this --
//! the same understatement that made an 8-member `v_row` class worth 4.
//!
//! Measured 2026-11-09, that work is not four wirings:
//!
//! ```text
//! pto.textract   tile_slice_f32              exists, correct shape        WIRING
//! pto.tci        __tile_arith_progression_i32  extern only, no wrapper    NEW WRAPPER
//! pto.tsort32    __tile_sort32_f32             extern only, no wrapper    NEW WRAPPER
//! pto.tgather    tile_gather_f32             EXISTS AND IS THE WRONG OP   CONTRACT
//! ```
//!
//! # The trap
//!
//! `tile_gather_f32` is an INDEXED ROW GATHER -- `<N, M, D>(src: Tile<M, D>,
//! indices: *const u32) -> Tile<N, D>`, "gather from (M, D) at positions". The
//! `pto.tgather` these kernels carry is the MASK-PATTERN form:
//!
//! ```text
//! pto.tgather ins(%pto5, {maskPattern = #pto.mask_pattern<P1010>} : ...)
//! ```
//!
//! which the PTO emitter documents as "extracts a sub-tile per the 4-bit mask
//! pattern attribute" -- lane selection by a static mask, with no index operand at
//! all. Lifting the mask form to `tile_gather_f32` would emit an indexed gather
//! where the artefact does a lane mask: a different program that compiles, runs,
//! and is wrong. The name matches and the operation does not.
//!
//! That is the third instance of this shape in one day -- the quantize `scale`
//! operand, where a scalar `Muls` and a broadcast divide are different programs;
//! the M=1 i8 gemm, where the padding the refusal invites yields a duplicate; and
//! this. In all three the cheap-looking fix is available, named plausibly, and
//! computes something else.
//!
//! # Resolved 2026-11-13: the four ops landed, and both kernels lift
//!
//! RE-DERIVED. The claim this file used to make -- that the mask-pattern gather
//! has no tile-API equivalent, so these two kernels are not session-closable at
//! any effort and the session-reachable ceiling is 23/72 -- is now FALSIFIED by
//! measurement, not by argument.
//!
//! `tile_gather_mask_f32<R, C, C2>(src, mask)` now exists at `tile_std/src/
//! tile.rs:3926` and takes the pattern as a lambda, so the trap described above
//! is expressed rather than approximated. All four ops are in `parser.rs`'s
//! `MODELLED_OPS` (`pto.tci`, `pto.textract`, `pto.tgather`, `pto.tsort32`) and
//! all four emitted wrappers exist at column 0. Measured 2026-11-13, both
//! artefacts now lift with **exit 0, 0 unmodelled ops**:
//!
//! ```text
//! topk_v41_1x384_k6            -> coverage 20 modelled op(s), 0 unmodelled
//! router_sigmoid_topk_k3_...   -> coverage 27 modelled op(s), 0 unmodelled
//! ```
//!
//! The lift of the k3 router is a real program, not a shape match: it emits
//! `tile_arith_progression_i32`, `tile_sort32_f32`, `tile_gather_mask_f32` and
//! `tile_extract_f32`, and every one of those generics matches its declared
//! signature. **Partial work did not bank nothing** -- closing the four ops
//! closed both kernels, which is exactly the outcome the old tripwire said must
//! be re-checked rather than assumed.
//!
//! The tests below are kept, because they still hold and they are what would
//! catch a regression: the artefacts still carry the MASK form, and
//! `tile_gather_f32` is still the indexed gather and still the wrong op.

use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the rust tree must be reachable")
}

fn read(rel: &str) -> String {
    let p = root().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

const TOPK: [&str; 2] = [
    "bench/deepseek_v41/pto/topk_v41_1x384_k6.pto",
    "bench/kimi_k3/pto/router_sigmoid_topk_k3_1x896_k16.pto",
];

/// Both kernels carry the MASK form, which is what makes the existing wrapper wrong.
#[test]
fn both_topk_artefacts_use_the_mask_pattern_gather_and_not_an_indexed_one() {
    for rel in TOPK {
        let t = read(rel);
        assert!(
            t.contains("pto.tgather"),
            "{rel}: no `pto.tgather`. If the emitter stopped producing it, this \
             file's whole argument about the wrong wrapper is moot -- re-derive."
        );
        assert!(
            t.contains("maskPattern"),
            "{rel}: `pto.tgather` without a `maskPattern` attribute. If it now \
             takes an index operand, `tile_gather_f32` may be the RIGHT wrapper \
             after all and these kernels become session-closable."
        );
    }
}

/// The wrapper that exists takes indices, not a mask. That is the trap, asserted.
#[test]
fn the_existing_gather_wrapper_takes_indices_so_it_is_a_different_operation() {
    let ts = read("crates/tile_std/src/tile.rs");
    let i = ts
        .find("pub fn tile_gather_f32")
        .expect("tile_gather_f32 must still exist; if it was removed, the trap is \
                 gone and so is this test's subject");
    let sig = &ts[i..i + ts[i..].find('{').unwrap_or(400)];
    assert!(
        sig.contains("indices"),
        "`tile_gather_f32` no longer takes `indices`. If it became a mask-pattern \
         form, it is now the correct wrapper for what these artefacts carry -- \
         delete this file and wire it.\n{sig}"
    );
    assert!(
        !sig.contains("mask"),
        "`tile_gather_f32` now mentions a mask. Check whether it expresses the \
         pattern form; if so these two kernels are closable.\n{sig}"
    );
}

/// All four ops were needed together, and closing them closed both kernels.
///
/// Re-derived 2026-11-13. This test used to assert the four ops were all
/// UNMODELLED, as a tripwire: the first one to land was to fire it. All four
/// landed, it fired, and the re-check it demanded was done -- **both artefacts
/// now lift**. So the assertion is inverted to pin the measured outcome, and a
/// payment-side guard keeps it honest: if an op is ever removed from
/// `MODELLED_OPS`, this fails rather than quietly passing.
#[test]
fn each_topk_artefact_needs_all_four_ops_and_all_four_are_now_modelled() {
    let parser = read("crates/ptoas_rs/src/parser.rs");
    let needed = ["pto.tci", "pto.textract", "pto.tgather", "pto.tsort32"];
    for rel in TOPK {
        let t = read(rel);
        let present: Vec<&str> = needed.iter().copied().filter(|op| t.contains(op)).collect();
        assert_eq!(
            present.len(),
            needed.len(),
            "{rel} carries only {present:?} of {needed:?}. The set shrank, so the \
             'all four together' claim needs re-deriving -- it may now be fewer."
        );
    }
    // Measured 2026-11-13: all four are in `MODELLED_OPS`, and both artefacts
    // lift with exit 0 and 0 unmodelled ops. This is the re-check the old
    // tripwire asked for, and it came out the other way.
    let modelled: Vec<&str> = needed
        .iter()
        .copied()
        .filter(|op| parser.contains(&format!("\"{op}\"")))
        .collect();
    assert_eq!(
        modelled.len(),
        needed.len(),
        "only {modelled:?} of {needed:?} are still modelled. A topk op was removed \
         (or renamed) in `parser.rs`, so the two artefacts this file measures must \
         have gone back to refusing -- re-run them before trusting `C_b`."
    );
}
