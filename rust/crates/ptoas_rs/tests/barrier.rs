// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//! `pto.barrier`: why it is droppable, and the two cases where it is not.
//!
//! The lift refused every artifact carrying a barrier -- 814 instances, the
//! single most common op in the corpus -- on the grounds that
//! `__tile_pipe_barrier` sits at the `tile_std` crate root rather than in the
//! `tile_std::tile` glob, and that "whether a tile-API kernel needs an
//! explicit barrier at all is UNVERIFIED, so emitting nothing would be a guess
//! that happens to compile".
//!
//! Both halves of that are now settled, and the second one the other way
//! round: emitting a barrier CALL would be the guess. `mlir_to_pto` deletes
//! those calls, so one could never survive a recompile back to PTO.
//!
//! The tests below pin the premises rather than restate them, because each is
//! a fact about another crate's source or about checked-in artifacts, and
//! either can move without this crate noticing.
//!
//! What is deliberately NOT claimed: that `ptoas --enable-insert-sync`
//! reconstructs every barrier. `mlir_to_pto.rs` says the opposite for one
//! pattern, and `ptoas` is not on this machine. The rule needs no such claim --
//! it asks only whether an ordering survives into the generated Rust.
//!
//! # The precondition this file used to sit behind, and how it was cleared
//!
//! Three tests below used to be RED on every run, and none of them for the
//! reason its name suggests. Each perturbed the fixture in a way that broke the
//! rms-norm FUSION pattern the fixture is built around
//! (`tmul -> trowsum -> tmuls -> tadds -> tsqrt -> trecip -> trowexpand -> tmul`,
//! `barriered_e.pto` lines 27-44). Once the pattern no longer fuses, the chain
//! emits op by op and its `pto.tsqrt` (line 35) reaches the emitter as a
//! standalone unary op -- where it is refused, because `tile_std` exports no
//! `tile_sqrt_*` wrapper at any dtype.
//!
//! Measured 2026-11-12, by intervention rather than by reading: the baseline
//! lifts (1552 bytes), and each of the three patched forms then refused with
//! the SAME message --
//! `` `pto.tsqrt` would lift to `tile_sqrt_f32`, and tile_std exports no
//! `tile_sqrt_*` wrapper at any dtype ``. Deleting that one `pto.tsqrt` line
//! exposes the NEXT one instead --
//! `` `pto.trecip` would lift to `tile_recip_f32`, and tile_std exports no
//! `tile_recip_*` wrapper at any dtype ``. So this is a TWO-wrapper gap.
//!
//! CLEARED THE SAME DAY, and the fix was not to add wrappers. Two distinct
//! causes sat behind the shared symptom:
//!
//!   * `a_load_after_a_store_blocks_the_barrier_drop` and
//!     `barrier_in_a_region_is_still_decided_by_the_function` were asking real
//!     questions whose PERTURBATIONS were wrong. Both injected their op into
//!     the middle of the fused chain -- and `fuse::try_rms_norm` matches its
//!     eight ops by exact index (`ops[i + 1]`, `ops[i + 2]`, ...), so any
//!     insertion breaks the match. Re-anchored on the artifact's store, which
//!     sits AFTER the chain, both now reach the refusal they were written for.
//!     No assertion was relaxed.
//!
//!   * `a_blocker_inside_a_region_is_reported_before_the_region_itself` was
//!     asking a real question and found a REAL DEFECT. Its loop-wrapped
//!     store-then-reload LIFTED, dropping the barrier. `barrier_blocker`'s
//!     same-view store/load exemption is sound only for straight-line code: the
//!     recursion rebuilds its `stored` vector per region, so a loop-CARRIED
//!     dependency (iteration N+1's load reading iteration N's store) was
//!     indistinguishable from a program-ordered one. Fixed in `emitter.rs` by
//!     threading an `in_loop` flag through the region recursion, so the
//!     exemption applies only outside loops.
//!
//! A third false premise is worth recording, because it was the reason a test
//! passed for the wrong reason: this file asserted that an `scf.for` body
//! refuses. It does not -- it linearizes to `while lv_r < 1 { ... }`. The
//! region form that genuinely refuses is `scf.if` (`the tile-API lift has no
//! conditional form`), and that is what
//! `barrier_in_a_region_is_still_decided_by_the_function` now uses.
//!
//! The wrappers remain deliberately NOT added: `tile_std` is excluded from this
//! workspace (nightly-only `#![no_core]`), so a wrapper added there cannot be
//! compiled, let alone proven to lower to a device result, and a
//! claimed-and-unproven capability is exactly what the campaign's anti-gaming
//! rule forbids. `assert_not_wrapper_gap` below stays in place so the gap can
//! never silently stand in for a barrier answer again.
//!
//! One measurement note that cost a detour: the multi-line `reload` literal
//! that this file used to build looked like it should inject a
//! backslash-continued line, but Rust's `\`-newline elision collapses it to a
//! SINGLE well-formed PTO line. Reconstructing that string with a literal
//! backslash instead produces malformed PTO and a different refusal
//! (`malformed ins/outs in pto.tload`), which is not this test's mechanism.
//! Confirm a perturbation parses the way the test builds it before drawing a
//! conclusion from it.

use ptoas_rs::convert_pto_to_rust;

/// Fail loudly, and by name, when a refusal is the `sqrt`/`recip` wrapper gap
/// rather than the barrier question the calling test meant to ask.
///
/// This is a precondition check, not an expectation: it asserts nothing about
/// what the lift SHOULD do. It only refuses to let a missing `tile_std` wrapper
/// masquerade as a barrier result -- which is how three tests in this file were
/// failing silently on every run before 2026-11-12, before their perturbations
/// were re-anchored off the fused chain (see the module header).
fn assert_not_wrapper_gap(err: &str) {
    for stem in ["tile_sqrt_", "tile_recip_"] {
        assert!(
            !err.contains(stem),
            "this refusal is the tile_std wrapper gap (`{stem}`), NOT the barrier \
             question this test asks. The perturbation broke the fixture's rms-norm \
             fusion, so `pto.tsqrt`/`pto.trecip` reached the emitter standalone. See \
             the module header; the wrappers cannot be added from here. Refusal was: \
             {err}"
        );
    }
}

/// Fixtures live beside this test rather than at repository-root-relative
/// paths. The ported version read four separate trees of the repository these
/// files came from -- a test that asserts premises about someone else's layout
/// fails for reasons that have nothing to do with the premises.
fn read(rel: &str) -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/barrier")
        .join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display()))
}

/// The forward emitter, which is in this workspace.
fn emitter_source() -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rspto_emit/src/mlir_to_pto.rs");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display()))
}

// ─── The premises ───────────────────────────────────────────────────────────

/// PREMISE 1: the forward emitter DELETES `__tile_pipe_barrier` lines.
///
/// This is what makes a barrier inexpressible rather than merely awkward to
/// import. If `mlir_to_pto` grows an arm that emits `pto.barrier` for the
/// call, the lift could preserve barriers and should -- this test is how that
/// becomes visible instead of silently making the drop lossy.
#[test]
fn the_forward_emitter_still_deletes_barrier_calls() {
    let src = emitter_source();
    // The skip is a `continue` guard listing the lines that produce no PTO.
    let guard = src
        .find("|| line.contains(\"__tile_pipe_barrier\")")
        .map(|i| &src[i..(i + 400).min(src.len())]);
    assert!(
        guard.is_some(),
        "mlir_to_pto no longer skips `__tile_pipe_barrier` lines; if it now EMITS \
         a barrier for them, the Rust lift can preserve barriers and this crate's \
         decision to drop them needs revisiting"
    );
    assert!(
        guard.unwrap().contains("continue"),
        "the `__tile_pipe_barrier` line is matched but no longer `continue`d: {:?}",
        guard.unwrap()
    );
}

/// PREMISE 2: a barrier-free PTO file still yields AscendC WITH barriers.
///
/// The end-to-end evidence that the sync is manufactured below this level,
/// read from two checked-in artifacts rather than from a comment: the tile-API
/// Rust kernel makes no barrier call, its PTO has no `pto.barrier`, and the
/// `ptoas` output beside it has several `pipe_barrier`.
#[test]
fn ptoas_inserts_sync_into_a_barrier_free_module() {
    let rust_kernel = read("tile_softmax_kernel.rs");
    assert_eq!(
        rust_kernel.matches("pipe_barrier").count(),
        0,
        "the example kernel now calls a barrier; it is no longer evidence that \
         a barrier-FREE kernel gets sync inserted"
    );

    let pto = read("tile_softmax.pto");
    assert_eq!(
        pto.matches("pto.barrier").count(),
        0,
        "the example's PTO now carries barriers; same loss of evidence"
    );

    let cpp = read("tile_softmax.pto.cpp");
    let inserted = cpp.matches("pipe_barrier(").count();
    assert!(
        inserted > 0,
        "the ptoas output for a barrier-free module has no `pipe_barrier`, which \
         would mean the sync is NOT manufactured downstream"
    );
    // 2026-11-01: 1 PIPE_ALL + 4 PIPE_V.
    assert!(
        inserted >= 5,
        "only {inserted} barriers inserted (was 5 on 2026-11-01)"
    );
}

// ─── The consequence ────────────────────────────────────────────────────────

/// The four fully-modelled barriered artifacts lift, barriers and all.
#[test]
fn a_barriered_artifact_lifts_and_emits_no_barrier_call() {
    for rel in [
        "barriered_e.pto",
        "barriered_f.pto",
        "barriered_g.pto",
        "barriered_k.pto",
    ] {
        let src = read(rel);
        assert!(
            src.contains("pto.barrier"),
            "{rel} has no barrier, so it cannot test the barrier decision"
        );
        let rust = convert_pto_to_rust(&src).unwrap_or_else(|e| panic!("{rel}: {e}"));
        assert!(
            !rust.contains("barrier"),
            "{rel}: the lift emitted a barrier call, which `mlir_to_pto` would \
             delete on the way back:\n{rust}"
        );
    }
}

// ─── The two blockers, each proven able to fire ─────────────────────────────
//
// ONE blocker, since 2026-11-09: the in-place clause was retired as false and
// its test now pins the relaxation instead. The survivor does fire on the
// corpus -- bm_rmsnorm_8_5120 refuses on it today, having previously refused on
// the in-place clause ahead of it -- and is also perturbed below, because a
// corpus instance can disappear with one generator change.

/// An in-place tile write does NOT block the drop, and once did.
///
/// RETIRED PREMISE, 2026-11-09. The clause said `ins(%x, ...) outs(%x)` is two
/// PTO ops sharing storage that "does not appear in the lifted Rust at all", so
/// a barrier ordering it has nothing to be carried by. It is the opposite:
/// `pto.tadd ins(%a, %b) outs(%a)` lifts to `let a = tile_add_f32(a, b);`, whose
/// initializer READS THE PREVIOUS BINDING. Rust `let` shadowing is positional
/// and the emitter walks the ops in PTO order into one flat statement list, so
/// the dependency is in the value graph -- the strongest case for dropping the
/// barrier rather than an exception to it.
///
/// This test now pins the relaxation, because the same false premise had been
/// written down in three places (here, the multi-write refusal, and the
/// `the_last_tier` tier list) and each one had to be retired separately.
///
/// What is NOT claimed: that a re-emission allocates the same buffers.
/// `mlir_to_pto` allocates per value, so this chain would ask for one tile per
/// accumulate where the original reused one. That is a capacity property of the
/// `.tile` -> `.pto` arm, not an ordering the Rust fails to carry.
#[test]
fn an_in_place_write_no_longer_blocks_the_barrier_drop() {
    let src = read("barriered_e.pto");
    assert!(convert_pto_to_rust(&src).is_ok(), "baseline must lift");

    // The GAIN multiply, which sits AFTER the fused chain. Perturbing the
    // chain's own opening square instead (`outs(%pto8)` -> `outs(%pto2)`) is
    // what this test used to do, and it no longer isolates the question: it
    // breaks the rms-norm fusion pattern, so the chain emits op by op and the
    // artifact refuses on `pto.tsqrt` having no `tile_sqrt_*` wrapper. The old
    // perturbation only looked clean because the in-place blocker fired ahead of
    // that. Measured 2026-11-09.
    let gain = src
        .lines()
        .find(|l| l.contains("pto.tmul ins(%pto16, %pto5"))
        .expect("the artifact has the gain multiply")
        .to_string();
    let patched = src.replace(&gain, &gain.replace("outs(%pto17 :", "outs(%pto16 :"));
    assert_ne!(patched, src, "the perturbation did not apply");

    let rs = convert_pto_to_rust(&patched)
        .expect("an in-place write is no longer a barrier blocker");
    // The dependency the retired clause claimed was lost: the new binding's
    // initializer names the old one.
    assert!(
        rs.contains("let t16 = tile_mul_f32::<1, 4096>(t16, t5);"),
        "the in-place write must lift to a self-reading shadowed binding, which \
         is what carries the ordering: \n{rs}"
    );
}

/// A `pto.tload` after a `pto.tstore` blocks the drop.
///
/// That ordering goes through raw pointers, which the lifted Rust's value
/// graph does not model, so dropping the barrier between them would drop the
/// only thing expressing it.
#[test]
fn a_load_after_a_store_blocks_the_barrier_drop() {
    let src = read("barriered_e.pto");
    assert!(convert_pto_to_rust(&src).is_ok(), "baseline must lift");

    // Re-load the output view after storing to it. `%pto19` is the output
    // partition view and `%pto15` a spare tile, so the shapes differ -- which
    // does not matter here, because the refusal must happen before any shape
    // check on the load.
    //
    // The fixture's OWN store is repeated ahead of the reload. That is not
    // decoration: `fuse::try_rms_norm` matches its eight ops by exact index
    // (`ops[i + 1]`, `ops[i + 2]`, ...), so inserting anything into the middle
    // of the chain breaks the match, the chain emits op by op, and `pto.tsqrt`
    // reaches the emitter standalone -- where it is refused for the unrelated
    // `tile_sqrt_*` wrapper gap recorded in the module header. Appending the
    // store AFTER the chain leaves the fusion intact and asks the barrier
    // question this test is actually about. Measured 2026-11-12: with only the
    // reload, the refusal is the wrapper gap; with the store repeated first, it
    // is the real `pto.tload`/`pto.tstore` message.
    let store = src
        .lines()
        .find(|l| l.contains("pto.tstore"))
        .expect("the fixture stores")
        .trim()
        .to_string();
    let load = src
        .lines()
        .find(|l| l.contains("pto.tload ins(%pto1 "))
        .expect("the artifact loads through an input partition view")
        .trim()
        .to_string();
    let reload = load.replace("ins(%pto1 ", "ins(%pto19 ");
    assert_ne!(reload, load, "the load perturbation did not apply");

    let patched = src.replace(
        "    return",
        &format!("    {store}\n    {reload}\n    return"),
    );
    assert_ne!(patched, src, "the perturbation did not apply");

    let err = convert_pto_to_rust(&patched)
        .expect_err("a load after a store must block the barrier drop");
    assert_not_wrapper_gap(&err);
    assert!(
        err.contains("pto.tload") && err.contains("pto.tstore"),
        "the refusal does not name the store/load pair: {err}"
    );
}

/// Two stores block the drop as well -- the store-to-store ordering is the
/// same raw-pointer hazard as store-then-load.
#[test]
fn a_second_store_blocks_the_barrier_drop() {
    let src = read("barriered_e.pto");
    let store = src
        .lines()
        .find(|l| l.contains("pto.tstore"))
        .expect("the artifact has a store")
        .to_string();
    let patched = src.replace(&store, &format!("{store}\n{store}"));
    assert_ne!(patched, src, "the perturbation did not apply");

    let err =
        convert_pto_to_rust(&patched).expect_err("a second store must block the barrier drop");
    assert!(
        err.contains("pto.tstore"),
        "the refusal does not name the second store: {err}"
    );
}

/// A blocker INSIDE a region is found, and reported ahead of the region.
///
/// This is the test that gives `barrier_blocker`'s recursion into `scf.for` and
/// `scf.if` something to prove. The regions always refuse, so the recursion
/// looks like dead code -- a mutant that disabled it killed nothing. But the two
/// orders are distinguishable: the blocker is computed over the whole function
/// BEFORE any op is emitted, so a function with top-level barriers and a blocker
/// inside a loop refuses with the BLOCKER's message if the recursion runs, and
/// with the `scf.for` message if it does not.
///
/// The discriminator was an in-place write until 2026-11-09, when that clause
/// was retired as false (see `an_in_place_write_no_longer_blocks_the_barrier_drop`).
/// It is now the surviving clause: a `pto.tload` from a view a `pto.tstore` in
/// the same region already wrote, which goes through raw pointers and is a real
/// ordering the Rust cannot carry.
#[test]
fn a_blocker_inside_a_region_is_reported_before_the_region_itself() {
    let src = read("barriered_e.pto");
    // The artifact's one store, which sits after the chain and after all eight
    // barriers. Wrapping an op that precedes them would not discriminate: the
    // emit loop would reach the region first and refuse on it either way.
    let store = src
        .lines()
        .find(|l| l.contains("pto.tstore ins(%pto17"))
        .expect("the artifact has one store")
        .to_string();
    // The same store followed by a LOAD from the view it just wrote, both
    // wrapped in a loop. The function keeps its eight top-level barriers, all
    // of them ahead of the region.
    let load = src
        .lines()
        .find(|l| l.contains("pto.tload ins(%pto1 "))
        .expect("the artifact loads through a partition view")
        .to_string();
    let reload = load.replace("ins(%pto1 ", "ins(%pto19 ");
    assert_ne!(reload, load, "the load perturbation did not apply");
    let wrapped = format!(
        "    scf.for %r = %c0 to %c1 step %c1 {{\n    {}\n    {}\n    }}",
        store.trim(),
        reload.trim(),
    );
    let patched = src.replace(&store, &wrapped);
    assert_ne!(patched, src, "the perturbation did not apply");

    let err = convert_pto_to_rust(&patched).expect_err("neither form of this lifts");
    assert_not_wrapper_gap(&err);
    assert!(
        err.contains("%pto19") && err.contains("pto.tstore"),
        "the store-then-load inside the `scf.for` was not found -- the blocker did \
         not recurse into the region, and refused on the region instead: {err}"
    );
}

/// The decision is made per FUNCTION, and a region cannot hide a blocker.
///
/// `barrier_blocker` recurses into `scf.for` and `scf.if` bodies, so a blocker
/// nested in a region still refuses the whole function.
///
/// RETARGETED 2026-11-12 to `scf.if`, and the premise it used to rest on is
/// worth recording because it was false. This test wrapped a chain op in
/// `scf.for` and asserted the refusal named the region. But an `scf.for` body
/// IS lifted -- it linearizes to `while lv_r < 1 { ... }` -- so there is no
/// region refusal to observe, and the assertion was passing only because the
/// wrapped op broke rms-norm fusion and the resulting standalone `pto.tsqrt`
/// was refused for the `tile_sqrt_*` wrapper gap instead. An `scf.if` is the
/// region form that genuinely refuses (`the tile-API lift has no conditional
/// form`), so it is what this test uses now. What has NOT changed: the point is
/// still that the refusal names the region rather than silently certifying a
/// body the decision never looked at.
#[test]
fn barrier_in_a_region_is_still_decided_by_the_function() {
    let src = read("barriered_e.pto");
    // Wrap the artifact's store in a conditional. The store sits AFTER the
    // rms-norm chain, so fusion is untouched: `fuse::try_rms_norm` matches its
    // eight ops by exact index, and wrapping an op INSIDE the chain would
    // de-fuse it and expose the unrelated wrapper gap instead.
    let store = src
        .lines()
        .find(|l| l.contains("pto.tstore ins(%pto17"))
        .expect("the artifact has one store")
        .to_string();
    let wrapped = format!("    scf.if %c0 {{\n    {}\n    }}", store.trim());
    let patched = src.replace(&store, &wrapped);
    assert_ne!(patched, src, "the perturbation did not apply");

    let err = convert_pto_to_rust(&patched).expect_err("an scf.if body is not lifted");
    assert_not_wrapper_gap(&err);
    assert!(
        err.contains("scf.if"),
        "expected the region refusal, got: {err}"
    );
}
