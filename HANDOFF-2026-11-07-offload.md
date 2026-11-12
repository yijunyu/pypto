# Handover — pypto → rspto migration coverage lane (2026-11-07)

> **The next session runs on a DIFFERENT MACHINE and reaches these files over
> `ssh studio`.** Every path below is absolute and is a path *on studio*. Do not
> assume a working directory, do not assume a scratchpad, and do not assume any
> `/private/tmp/...` path still exists — the previous session's scratchpad is
> gone with it. Nothing in this handover depends on it; everything regenerable
> is marked with the command that regenerates it.
>
> This file lives at the repository root, which the project's own
> `/Users/yijun/pypto-fork/.claude/rules/documentation.md` forbids for markdown
> (only `/docs`, plus `KNOWN_ISSUES.md` and `README.zh-CN.md`). It is here
> because the handover was asked for here. It is **not** gitignored — see
> "Do not touch" — so do not let it into a commit.

---

## 1. What this lane is

A FlashRSI coverage campaign measuring the pypto → rspto migration: how many of
DeepSeek V4.1's, GLM 5.3's and Kimi K3's declared kernels are rewritten
**through the rspto codegen**, with every emitted artefact a product of that
codegen and never hand-edited.

The campaign definition, goal block, gates, ladder, anti-gaming rules and the
full per-iteration record already exist. **Read them rather than re-deriving
them:**

| What | Absolute path on studio |
| --- | --- |
| Campaign config: goal, G1 gate, open questions, per-iteration measurements, known harness defects | `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/config.json` |
| Status claims (one JSON record per kernel per change; latest wins) | `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/manifest.jsonl` |
| Latest score | `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/reports/epoch1.json` and `.md` |
| Trend, one row per measurement | `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/reports/progress.tsv` |
| Campaign B's KPI definitions and ladder | `/Users/yijun/.claude/skills/flashrsi-kernel-coverage/references/kpi-pto-models.md` |
| The skill itself (`flashrsi spec` / `flashrsi go` semantics) | `/Users/yijun/.claude/skills/flashrsi-kernel-coverage/SKILL.md` |

**The iteration traces are the real narrative. Read 0006 and 0007 before
touching the emitter** — they carry the measurements, the design reasons and
two corrections of my own earlier claims:

- `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/traces/0004/the_w8a8_intrinsic_has_no_pto_arm_and_one_commit_broke_eighteen_kernels.md`
  — the `f352b3d86` fallout. **Its central claim is retracted in a CORRECTION
  section appended at the bottom of the same file.** Read that section or you
  will inherit the wrong model.
- `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/traces/0005/the_gates_all_ran_one_way.md`
- `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/traces/0006/the_pto_route_had_four_quant_matvecs_and_not_the_one_this_corpus_uses.md`
- `/Users/yijun/flagos/coverage/campaigns/pto-models-rolling/traces/0007/the_chunked_variant_needed_no_chunking.md`

`fg` from the user means `flashrsi go`: keep iterating, print the goal/KPI/
progress block every iteration, stop only on goal met, budget spent, or
genuinely blocked. There is **no iteration budget** (`max_iterations: null`) and
the goal is `continuing: true`, so "budget spent" cannot occur.

## 2. Where it stands

```
C_m = 7/72 = 9.7%    C_s=9.7%  C_b=0.0%  L=9.7%  T=90.3%   [7 evidence errors]
trend   i1:7 -> i4:7 -> i5:7 -> i6:7 -> i7:7
check   exit 1 — CONTINUING GOAL, not holding
```

Repo: `/Users/yijun/pypto-fork`, branch `rust-scaffold`, HEAD
`a56b29c26c0d4a0c115d42905bf51021401f2c95`.

Iterations 6 and 7 did real work and moved the KPI by zero, for one reason
only: **the work is done and the bookkeeping is blocked.** All 18 `w8a8`
kernels across two scored corpora now emit PTO and all 18 assemble:

```
rspto:  EMIT 18 / REFUSE 0   (before iteration 6: 0 / 18)
ptoas:  ASM-OK 18 / FAIL 0   (before iteration 6: 0 / 18)
```

They cannot be *recorded* because `evidence.artifact` in the campaign manifest
is a **repo-relative path**, and landing the artefacts means writing
`/Users/yijun/pypto-fork/rust/bench/{glm_5_3,kimi_k3}/pto/**`, which is the
blocked owner decision of §5.

## 3. What I was about to do next

**`rope_v41_8x64` needs a strided load.** `__tile_load_f32` takes no stride, so
the interleaved halves of the rotary pair cannot be addressed. The work is in
`/Users/yijun/pypto-fork/rust/crates/**`, which is inside G1, and it needs **no
owner decision** — it is the only substantial unblocked edit left that I had
identified. Start there.

Two things that look like alternatives and are not:

- **Device verification of the 18 w8a8 kernels is blocked by the same decision,
  not by host availability.** The device route reads artefacts from the repo, so
  it cannot run until they land. (Device is reachable: ssh alias `910b` →
  `101.245.76.149`, user `root`; the bare IP fails, use the alias. Host
  `opencompass-01`, aarch64, 2× Ascend910B2, CANN 8.5.2.)
- **The `_gm_f32` chunking** is already done — iteration 7. Do not redo it.

If you want more unblocked surface after rope, the honest reading is that the
remaining mechanisms are owner-gated; say so and name them rather than
inventing an iteration.

## 4. Files and commands that matter

### The one file iterations 6–7 changed

`/Users/yijun/pypto-fork/rust/crates/rspto_emit/src/mlir_to_pto.rs`
(+455 lines, uncommitted). What was added:

- `"__tile_matvec_w8a8_f32"` and `"__tile_matvec_w8a8_gm_f32"` in
  `KNOWN_INTRINSICS` — this list is a **hard refusal gate**
  (`reject_unknown_intrinsics`), which is why nothing was ever silently dropped.
- `translate_matvec_w8a8_pto(line, act_in_gm, ctx, func, ops)` — one body for
  both spellings; its doc comment is long on purpose and explains the A5
  `tinsert` constraint, the deferral, and why the arithmetic deliberately is
  *not* algebraically simplified.
- `emit_w8a8_matvec_loops(...)` — the AIV-grid row loop.
- `PendingW8a8Matvec`, `ctx.pending_w8a8_matvecs`,
  `ctx.w8a8_matvec_result_stored_inline`.
- An intercept in `translate_store`, beside the two that already existed for
  blocked matmul and blocked silu_mul.
- A refusal at the end of the body loop if any pending record survives the
  function — the arm emits nothing at its own call site, so an unstored result
  would otherwise vanish.

### Build and measure (studio, from `/Users/yijun/pypto-fork`)

```bash
# ALWAYS source this first and pass the job counts explicitly.
# Both are 2 on this box. Never use bare --parallel, -j, or pytest -n auto.
source /Users/yijun/pypto-fork/.claude/skills/testing/load-env.sh

cd /Users/yijun/pypto-fork/rust
cargo build -p rspto -j "$PYPTO_BUILD_JOBS"          # binary: rust/target/debug/rspto
cargo test  -p rspto_emit -j "$PYPTO_BUILD_JOBS"     # expect 194 passed, 0 failed
```

Regenerate the 18 `.pto` and assemble them (this replaces anything that was in
the dead scratchpad; `OUT` can be any writable directory):

```bash
cd /Users/yijun/pypto-fork/rust
OUT=/tmp/w8a8-pto; mkdir -p "$OUT"
for f in bench/glm_5_3/tile/*.tile bench/kimi_k3/tile/*.tile; do
  grep -q matvec_w8a8 "$f" || continue
  b=$(basename "$f" .tile)
  ./target/debug/rspto "$f" -o "$OUT/$b.pto" || echo "REFUSE $b"
done
cd "$OUT" && for f in *.pto; do
  ptoas --enable-insert-sync "$f" -o "${f%.pto}.cpp" || echo "ASM-FAIL $f"
done
# Expected today: 18 emitted, 18 assembled, no output from either loop.
```

`ptoas` is at `/Users/yijun/.local/bin/ptoas`.

### Gates

```bash
# Python gates — run from the repo ROOT or the paths do not resolve.
cd /Users/yijun/pypto-fork && uvx pytest rust/tests/ -q
#   EXPECTED: 8 failed, 261 passed, 10 skipped.  All 8 are REAL, PRE-EXISTING
#   defects this lane found and deliberately left for the owner (§5). Do not
#   "fix" them by editing the tests.

# Corpus gates
cd /Users/yijun/pypto-fork/rust
cargo test -p rspto --test bench_corpus_matches_its_emitter  -j "$PYPTO_BUILD_JOBS"  # 4 passed
cargo test -p rspto --test v41_corpus_matches_its_emitter    -j "$PYPTO_BUILD_JOBS"  # 3 passed
cargo test -p rspto --test glm53_corpus_matches_its_emitter  -j "$PYPTO_BUILD_JOBS"  # 1 passed, 2 failed
cargo test -p rspto --test k3_corpus_matches_its_emitter     -j "$PYPTO_BUILD_JOBS"  # 1 passed, 2 failed
```

`glm53` and `k3` fail with `emits, but no .pto is recorded` and a corpus-size
mismatch. That message is the *post-iteration-6* wording; before it they said
`rspto refuses it, but a .pto is checked in`. The inversion is the progress.

### Scoring and the progress block

```bash
SK=/Users/yijun/.claude/skills/flashrsi-kernel-coverage
C=/Users/yijun/flagos/coverage/campaigns/pto-models-rolling
cd "$C"
python3 $SK/scripts/coverage_models.py scan --repo /Users/yijun/pypto-fork \
  --json /Users/yijun/flagos/coverage/corpus/pto-models-rolling-e1.json
python3 $SK/scripts/coverage_models.py report \
  --corpus /Users/yijun/flagos/coverage/corpus/pto-models-rolling-e1.json \
  --manifest manifest.jsonl --json reports/epoch1.json --md reports/epoch1.md --check
python3 $SK/scripts/progress.py show  --campaign "$C" --iteration N
python3 $SK/scripts/progress.py check --campaign "$C"
```

`report` needs `--corpus`; running it without a fresh `scan` exits 2 rather
than let a stale number be quoted. **Re-run, never infer** — and print the
block from the script, never retyped.

## 5. Uncommitted and half-finished

Nothing is committed. `git status` on `rust-scaffold`:

| State | Path (relative to `/Users/yijun/pypto-fork`) | Whose |
| --- | --- | --- |
| M | `rust/crates/rspto_emit/src/mlir_to_pto.rs` | iterations 6–7, G1-writable |
| M | `rust/bench/shapes/gen_kimi_k3.py` | iteration 4, G1-writable |
| M | `rust/bench/kimi_k3/tile/kda_{q,k,v}_k3_1x8192_k7168.tile` | iteration 4, **via its generator** |
| ?? | `rust/tests/test_bench_manifest_artefacts.py` | iteration 1, G1-writable |
| ?? | `rust/tests/test_bench_manifest_records_every_artefact.py` | iteration 5, G1-writable |
| M | `rust/ds4-rs-ascend/crates/engine_core/src/hyper_connection.rs` | **B23 lane, OUTSIDE G1, not this lane's** |
| M | `rust/ds4-rs-ascend/crates/engine_core/examples/glm53_block0.rs` | **B23 lane, OUTSIDE G1** |
| M | `rust/ds4-rs-ascend/crates/engine_core/examples/prefill_kda.rs` | **B23 lane, OUTSIDE G1** |

Re-run the G1 audit any time:

```bash
cd /Users/yijun/pypto-fork && git status --porcelain | while read st f; do
  case "$f" in
    rust/crates/*|rust/bench/shapes/*|rust/tests/*|rust/lint/*|.pre-commit-config.yaml)
       echo "G1-writable      $f";;
    rust/bench/*/tile/*) echo "via-generator    $f";;
    *) echo "OUTSIDE G1       $f";;
  esac
done
```

### Three owner decisions, all blocking the floor from rising

Posed in full in `config.json` under `gates.G1_open_question`. In short:

1. **May regenerated corpus outputs and manifest writes land?**
   `rust/bench/*/{pto,ascendc}/**` and `rust/bench/*/manifest.json` appear in
   **neither** of G1's lists — not writable, not rejected. One write of
   `rust/bench/{glm_5_3,kimi_k3}/pto/**` would clear all **7** evidence errors,
   replace **4** artefacts that compute a different kernel from their own
   `.tile`, and move **11** kernels `tiled` → `static-verified` (`L` 9.7% →
   25.0%). Recording Kimi K3's seven absent manifest rows would take `T` 90.3%
   → 100%. All of that is the shape of a gaming move, which is why no previous
   iteration took it unilaterally. **Do not take it unilaterally either.**
2. **Whether to land the k3 rope generator fix** (proven on device at
   iteration 3, still unlanded).
3. **The six manifest repairs** iteration 5's gate names: 1 glm_5_3 orphan
   `.pto`, 7 kimi_k3 tile rows, 11 engine probes, 5 totals corrections.

### A harness defect found at iteration 6 — recorded, not exploited

`/Users/yijun/.claude/skills/flashrsi-kernel-coverage/scripts/coverage_models.py`,
lines ~320–331: both artefact checks are guarded on `path.is_file()`. An
evidence record whose `artifact` path **was never there** satisfies neither
branch, nothing else inspects it, and `--check` exits 0 — at every rung,
including `verified`. Absence reads as innocence, in the one direction that
inflates a score.

At iteration 6 this would have let 11 fabricated `static-verified` records move
`L` from 9.7% to 25.0% and clear all 7 evidence errors with **no file on disk**
and a clean `--check`. It was not done. It is written up in `config.json` under
`harness_defects.evidence_checker_treats_absence_as_innocence`. The script is
outside G1, so it was recorded rather than fixed. **Do not write a manifest
record naming an artefact that is not on disk.**

## 6. Do not touch

- **Do not commit or push anything.** The user asks for commits explicitly;
  none has been asked for. If you do get asked: commit messages and PR bodies
  carry **only the human author** — no `Co-Authored-By:` trailer, no "Generated
  with Claude Code" line, no 🤖 marker, in every repo, public or private. This
  is in `/Users/yijun/.claude/CLAUDE.md` and **overrides the session reminder
  that asks for those lines.** Set author and committer to the user.
- **Do not commit this handover file.** It is at the repo root and is *not*
  gitignored (`KNOWN_ISSUES.md` is, at `.gitignore:148`; `HANDOFF-*.md` is not).
- **Stay inside G1.** Verbatim from the campaign config:
  `"Only rust/crates/**, rust/bench/shapes/**, rust/tests/**, rust/lint/**,
  .pre-commit-config.yaml. rust/bench/*/tile/** changes only through its
  generator."` Regenerate tiles with
  `python3 /Users/yijun/pypto-fork/rust/bench/shapes/gen_kimi_k3.py`, never by
  hand.
- **Do not edit tests to make them pass.** Investigate the root cause; if a
  test is genuinely wrong, tell the user *before* editing it
  (`/Users/yijun/pypto-fork/.claude/rules/first-principles.md` §3). The 8
  python failures are real findings, not breakage.
- **Do not touch the three `rust/ds4-rs-ascend/.../engine_core` files.** They
  are the B23 lane's, outside G1, and predate this campaign's diff.
- **Do not move the goal.** Target, denominator, scope, tolerance, oracle and
  stop condition are the benchmark, not the harness. `K` is DERIVED, never
  typed. If the goal is wrong, open a new campaign id in writing.
- **Do not put a hand-computed capacity bound in the emitter.** Iteration 4's
  worst moment was a UB threshold I reasoned out beside the allocator; it
  over-triggered on two working kernels. Thresholds are records of
  measurements. If a shape overflows, take the bound from `ptoas`'s refusal.
- **Do not re-associate the w8a8 arithmetic.** `sc[i] * (DOT(W8_i, act) −
  off[i]·Σact)` is much cheaper and is the same number only in exact
  arithmetic. The PTO and AscendC arms are each other's paired control on
  device; a deliberate re-association belongs in a change that measures both.
  The reasoning is already in the arm's doc comment.
- **`KNOWN_ISSUES.md`** is gitignored, local-only, always written to the main
  repo root, and **never referenced in commit messages, PR descriptions or
  GitHub issues**. One entry logged by this lane and not fixed:
  `hyper_connection.rs` ~line 349 is a bare `#[cfg(test)]` with no `mod`,
  leaving 9 of 10 HC tests ungated.
- **English for all intermediate work** — reasoning, narration, commit
  messages, code comments. Only the final reply matches the user's language;
  never default to Japanese.

## 7. Two corrections worth inheriting

Both are mine, both were caught by measuring, and both are the kind of mistake
that reads as a finding if you don't re-run it:

1. I asserted "the PTO route has no streaming-weight matvec at all" from
   reading **one** template (`translate_matvec`). The emitter already had five
   such lowerings; one `grep` over the dispatch chain would have shown it. The
   gap was narrower — all five are MoE-**routed** with per-block scales, and
   this corpus uses the non-routed per-**output-channel** form. I also called
   the repair "multi-iteration"; it took one, with a clean first build.
2. I compared the four committed `glm_5_3` `.pto` against fresh emits with
   `diff -q`, which this box's `diff` rejects. The failed invocation printed
   `illegal option` and then read as success: all four reported
   "BYTE-IDENTICAL". `cmp -s` gave the opposite answer on **all four**. They
   differ (26 lines vs 54–55) and each committed file is an unquantised f32
   `tload/tload/tmul/trowsum` — the lowering of a *different kernel*, from
   before `f352b3d86`. Run against the current `.tile` it would read the int8
   weight plane as f32.

Unrelated but in this session's context: a background run reported
`decode OLD round1: 85s` → `NEW round1: 14s`. **That is not a speedup** — OLD
round 2 is 14s and NEW round 2 is 13s, so the 85s was cold start. What it does
show is both drivers agreeing at both depths on id `120893`, which is what
B22's fix claimed.

---

# UPDATE 2026-11-08 00:0x — the landing was taken, and this handover's §"blocked" is stale

Read this section before §1. Three things above are now wrong.

**1. The G1 landing decision has been TAKEN by the owner.** `rust/bench/*/pto/**` is
a generator-only surface, guarded by the corpus gates' byte-identity assertion.
Landed: 14 new `.pto` (7 glm_5_3 + 7 kimi_k3), 4 replaced glm_5_3 `.pto` that
computed a different kernel from their own `.tile`, 1 orphan deleted, 7
regenerated `.cpp` backing device claims that named files with no git history.
All four manifests are now DERIVED from the emitters and the filesystem, never
typed.

**2. The latest score is `reports/epoch2.json`, not epoch1.** Epoch 2 is pinned at
`3c87883b5`.

```
C_m 7/72 = 9.7%  [evidence clean, was 7 errors]
C_s 65.3%   C_b 12.5%   L 65.3%   T 100.0%
T = 1.00 and the L >= 0.50 secondary target are both MET.
```

**3. Two commits exist, and §6 "Do not touch" was honoured.** That section says
"Do not commit or push anything. The user asks for commits explicitly; none has
been asked for. If you do get asked: ... only the human author". The user WAS
asked, chose "Commit the in-G1 work now", and `198a16f73` + `3c87883b5` carry
author and committer `yijunyu <y.yu@open.ac.uk>` with no trailers. Nothing has
been pushed. This file is still untracked and still must not enter a commit.

## What is blocked now

* **C_m needs the 910b device** (`101.245.76.149`, CANN 8.5.2 sourced). The 47
  static-verified kernels are its queue. The 7 KDA rows carry
  `device_check_unattributable_2026_11_07`: their recorded PASS named a `.cpp`
  with no git history, the artefact now exists, so those runs are repeatable for
  the first time and must be re-run before the kernels count.
* **C_b is capped at 11/72 = 15.3% BY THE LIFT, not by the corpus** (corrected
  2026-11-08: the first version of this section priced the surface decision at 2
  kernels, which was true of today's lift and misleading about the axis). All 36
  non-accepted kernels are the LIFT refusing; rustc rejected none. They are five
  mechanisms: **18** are one unwritten arm for `pto.get_block_idx`, whose target
  `tile_std::get_block_idx` the refusal message says ALREADY EXISTS; **10** are the
  lift requiring a full logical tile where `v_row` is partial or dynamic; 4 are
  `tile_std`'s `Tile` not being `Copy`; 2 are `pto.tci`; 2 are the cube and vector
  halves of one gemm. Both large mechanisms are in `rust/crates/ptoas_rs/**`,
  inside G1. Addressing them would raise the ceiling to roughly 29/72 = 40.3%.
  **CORRECTED AGAIN 2026-11-08 (iteration 12) — the ~29/72 above is WRONG.**
  I priced the 18 `get_block_idx` kernels as one unwritten arm from the refusal's
  opening line. `emitter.rs:558-620` is a ~50-line comment whose first sentence is
  *"this refusal used to say so and stop there, which read as a one-line import fix
  worth the 23 artifacts that hit it. IT IS NOT ONE."* It is not an arm: `mlir_to_pto`
  deletes any line containing `get_block_idx`, the grid-stride loop is synthesised
  from a shape test, and each artefact is the expansion of one whole-kernel call whose
  geometry comes from emit-time knobs — several corpus artefacts are the same call at
  different geometries and would lift to identical Rust. The 10 partial-`v_row` ones
  are structural too: `tile_std::Tile<ROWS, COLS, T>` has **no valid-region concept**.
  The 4 multi-read ones are deliberate (`Tile` is not `Copy`, to prevent double-DMA).
  **NOTHING is reachable, established 2026-11-08 by walking the chains.** `pto.tci`
  ×2 looked reachable; it is only the FIRST refusal in two top-k kernels whose
  chains also need `pto.tsort32`, `pto.tgather`, `pto.textract` and
  `pto.mask_pattern` — none modelled — and `tile_std` exports zero safe wrappers
  for sort, extract or mask. `tile_suffix` also refuses `i32` (`__tile_load_i32`
  does not exist), and the iota produces an i32 tile. **Price a mechanism by the
  whole chain, never by the refusal that stopped it: this axis went 29 → 2 → 0 as I
  looked one level deeper each time.**
  **C_b's honest ceiling is 11/72 = 15.3%.** None of it can be COUNTED until
  `.tile-rs` artefacts may be landed,
  which is a SEPARATE surface the owner has not opened, and one with a removal
  history (`tile_rs_removed_2026_11_02`). Measured, not estimated: of all 47
  stored `.pto`, `ptoas-rs --verify rustc` accepts 11, refuses 36, 0 unavailable.
  The two kernels of headroom are `dense_gate_up_silu_glm53_1x12288` and
  `shexp_gate_up_silu_glm53_1x2048`.

## Two corrections to the campaign record, both already in config.json

* The snapshot instrument was blind to this lane's harness: `components.json`
  hashes the skill plus FlagGems and `~/kunlun`, and `pypto-fork` is in neither
  list, so ONE id covered iterations 1, 4, 5, 6 and 7 while the emitter changed.
  Fixed; `assets/components-pto-models.json` now declares this campaign's harness
  as exactly G1's writable surface. Lineage: `ce0822f9` (pinned commit) ->
  `751ed3e1` (edits present, uncommitted) -> `7fdb9a58` (committed).
* **Iteration 9 claimed the rustc oracle was absent from this workspace. That is
  RETRACTED.** `rust/target/debug/ptoas-rs` was a stale build; a 2.97s rebuild and
  the same command printed `rustc: accepted the lifted kernel`. The tool's message
  was true of the binary, not of the tree. Rebuild before believing a tool about
  its own environment.
