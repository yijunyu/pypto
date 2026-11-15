# E — end-to-end decode throughput (axis E)

This directory holds the instrument for the campaign's goal KPI:

> **E := the number of models (of 3) that get decode throughput end to end through
> rspto-generated kernels, at or above the torch-ascend baseline on the same shape
> and batch, each model judged on its own run. E / 3.**

The bar was ratified 2026-11-15. Until a run of this directory exists, **E is
`NOT INSTRUMENTED` and no percentage for it may be displayed.** Nothing here
guesses; every number below is produced by a run and stored next to the run that
produced it.

## Why this is not the kernel bench

`rust/bench/<model>/manifest.json` records kernels verified one at a time by
direct-invoke against a CPU oracle. That is the right instrument for `M`
(every kernel in a model verified) and it is why `M` is 3/3.

It is the **wrong** instrument for `E`, and the distinction is not bookkeeping:

| | `M` / kernel records | `E` / this directory |
|---|---|---|
| unit | one kernel | one whole model, one forward/decode pass |
| measured by | direct-invoke, CPU oracle | timed decode loop |
| metric | correctness (`max_rel`) | throughput (tokens/s) |
| batch | n/a | required — a tokens/s figure without it is not comparable |

Even the 14 engine kernels that do carry `device_metrics.time_ms` cannot be summed
into a tokens/s figure. That sum would omit host-side launch gaps, exclude the
DataCopy/DMA stalls a real pass overlaps, and have no batch. The operator chose
`tokens/s` precisely because it is a property of a whole pass; only a whole pass
produces it.

## Contract

`run_e2e.py` writes one artifact per (model, arm, shape) and then, if both arms
are present and their shapes are **asserted equal**, one verdict per model.

```
rust/bench/e2e/out/<model>.<arm>.<shape_tag>.json     one arm's run
rust/bench/e2e/out/<model>.verdict.json               the per-model ratio
```

Artifact — one arm:

```json
{
  "model": "deepseek_v41",
  "arm": "rspto",              // "rspto" | "ascendc"
  "shape": {"batch": 1, "seq": 128, "tag": "b1_s128"},
  "tokens": 128,
  "seconds": 1.234,
  "tokens_per_s": 103.7,
  "repeat": 5,
  "warmup": 1,
  "device": "910B2",
  "cann": "9.2.0",
  "host": "opencompass-01",
  "command": "...",
  "log": "...",
  "utc": "2026-11-15T04:00:00Z"
}
```

Verdict — one model (written by `--judge`):

```json
{
  "model": "deepseek_v41",
  "shape_tag": "b1_s128",
  "rspto_tokens_per_s": 103.7,
  "baseline_tokens_per_s": 100.1,
  "ratio": 1.036,
  "pass": true,
  "shape_matched": true
}
```

`pass` is `ratio >= 1.0`. `E` is the count of `pass: true` over the 3 models.

## The two rules that make this an instrument

**1. Shapes must be asserted equal before a ratio is formed.** `--judge` refuses
to emit a verdict when the two arms' `shape.tag` differ, exits non-zero, and says
so. A ratio between runs of different shape is not a measurement, it is two
numbers adjacent to each other.

**2. A missing arm is not a zero.** With only the `rspto` arm present, `--judge`
writes no verdict and E stays unknown for that model. It never imputes a baseline.
The campaign has already been burned once by an unset threshold quietly becoming
a met one (`corpus.denominator_rule`), and this is the same failure mode.

## Running it

Needs an Ascend part — the probe recorded 2026-11-15 that the development machine
has no `/dev/davinci*`, no `/usr/local/Ascend`, no `npu-smi`, so this cannot run
there. Run it where the part is.

```bash
# one arm, one shape
python3 rust/bench/e2e/run_e2e.py --model deepseek_v41 --arm rspto \
    --batch 1 --seq 128 --tokens 128 --repeat 5 \
    --command '<the decode loop>' --out rust/bench/e2e/out

# the baseline arm for the same model and shape
python3 rust/bench/e2e/run_e2e.py --model deepseek_v41 --arm ascendc \
    --batch 1 --seq 128 --tokens 128 --repeat 5 \
    --command '<the AscendC decode loop>' --out rust/bench/e2e/out

# ask for the verdict (refuses on shape mismatch or a missing arm)
python3 rust/bench/e2e/run_e2e.py --judge --model deepseek_v41 --out rust/bench/e2e/out

# the whole of E
python3 rust/bench/e2e/run_e2e.py --judge-all --out rust/bench/e2e/out
```

`--tokens` and the shape are the operator's `batch` dimension; `--batch`/`--seq`
travel in the artifact so the two arms can be compared and so a reader can see
what the number means.

## What still has to be written

`run_e2e.py` is the **measurement and accounting** half: it times a command,
derives tokens/s, enforces shape equality, and refuses to judge on missing data.
The **model** half does not exist in this tree and is the real work:

- [ ] a decode loop that calls the rspto-generated kernels in model order for
      each of the 3 models (`M` = 3/3, so every kernel needed is verified)
- [ ] the same model built against the torch-ascend baseline
- [ ] both runnable as a single `--command` string, so this script can time them

Until those exist, `--judge-all` prints `NOT INSTRUMENTED` and exits 2. That is
the honest answer, not a placeholder.
