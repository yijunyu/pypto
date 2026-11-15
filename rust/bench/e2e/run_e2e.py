#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""E — the instrument for the campaign's end-to-end throughput KPI.

WHAT THIS IS
------------
E is defined in the campaign config as: models of 3 that get decode throughput
end to end through rspto-generated kernels, at or above the torch-ascend baseline
on the same shape and batch, each model judged on its own run.

This script is the measuring and accounting half of that instrument. It:

  * times a decode command and derives tokens/s,
  * stores the result beside the shape/device/command that produced it, so a
    reader can see what the number means rather than trusting a ratio,
  * and REFUSES to form a verdict it cannot justify.

WHAT THIS IS NOT
----------------
It is not the model half. Nothing here runs a transformer. The decode loop for
each arm must be supplied as --command; see README.md for what is still to be
written. Without those commands this script produces no numbers and says so.

The two refusals are the point of the script, not error handling bolted on:

  * shapes must be ASSERTED EQUAL before a ratio is formed. A ratio between two
    runs of different shape is two numbers adjacent to each other, not a
    measurement.
  * a MISSING ARM IS NOT A ZERO. With only one arm present, E stays unknown. The
    campaign has already suffered an unset threshold quietly becoming a met one
    (corpus.denominator_rule); imputing a baseline would repeat it in a new place.

Exit codes: 0 ran/judged and the model passed; 1 judged and it did not pass;
2 could not determine (missing arm, mismatch, nothing to judge).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

MODELS = ("deepseek_v41", "glm_5_3", "kimi_k3")
ARMS = ("rspto", "ascendc")

UNDETERMINED = 2


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tag(batch: int, seq: int) -> str:
    """A shape tag that is readable in a filename and comparable as a string."""
    return f"b{batch}_s{seq}"


def _arm_path(out: str, model: str, arm: str, tag: str) -> str:
    return os.path.join(out, f"{model}.{arm}.{tag}.json")


def _verdict_path(out: str, model: str) -> str:
    return os.path.join(out, f"{model}.verdict.json")


def _cann_version() -> str:
    """Recorded with every number because throughput is CANN-version sensitive."""
    for p in (
        "/usr/local/Ascend/ascend-toolkit/latest/version.cfg",
        "/usr/local/Ascend/ascend-toolkit/latest/tools/version.cfg",
    ):
        try:
            with open(p) as fh:
                for line in fh:
                    if line.startswith("Version="):
                        return line.split("=", 1)[1].strip()
        except OSError:
            continue
    return "unknown"


def _device() -> str:
    try:
        r = subprocess.run(
            ["npu-smi", "info", "-t", "board", "-i", "0"],
            capture_output=True, text=True, timeout=20,
        )
        for line in r.stdout.splitlines():
            if "910" in line or "Ascend" in line:
                return line.strip()[:80]
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def measure(model: str, arm: str, batch: int, seq: int, tokens: int,
            repeat: int, warmup: int, command: str, out: str) -> dict:
    """Time `command` and write one arm's artifact.

    The command is expected to run one decode of `tokens` tokens at the given
    batch/seq and exit 0. It is timed by this script, not by itself: a command
    that reports its own duration is being asked to grade its own homework, and
    the campaign's rule is that a claim carries the record that produced it.
    """
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; expected one of {ARMS}")
    if model not in MODELS:
        # Not fatal — a fourth model could be added — but say so loudly, because
        # E's denominator is fixed at 3 in the config and a stray model would
        # silently change what the ratio means.
        print(f"warning: {model!r} is not one of the 3 models in E's denominator",
              file=sys.stderr)

    run = None
    times = []
    for i in range(warmup + repeat):
        t0 = time.perf_counter()
        run = subprocess.run(shlex.split(command), capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if run.returncode != 0:
            # A failed command is not a slow command. Do not average it in.
            print(f"command failed (rc={run.returncode}) on iteration {i}",
                  file=sys.stderr)
            print((run.stderr or "")[-2000:], file=sys.stderr)
            raise SystemExit(UNDETERMINED)
        if i >= warmup:
            times.append(dt)

    times.sort()
    # Median, not mean: a single host hiccup on a shared machine should not move
    # the number that decides whether a model passes.
    seconds = times[len(times) // 2]

    art = {
        "model": model,
        "arm": arm,
        "shape": {"batch": batch, "seq": seq, "tag": _tag(batch, seq)},
        "tokens": tokens,
        "seconds": round(seconds, 6),
        "tokens_per_s": round(tokens / seconds, 3) if seconds > 0 else None,
        "repeat": repeat,
        "warmup": warmup,
        "all_seconds": [round(t, 6) for t in times],
        "device": _device(),
        "cann": _cann_version(),
        "host": os.uname().nodename,
        "command": command,
        "log": (run.stdout or "")[-4000:],
        "utc": _now(),
    }
    os.makedirs(out, exist_ok=True)
    with open(_arm_path(out, model, arm, art["shape"]["tag"]), "w") as fh:
        json.dump(art, fh, indent=1)
        fh.write("\n")
    print(f"{model} {arm} [{art['shape']['tag']}]: "
          f"{art['tokens_per_s']} tokens/s over {repeat} runs "
          f"(median of {len(times)}, {warmup} discarded)")
    return art


def _load(path: str):
    try:
        with open(path) as fh:
            return json.load(fh)
    except OSError:
        return None


def judge(out: str, model: str, quiet: bool = False) -> int:
    """Form one model's verdict, or refuse and say why."""
    # The rspto arm is the thing under test; the baseline is what it is measured
    # against. Require both explicitly rather than scanning for "some" file, so a
    # stale artifact from another shape cannot be paired in by accident.
    verdicts = []
    seen_tags = set()
    # `out` not existing yet is the state this instrument SHIPS in, so it must
    # read as "not instrumented" rather than as a traceback.
    try:
        listing = os.listdir(out)
    except OSError:
        listing = []
    for arm in ARMS:
        found = [f for f in listing if f.startswith(f"{model}.{arm}.")
                 and f.endswith(".json")]
        for f in found:
            a = _load(os.path.join(out, f))
            if a:
                seen_tags.add(a["shape"]["tag"])
                verdicts.append(a)

    if not verdicts:
        if not quiet:
            print(f"{model}: NOT INSTRUMENTED — no run artifacts in {out}")
        return UNDETERMINED

    by_arm = {}
    for a in verdicts:
        by_arm.setdefault(a["arm"], {})[a["shape"]["tag"]] = a

    if "rspto" not in by_arm:
        if not quiet:
            print(f"{model}: NOT INSTRUMENTED — no rspto arm; the baseline alone "
                  "says nothing about E")
        return UNDETERMINED
    if "ascendc" not in by_arm:
        if not quiet:
            print(f"{model}: NOT INSTRUMENTED — no baseline arm for this model. "
                  "A missing baseline is NOT a pass and NOT a zero; E cannot be "
                  "scored for this model until the baseline is run.")
        return UNDETERMINED

    # Pair only on a tag both arms actually have. This is refusal #1.
    shared = sorted(set(by_arm["rspto"]) & set(by_arm["ascendc"]))
    if not shared:
        if not quiet:
            print(f"{model}: REFUSED — rspto and baseline were run at different "
                  f"shapes (rspto: {sorted(by_arm['rspto'])}, "
                  f"ascendc: {sorted(by_arm['ascendc'])}). A ratio between "
                  "different shapes is not a measurement.")
        return UNDETERMINED

    tag = shared[-1]
    if len(shared) > 1 and not quiet:
        print(f"{model}: note — {len(shared)} shapes have both arms; judging {tag}")
    r = by_arm["rspto"][tag]
    b = by_arm["ascendc"][tag]

    if not r.get("tokens_per_s") or not b.get("tokens_per_s"):
        if not quiet:
            print(f"{model}: REFUSED — a run recorded no tokens/s")
        return UNDETERMINED
    if r["tokens"] != b["tokens"]:
        if not quiet:
            print(f"{model}: REFUSED — {r['tokens']} vs {b['tokens']} tokens "
                  "generated; the runs are not the same work")
        return UNDETERMINED

    ratio = r["tokens_per_s"] / b["tokens_per_s"]
    v = {
        "model": model,
        "shape_tag": tag,
        "shape": r["shape"],
        "rspto_tokens_per_s": r["tokens_per_s"],
        "baseline_tokens_per_s": b["tokens_per_s"],
        "baseline_arm": "torch-ascend",
        "ratio": round(ratio, 4),
        "pass": ratio >= 1.0,
        "shape_matched": True,
        "rule": "pass iff rspto tokens/s >= AscendC tokens/s on the same shape",
        "utc": _now(),
    }
    os.makedirs(out, exist_ok=True)
    with open(_verdict_path(out, model), "w") as fh:
        json.dump(v, fh, indent=1)
        fh.write("\n")

    if not quiet:
        mark = "PASS" if v["pass"] else "FAIL"
        print(f"{model} [{tag}]: {mark} — rspto {r['tokens_per_s']} vs "
              f"torch-ascend {b['tokens_per_s']} tokens/s = {ratio:.3f}x")
    return 0 if v["pass"] else 1


def judge_all(out: str) -> int:
    """Count E over the 3 models, reporting models that cannot be scored."""
    passed, failed, unknown = [], [], []
    for m in MODELS:
        rc = judge(out, m, quiet=True)
        if rc == 0:
            passed.append(m)
        elif rc == 1:
            failed.append(m)
        else:
            unknown.append(m)

    print(f"E = {len(passed)}/{len(MODELS)}")
    for m in passed:
        print(f"  PASS  {m}")
    for m in failed:
        print(f"  FAIL  {m}")
    for m in unknown:
        print(f"  NOT INSTRUMENTED  {m}")

    if unknown:
        # The whole point. A goal KPI is not 1/3 done because one model was
        # measured; it is unscored until every model in its denominator is.
        print()
        print(f"E cannot be reported as a percentage: {len(unknown)} of "
              f"{len(MODELS)} models have no comparable pair of runs. "
              "This is NOT zero and NOT a partial completion.")
        return UNDETERMINED
    return 0 if not failed else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="E — end-to-end decode throughput vs the torch-ascend baseline")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=128,
                    help="tokens generated per timed run")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--command", help="the decode loop to time; run once per repeat")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge-all", action="store_true")
    a = ap.parse_args(argv)

    if a.judge_all:
        return judge_all(a.out)
    if a.judge:
        if not a.model:
            ap.error("--judge needs --model")
        return judge(a.out, a.model)

    if not (a.model and a.arm and a.command):
        ap.error("measuring needs --model, --arm and --command "
                 "(or use --judge / --judge-all)")
    measure(a.model, a.arm, a.batch, a.seq, a.tokens, a.repeat, a.warmup,
            a.command, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
