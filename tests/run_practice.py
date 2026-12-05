#!/usr/bin/env python3
"""Run main.solve over the kit practice snapshots and score officially.

Usage: python3 tests/run_practice.py [examples_dir]
Default examples_dir: $PRACTICE_DIR or ../<kit>/examples next to this repo.
Note: practice scores here are in-sample (the shipped weights were
fitted on these snapshots); honest leave-one-out numbers are in README.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import main as entry

RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
RANK_CUM = [sum(RANK_W[:k]) for k in range(11)]


def score(picks, breakouts):
    t = len(breakouts)
    if t == 0:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    num = sum(RANK_W[i] for i, p in enumerate(picks) if p in breakouts)
    return num / RANK_CUM[max(len(picks), min(t, 10))]


def find_examples():
    if len(sys.argv) > 1:
        return sys.argv[1]
    env = os.environ.get("PRACTICE_DIR")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "..", "..",
                        "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit",
                        "examples")
    return os.path.normpath(cand)


def main():
    ex = find_examples()
    ids = ["ex1"] + [f"p{i:02d}" for i in range(1, 13)]
    bars = {0.2: 0, 0.4: 0, 0.6: 0}
    none_ok = 0
    total = 0.0
    print(f"{'id':<5} {'score':>6} {'k':>3} {'T':>3} {'ms':>6}  bars")
    for sid in ids:
        with open(os.path.join(ex, "input", sid + ".in")) as fh:
            data = json.load(fh)
        with open(os.path.join(ex, "reference", sid + ".out")) as fh:
            ref = json.load(fh)
        breakouts = set(ref.get("breakouts") or ref.get("ranked") or [])
        t0 = time.time()
        picks = entry.solve(data)
        ms = (time.time() - t0) * 1000
        sc = score(picks, breakouts)
        if sid != "ex1":
            total += sc
            if not breakouts:
                none_ok += 1 if sc == 1.0 else 0
            else:
                for b in bars:
                    if sc >= b:
                        bars[b] += 1
        passed = ",".join(str(b) for b in (0.2, 0.4, 0.6) if sc >= b) or "-"
        print(f"{sid:<5} {sc:>6.3f} {len(picks):>3} {len(breakouts):>3} {ms:>6.0f}  {passed}")
        if sid == "ex1":
            print("ex1 picks:", picks, "(reference:", ref["ranked"], ")")
    print(f"\npractice mean (p01-p12): {total / 12:.3f}")
    print(f"bars passed of 9 breakout weeks: {bars}; empty weeks correct: {none_ok}/3")


if __name__ == "__main__":
    main()
