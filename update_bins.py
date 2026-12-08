"""Recompute only the histogram-bin diagnosis and store it in results/summary.json.

Usage: python update_bins.py <team asteroids dir> <results dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import analysis as A


def main() -> None:
    src, res = Path(sys.argv[1]), Path(sys.argv[2])
    mod = A.load_team_module(src)
    df = A.sample_like_team(A.load_full(src / "dataset.csv"))
    cv = json.loads((res / "cv_results.json").read_text())
    summary = json.loads((res / "summary.json").read_text())
    summary["bins"] = A.bin_diagnosis(mod, df, cv["DENGAN_MOID"]["threshold"])
    (res / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary["bins"]["errors"], indent=1))
    for f in summary["bins"]["per_fold"]:
        print(f["fold"], f["moid"]["bin_lo"], f["moid"]["bin_hi"], f["H"]["bin_lo"], f["H"]["bin_hi"])


if __name__ == "__main__":
    main()
