"""Entry point: reproduce every experiment, figure and LaTeX table of the report.

Usage
-----
    python run_experiments.py                # everything (about 10 minutes on a laptop)
    python run_experiments.py --only performance missing
    python run_experiments.py --figures-only # re-draw figures/tables from saved results
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from creditbn import experiments, plots, tables  # noqa: E402

STEPS = {
    "structures": experiments.run_structures,
    "performance": experiments.run_performance,
    "data_efficiency": experiments.run_data_efficiency,
    "missing": experiments.run_missing,
    "inference": experiments.run_inference,
    "ablation": experiments.run_ablation,
    "interpretability": experiments.run_interpretability,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(STEPS), help="run only these steps")
    ap.add_argument("--figures-only", action="store_true",
                    help="skip experiments, rebuild figures and tables from results/")
    args = ap.parse_args()

    if not args.figures_only:
        for name in args.only or STEPS:
            print(f"\n=== {name} ===")
            t0 = time.perf_counter()
            STEPS[name]()
            print(f"=== {name} finished in {time.perf_counter() - t0:.1f}s ===")

    print("\n=== figures ===")
    plots.make_all()
    print("\n=== LaTeX tables ===")
    tables.make_all()


if __name__ == "__main__":
    main()
