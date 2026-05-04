"""
run_all.py — Run all five Appendix-table estimation scripts in sequence
========================================================================

Order:
  1. preprocessing.py            (already produces microdata_analytical.csv)
  2. a01_gop_brant.py            (Tables A1, A2)
  3. a02_rif_full.py             (Table A3, ~10-15 min for 1,000 bootstraps)
  4. a03_oaxaca_decomp.py        (Tables A4a, A4b, A4c)
  5. a04_irt_params.py           (Table A5)
  6. b01_descriptives_cells.py   (Tables B1, B2, B3)
  7. b4_alternative_reference.py (Table B4) — already runnable
  8. b5_alternative_dai.py       (Table B5) — already runnable
  9. b6_iv_robustness.py         (Table B6) — already runnable

This script assumes preprocessing.py has already been run (so that
microdata_analytical.csv exists). It runs items 2-9 above.

Run
---
  python run_all.py
"""

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    "a01_gop_brant.py",
    "a02_rif_full.py",
    "a03_oaxaca_decomp.py",
    "a04_irt_params.py",
    "b01_descriptives_cells.py",
    "b4_alternative_reference.py",
    "b5_alternative_dai.py",
    "b6_iv_robustness.py",
]


def main():
    print("=" * 70)
    print("RUNNING ALL ESTIMATION SCRIPTS")
    print("=" * 70)

    failures = []
    for i, script in enumerate(SCRIPTS, start=1):
        path = SCRIPT_DIR / script
        if not path.exists():
            print(f"\n[{i}/{len(SCRIPTS)}] SKIP {script} (not found)")
            failures.append((script, "not found"))
            continue

        print(f"\n[{i}/{len(SCRIPTS)}] RUN  {script}")
        print("-" * 70)
        result = subprocess.run([sys.executable, str(path)],
                                capture_output=False)
        if result.returncode != 0:
            failures.append((script, f"exit code {result.returncode}"))

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total scripts: {len(SCRIPTS)}")
    print(f"Successful:    {len(SCRIPTS) - len(failures)}")
    if failures:
        print(f"\nFailures:")
        for script, reason in failures:
            print(f"  - {script}: {reason}")
    else:
        print("All scripts completed successfully.")


if __name__ == "__main__":
    main()
