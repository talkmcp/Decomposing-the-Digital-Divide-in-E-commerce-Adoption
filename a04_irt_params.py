"""
Table A5 — Full IRT item parameters
=====================================

Re-estimates the 2PL IRT model on the 22 binary indicators of digital
adoption and reports the discrimination (a) and difficulty (b)
parameters for each item, sorted by difficulty from lowest (most
common) to highest (most advanced).

If girth is unavailable, this script falls back to two simpler
proxies: the proportion endorsed (1 - difficulty proxy) and the
item-total point-biserial correlation (discrimination proxy).

Output
------
  output/table_a5_irt_parameters.csv

Run
---
  python a04_irt_params.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CANDIDATE_PATHS = [
    Path(r"C:\Users\montc\Dropbox\PythonProj\IRF_decomp\data\microdata_analytical.csv"),
    PROJECT_ROOT / "data" / "microdata_analytical.csv",
    SCRIPT_DIR / "microdata_analytical.csv",
    Path.cwd() / "microdata_analytical.csv",
]
INPUT_PATH = next((p for p in CANDIDATE_PATHS if p.exists()), CANDIDATE_PATHS[0])
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ITEMS = ["EQUIP_PC", "EQUIP_SERVER", "EQUIP_TABLET", "EQUIP_MOBILE",
         "OBJ_EMAIL", "OBJ_INFO_GOODS", "OBJ_INFO_GOV", "OBJ_INFO_FOREIGN",
         "OBJ_INTERACT_GOV", "OBJ_BUY_SELL", "OBJ_CUST_SVC", "OBJ_DIGITAL_DEL",
         "OBJ_BANKING", "OBJ_CLOUD", "OBJ_TRAIN", "OBJ_VOIP",
         "OBJ_IM", "OBJ_SOCIAL", "OBJ_RECRUIT",
         "WEB_PRESENCE", "E_BUY", "E_SELL"]


def read_csv_robust(path: Path) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp874", "tis-620", "windows-1252", "latin-1"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Could not decode {path}.")


def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)
    df = df.dropna(subset=ITEMS).reset_index(drop=True)
    print(f"Sample size: {len(df):,}")

    X = df[ITEMS].astype(int).values

    try:
        from girth import twopl_mml
        print("\nEstimating 2PL IRT (girth)...")
        result = twopl_mml(X.T)
        difficulties = np.array(result["Difficulty"])
        discriminations = np.array(result["Discrimination"])
        method = "2PL MML (girth)"
    except ImportError:
        print("\n  girth not available. Falling back to proxy parameters:")
        print("  - Difficulty proxy: -inv_logit(p_endorsed)")
        print("  - Discrimination proxy: item-total point-biserial correlation")
        print("  (For final estimates, install girth: pip install girth)")
        # Proxy difficulty: standard logit transform of (1 - endorsement)
        p = X.mean(axis=0)
        # Avoid 0/1 boundary
        p = np.clip(p, 0.001, 0.999)
        difficulties = -np.log(p / (1 - p))
        # Item-total correlation as discrimination proxy
        total = X.sum(axis=1)
        discriminations = np.array([
            np.corrcoef(X[:, i], total - X[:, i])[0, 1]
            for i in range(X.shape[1])
        ])
        method = "Proxy (no girth)"

    out = pd.DataFrame({
        "Item": ITEMS,
        "Discrimination": discriminations.round(3),
        "Difficulty": difficulties.round(3)
    }).sort_values("Difficulty").reset_index(drop=True)

    print(f"\nTable A5: IRT item parameters ({method}, sorted by difficulty)")
    print("=" * 70)
    print(out.to_string(index=False))

    out.to_csv(OUTPUT_DIR / "table_a5_irt_parameters.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'table_a5_irt_parameters.csv'}")


if __name__ == "__main__":
    main()
