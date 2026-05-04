"""
Tables B1, B2, B3 — Descriptives, cell heterogeneity, ENU sensitivity
=====================================================================

B1: Stage distribution (unweighted vs population-weighted via WEIGHT)
B2: Cell-level heterogeneity (size x region x sector cells)
B3: ENU sensitivity (analytical sample only includes ENU == 1)

Output
------
  output/table_b1_stage_distribution.csv
  output/table_b2_cell_heterogeneity.csv
  output/table_b3_enu_sensitivity.csv

Run
---
  python b01_descriptives_cells.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
ANALYTICAL_PATHS = [
    Path(r"C:\Users\montc\Dropbox\PythonProj\IRF_decomp\data\microdata_analytical.csv"),
    PROJECT_ROOT / "data" / "microdata_analytical.csv",
    SCRIPT_DIR / "microdata_analytical.csv",
    Path.cwd() / "microdata_analytical.csv",
]
ANALYTICAL_PATH = next((p for p in ANALYTICAL_PATHS if p.exists()), ANALYTICAL_PATHS[0])

# We also need the raw file to compute the ENU sensitivity (B3 requires
# re-running ENU = 1 vs ENU in {1, 11})
RAW_PATHS = [
    Path(r"C:\Users\montc\Dropbox\PythonProj\IRF_decomp\data\ICTE2565_microdata.csv"),
    PROJECT_ROOT / "data" / "ICTE2565_microdata.csv",
]
RAW_PATH = next((p for p in RAW_PATHS if p.exists()), RAW_PATHS[0])

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_csv_robust(path: Path) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp874", "tis-620", "windows-1252", "latin-1"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Could not decode {path}.")


def to_numeric_safe(s):
    return pd.to_numeric(s.astype(str).str.strip().replace("", np.nan),
                         errors="coerce")


# -------------------------------------------------------------------
# Compute the stage variable from raw NSO columns (used for B3)
# -------------------------------------------------------------------
def compute_stage_from_raw(df_raw: pd.DataFrame) -> pd.Series:
    b06 = to_numeric_safe(df_raw["B06"])
    b24 = to_numeric_safe(df_raw["B24"])
    b26 = to_numeric_safe(df_raw["B26"])
    b27 = to_numeric_safe(df_raw["B27"])
    stage = pd.Series(np.nan, index=df_raw.index)
    stage[b06 == 1] = 0
    stage[(b06 == 2) & (b24 == 1)] = 1
    stage[(b24.isin([2, 3])) & (b26 == 1) & (b27 == 1)] = 2
    stage[(b26 == 1) & (b27 == 2)] = 2
    stage[(b26 == 2) & (b27 == 1)] = 3
    stage[(b26 == 2) & (b27 == 2)] = 4
    return stage


# -------------------------------------------------------------------
# Table B1
# -------------------------------------------------------------------
def build_b1(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_total = len(df)
    w_total = df["WEIGHT"].sum()
    stage_labels = {
        0: "No internet",
        1: "Internet, no web presence",
        2: "Web presence, no e-commerce",
        3: "Online buying only",
        4: "Full e-commerce"
    }
    for s in [0, 1, 2, 3, 4]:
        m = df["STAGE"] == s
        n = int(m.sum())
        w = float(df.loc[m, "WEIGHT"].sum())
        rows.append({
            "Stage": s,
            "Description": stage_labels[s],
            "Sample_n": n,
            "Sample_pct": round(100 * n / n_total, 2),
            "Weighted_n": int(round(w)),
            "Weighted_pct": round(100 * w / w_total, 2)
        })
    rows.append({
        "Stage": "Total", "Description": "All firms",
        "Sample_n": n_total, "Sample_pct": 100.00,
        "Weighted_n": int(round(w_total)), "Weighted_pct": 100.00
    })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------
# Table B2: cell-level heterogeneity (size x region x sector)
# -------------------------------------------------------------------
def build_b2(df: pd.DataFrame) -> pd.DataFrame:
    # Define a 3-level size variable for cell labels
    df = df.copy()
    df["SIZE_3"] = (
        1 * (df["SIZE_LARGE"] == 0) * (df["SIZE_MED"] == 0)   # small
      + 2 * (df["SIZE_MED"] == 1)
      + 3 * (df["SIZE_LARGE"] == 1)
    )
    # Sector group: 1 = service-led (SECTOR_2 == 0 and SECTOR_3D == 0)
    #               2 = goods-producing (SECTOR_2 == 1)
    #               3 = other services (SECTOR_3D == 1)
    df["SECTOR_3"] = (
        1 * ((df["SECTOR_2"] == 0) & (df["SECTOR_3D"] == 0))
      + 2 * (df["SECTOR_2"] == 1)
      + 3 * (df["SECTOR_3D"] == 1)
    )

    grouped = df.groupby(["SIZE_3", "REG_BKKV", "SECTOR_3"]).agg(
        n=("DAI", "size"),
        dai_median=("DAI", "median"),
        dai_p25=("DAI", lambda x: x.quantile(0.25)),
        dai_p75=("DAI", lambda x: x.quantile(0.75)),
        stage_mean=("STAGE", "mean")
    ).reset_index()

    # Reference cell: large / BKK + vicinity / service-led
    ref = grouped[(grouped["SIZE_3"] == 3) &
                  (grouped["REG_BKKV"] == 1) &
                  (grouped["SECTOR_3"] == 1)]
    ref_value = ref["dai_median"].iloc[0] if len(ref) else 0
    grouped["gap_from_ref"] = (grouped["dai_median"] - ref_value).round(3)

    # Round
    for col in ["dai_median", "dai_p25", "dai_p75", "stage_mean"]:
        grouped[col] = grouped[col].round(3)

    return grouped


# -------------------------------------------------------------------
# Table B3: ENU sensitivity
# -------------------------------------------------------------------
def build_b3(df_raw: pd.DataFrame) -> pd.DataFrame:
    enu = to_numeric_safe(df_raw["ENU"])
    df_raw = df_raw.assign(ENU_NUM=enu)
    df_raw = df_raw.assign(STAGE=compute_stage_from_raw(df_raw))

    rows = []
    base = df_raw[df_raw["ENU_NUM"] == 1].copy()
    expanded = df_raw[df_raw["ENU_NUM"].isin([1, 11])].copy()

    for s, label in [(0, "0 — No internet"),
                     (1, "1 — Internet, no web presence"),
                     (2, "2 — Web presence, no e-commerce"),
                     (3, "3 — Online buying only"),
                     (4, "4 — Full e-commerce")]:
        n_base = (base["STAGE"] == s).sum()
        n_exp  = (expanded["STAGE"] == s).sum()
        pct_base = 100 * n_base / len(base) if len(base) else 0
        pct_exp = 100 * n_exp / len(expanded) if len(expanded) else 0
        rows.append({
            "Stage": label,
            "ENU_eq_1_pct": round(pct_base, 4),
            "ENU_in_1_11_pct": round(pct_exp, 4),
            "Delta_pp": round(pct_exp - pct_base, 4)
        })
    rows.append({
        "Stage": "Total firms",
        "ENU_eq_1_pct": len(base),
        "ENU_in_1_11_pct": len(expanded),
        "Delta_pp": f"+{len(expanded) - len(base)} firms"
    })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not ANALYTICAL_PATH.exists():
        print(f"ERROR: analytical file not found: {ANALYTICAL_PATH}")
        return

    print(f"Reading analytical: {ANALYTICAL_PATH}")
    df = read_csv_robust(ANALYTICAL_PATH)
    df = df.dropna(subset=["STAGE", "DAI", "WEIGHT"]).reset_index(drop=True)
    print(f"  n = {len(df):,}")

    # -------- Table B1 --------
    print("\nTable B1: Stage distribution")
    print("=" * 70)
    b1 = build_b1(df)
    print(b1.to_string(index=False))
    b1.to_csv(OUTPUT_DIR / "table_b1_stage_distribution.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR / 'table_b1_stage_distribution.csv'}")

    # -------- Table B2 --------
    print("\nTable B2: Cell-level heterogeneity (size x region x sector)")
    print("=" * 70)
    b2 = build_b2(df)
    print(b2.to_string(index=False))
    b2.to_csv(OUTPUT_DIR / "table_b2_cell_heterogeneity.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR / 'table_b2_cell_heterogeneity.csv'}")

    # -------- Table B3: requires raw file --------
    if not RAW_PATH.exists():
        print(f"\nSkipping B3: raw file not found at {RAW_PATH}")
        return

    print(f"\nReading raw for B3: {RAW_PATH}")
    df_raw = read_csv_robust(RAW_PATH)
    print(f"  raw n = {len(df_raw):,}")

    print("\nTable B3: ENU sensitivity")
    print("=" * 70)
    b3 = build_b3(df_raw)
    print(b3.to_string(index=False))
    b3.to_csv(OUTPUT_DIR / "table_b3_enu_sensitivity.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR / 'table_b3_enu_sensitivity.csv'}")


if __name__ == "__main__":
    main()
