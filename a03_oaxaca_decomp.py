"""
Tables A4a, A4b, A4c — Oaxaca-Blinder decomposition (size, region, sector)
==========================================================================

Decomposes the unconditional DAI gap between two groups at five
quantiles using the recentred-influence-function approach:

  Total gap     = nu(A) - nu(B)
  Composition   = (mean_X(A) - mean_X(B))' beta_B
  Structure     = mean_X(A)' (beta_A - beta_B)

Three decompositions:
  A4a: Large firms vs SMEs (group A = SIZE_LARGE = 1)
  A4b: Bangkok and vicinity vs Rest of Thailand (group A = REG_BKKV = 1)
  A4c: Service-led vs Goods-producing (group A = NOT SECTOR_2)

Output
------
  output/table_a4a_size_decomp.csv
  output/table_a4b_region_decomp.csv
  output/table_a4c_sector_decomp.csv

Run
---
  python a03_oaxaca_decomp.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import gaussian_kde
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

# Covariates used in each decomposition (excluding the grouping variable)
COVS_BASE = ["LOG_EMP", "LOG_AGE", "LOG_CAPITAL", "HAS_CAPITAL",
             "FOREIGN_LOW", "FOREIGN_HIGH", "REG_BKKV",
             "SECTOR_2", "SECTOR_3D"]

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


def read_csv_robust(path: Path) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp874", "tis-620", "windows-1252", "latin-1"]
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Could not decode {path}.")


def rif_quantile(y: np.ndarray, tau: float) -> np.ndarray:
    q = np.quantile(y, tau)
    f_q = gaussian_kde(y, bw_method="silverman")(q)[0]
    return q + (tau - (y <= q).astype(float)) / f_q


def rif_ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = sm.add_constant(X, has_constant="add")
    return np.linalg.lstsq(Xc, y, rcond=None)[0]


def decompose_one_quantile(df_A: pd.DataFrame, df_B: pd.DataFrame,
                           covs: list, tau: float) -> dict:
    rif_A = rif_quantile(df_A["DAI"].values, tau)
    rif_B = rif_quantile(df_B["DAI"].values, tau)

    XA = df_A[covs].values
    XB = df_B[covs].values

    beta_A = rif_ols(rif_A, XA)
    beta_B = rif_ols(rif_B, XB)

    XA_c = np.column_stack([np.ones(len(XA)), XA])
    XB_c = np.column_stack([np.ones(len(XB)), XB])

    mean_A = XA_c.mean(axis=0)
    mean_B = XB_c.mean(axis=0)

    nu_A = np.quantile(df_A["DAI"].values, tau)
    nu_B = np.quantile(df_B["DAI"].values, tau)
    total_gap = nu_A - nu_B

    # Type I (group B as reference, baseline)
    composition = (mean_A - mean_B) @ beta_B
    structure   = mean_A @ (beta_A - beta_B)

    return {"quantile": tau,
            "nu_A": nu_A, "nu_B": nu_B,
            "total_gap": total_gap,
            "composition": composition,
            "structure": structure,
            "comp_share": composition / total_gap if total_gap != 0 else np.nan,
            "n_A": len(df_A), "n_B": len(df_B)}


def run_decomposition(df: pd.DataFrame, label: str, group_mask, covs: list,
                      output_filename: str):
    df_A = df[group_mask].reset_index(drop=True)
    df_B = df[~group_mask].reset_index(drop=True)

    print(f"\n{label}")
    print("=" * 70)
    print(f"  Group A: n = {len(df_A):,}")
    print(f"  Group B: n = {len(df_B):,}")

    rows = []
    for tau in QUANTILES:
        r = decompose_one_quantile(df_A, df_B, covs, tau)
        rows.append({k: round(v, 3) if isinstance(v, float) else v
                     for k, v in r.items()})

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))

    out.to_csv(OUTPUT_DIR / output_filename, index=False)
    print(f"  Saved: {OUTPUT_DIR / output_filename}")


def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)
    df = df.dropna(subset=COVS_BASE + ["DAI", "SIZE_LARGE"]).reset_index(drop=True)
    print(f"Sample size: {len(df):,}")

    # ----- Table A4a: Size decomposition -----
    # Group A: SIZE_LARGE == 1; covariates: drop SIZE_LARGE itself
    covs_size = [c for c in COVS_BASE if c not in ["SIZE_MED", "SIZE_LARGE"]]
    if "SIZE_MED" in df.columns:
        covs_size = [c for c in covs_size if c != "SIZE_MED"]
    run_decomposition(
        df, "Table A4a: Size gap (LARGE vs SME)",
        df["SIZE_LARGE"] == 1,
        covs_size,
        "table_a4a_size_decomp.csv"
    )

    # ----- Table A4b: Region decomposition -----
    # Group A: REG_BKKV == 1; covariates: drop REG_BKKV itself
    covs_region = [c for c in COVS_BASE if c != "REG_BKKV"]
    run_decomposition(
        df, "Table A4b: Regional gap (BKK + vicinity vs Rest)",
        df["REG_BKKV"] == 1,
        covs_region,
        "table_a4b_region_decomp.csv"
    )

    # ----- Table A4c: Sector decomposition -----
    # Group A: NOT SECTOR_2 (= service-led, the implicit reference)
    # vs Group B: SECTOR_2 == 1 (goods-producing)
    # Covariates: drop SECTOR_2 and SECTOR_3D
    covs_sector = [c for c in COVS_BASE if c not in ["SECTOR_2", "SECTOR_3D"]]
    run_decomposition(
        df, "Table A4c: Sector gap (Service-led vs Goods-producing)",
        df["SECTOR_2"] == 0,   # service-led firms (and other services subsumed)
        covs_sector,
        "table_a4c_sector_decomp.csv"
    )


if __name__ == "__main__":
    main()
