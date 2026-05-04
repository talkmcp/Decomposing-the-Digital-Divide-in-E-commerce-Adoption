"""
Table 9 — Size decomposition by sector (median, tau = 0.50)
============================================================

Re-estimates the size-gap decomposition (large vs SME) separately
for service-led and goods-producing firms, with cluster-bootstrap
95-percent confidence intervals on the total gap (1,000 replicates,
resampling at the two-digit TSIC level).

The objective is to verify that the offsetting composition-structure
pattern documented in the pooled decomposition (Table A4a) is not an
artefact of aggregation across heterogeneous sectors. If the pattern
holds within each sector, the pooled decomposition is informative; if
the pattern dissolves within sectors, it is a Simpson's-paradox-style
aggregation effect.

For each subsample:
  - Service-led (SECTOR_2 == 0): mostly retail/wholesale, services,
    accommodation/food, professional services
  - Goods-producing (SECTOR_2 == 1): manufacturing and construction

Reports total gap, composition, structure, and bootstrap CI on total.

Output
------
  output/table_09_sector_stratified_decomp.csv

Run
---
  python c03_sector_stratified.py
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

# Decomposition covariates (drop SECTOR_2 since it is the stratifier;
# drop SIZE_MED/LARGE since SIZE_LARGE is the grouping variable)
DECOMP_COVS = ["LOG_EMP", "LOG_AGE", "LOG_CAPITAL", "HAS_CAPITAL",
               "FOREIGN_LOW", "FOREIGN_HIGH", "REG_BKKV", "SECTOR_3D"]

CLUSTER_VAR = "TSIC_2DG"
TAU = 0.50
N_BOOT = 1000
RNG = np.random.default_rng(20260504)


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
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


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = sm.add_constant(X, has_constant="add")
    return np.linalg.lstsq(Xc, y, rcond=None)[0]


def decompose(df_A: pd.DataFrame, df_B: pd.DataFrame,
              covs: list, tau: float) -> dict:
    rif_A = rif_quantile(df_A["DAI"].values, tau)
    rif_B = rif_quantile(df_B["DAI"].values, tau)
    XA = df_A[covs].values
    XB = df_B[covs].values
    beta_A = ols(rif_A, XA)
    beta_B = ols(rif_B, XB)
    XA_c = np.column_stack([np.ones(len(XA)), XA])
    XB_c = np.column_stack([np.ones(len(XB)), XB])
    mean_A = XA_c.mean(axis=0)
    mean_B = XB_c.mean(axis=0)
    nu_A = np.quantile(df_A["DAI"].values, tau)
    nu_B = np.quantile(df_B["DAI"].values, tau)
    return {
        "total":       float(nu_A - nu_B),
        "composition": float((mean_A - mean_B) @ beta_B),
        "structure":   float(mean_A @ (beta_A - beta_B))
    }


def cluster_bootstrap_total(df: pd.DataFrame, group_var: str, covs: list,
                             tau: float, n_boot: int) -> tuple:
    """Return (mean total gap, 2.5%, 97.5%) over cluster bootstrap."""
    clusters = df[CLUSTER_VAR].unique()
    n_clusters = len(clusters)
    cluster_to_rows = {c: df.index[df[CLUSTER_VAR] == c].values for c in clusters}

    totals = []
    for _ in range(n_boot):
        sampled = RNG.choice(clusters, size=n_clusters, replace=True)
        boot_idx = np.concatenate([cluster_to_rows[c] for c in sampled])
        boot_df = df.loc[boot_idx]
        try:
            df_A = boot_df[boot_df[group_var] == 1].reset_index(drop=True)
            df_B = boot_df[boot_df[group_var] == 0].reset_index(drop=True)
            if len(df_A) < 30 or len(df_B) < 30:
                continue
            r = decompose(df_A, df_B, covs, tau)
            totals.append(r["total"])
        except Exception:
            continue

    arr = np.array(totals)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)
    df = df.dropna(subset=DECOMP_COVS + ["DAI", "SIZE_LARGE", "SECTOR_2", CLUSTER_VAR]).reset_index(drop=True)
    print(f"Sample size: {len(df):,}")

    rows = []

    # -----------------------------------------------------------------
    # Service-led (SECTOR_2 == 0)
    # -----------------------------------------------------------------
    print("\nService-led firms (SECTOR_2 == 0)")
    print("-" * 70)
    df_serv = df[df["SECTOR_2"] == 0].reset_index(drop=True)
    df_A = df_serv[df_serv["SIZE_LARGE"] == 1].reset_index(drop=True)
    df_B = df_serv[df_serv["SIZE_LARGE"] == 0].reset_index(drop=True)
    print(f"  n (service-led) = {len(df_serv):,}")
    print(f"  large = {len(df_A):,}; SME = {len(df_B):,}")

    point_serv = decompose(df_A, df_B, DECOMP_COVS, TAU)
    print(f"  Point: total={point_serv['total']:.3f}  comp={point_serv['composition']:.3f}  struc={point_serv['structure']:.3f}")

    print(f"  Bootstrapping ({N_BOOT} replicates)...")
    mean_serv, lo_serv, hi_serv = cluster_bootstrap_total(
        df_serv, "SIZE_LARGE", DECOMP_COVS, TAU, N_BOOT
    )
    print(f"  CI: [{lo_serv:.3f}, {hi_serv:.3f}]")

    rows.append({
        "Sector": f"Service-led (n = {len(df_serv):,})",
        "Total_gap":   round(point_serv["total"], 3),
        "Composition": round(point_serv["composition"], 3),
        "Structure":   round(point_serv["structure"], 3),
        "CI_lo":       round(lo_serv, 3),
        "CI_hi":       round(hi_serv, 3),
        "n_A":         len(df_A),
        "n_B":         len(df_B)
    })

    # -----------------------------------------------------------------
    # Goods-producing (SECTOR_2 == 1)
    # -----------------------------------------------------------------
    print("\nGoods-producing firms (SECTOR_2 == 1)")
    print("-" * 70)
    df_goods = df[df["SECTOR_2"] == 1].reset_index(drop=True)
    df_A = df_goods[df_goods["SIZE_LARGE"] == 1].reset_index(drop=True)
    df_B = df_goods[df_goods["SIZE_LARGE"] == 0].reset_index(drop=True)
    print(f"  n (goods-producing) = {len(df_goods):,}")
    print(f"  large = {len(df_A):,}; SME = {len(df_B):,}")

    point_goods = decompose(df_A, df_B, DECOMP_COVS, TAU)
    print(f"  Point: total={point_goods['total']:.3f}  comp={point_goods['composition']:.3f}  struc={point_goods['structure']:.3f}")

    print(f"  Bootstrapping ({N_BOOT} replicates)...")
    mean_goods, lo_goods, hi_goods = cluster_bootstrap_total(
        df_goods, "SIZE_LARGE", DECOMP_COVS, TAU, N_BOOT
    )
    print(f"  CI: [{lo_goods:.3f}, {hi_goods:.3f}]")

    rows.append({
        "Sector": f"Goods-producing (n = {len(df_goods):,})",
        "Total_gap":   round(point_goods["total"], 3),
        "Composition": round(point_goods["composition"], 3),
        "Structure":   round(point_goods["structure"], 3),
        "CI_lo":       round(lo_goods, 3),
        "CI_hi":       round(hi_goods, 3),
        "n_A":         len(df_A),
        "n_B":         len(df_B)
    })

    # -----------------------------------------------------------------
    # Pooled (baseline, for comparison)
    # -----------------------------------------------------------------
    print("\nPooled (baseline)")
    print("-" * 70)
    decomp_covs_pooled = DECOMP_COVS + ["SECTOR_2"]
    df_pool = df.copy()
    df_A = df_pool[df_pool["SIZE_LARGE"] == 1].reset_index(drop=True)
    df_B = df_pool[df_pool["SIZE_LARGE"] == 0].reset_index(drop=True)

    point_pool = decompose(df_A, df_B, decomp_covs_pooled, TAU)
    print(f"  Point: total={point_pool['total']:.3f}  comp={point_pool['composition']:.3f}  struc={point_pool['structure']:.3f}")

    print(f"  Bootstrapping ({N_BOOT} replicates)...")
    mean_pool, lo_pool, hi_pool = cluster_bootstrap_total(
        df_pool, "SIZE_LARGE", decomp_covs_pooled, TAU, N_BOOT
    )
    print(f"  CI: [{lo_pool:.3f}, {hi_pool:.3f}]")

    rows.append({
        "Sector": "Pooled (baseline)",
        "Total_gap":   round(point_pool["total"], 3),
        "Composition": round(point_pool["composition"], 3),
        "Structure":   round(point_pool["structure"], 3),
        "CI_lo":       round(lo_pool, 3),
        "CI_hi":       round(hi_pool, 3),
        "n_A":         len(df_A),
        "n_B":         len(df_B)
    })

    # -----------------------------------------------------------------
    # Output
    # -----------------------------------------------------------------
    out = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("Table 9: Size decomposition by sector at the median (tau = 0.50)")
    print("=" * 70)
    print(out.to_string(index=False))

    out.to_csv(OUTPUT_DIR / "table_09_sector_stratified.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'table_09_sector_stratified.csv'}")


if __name__ == "__main__":
    main()
