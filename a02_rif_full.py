"""
Table A3 — RIF regression coefficients across 5 quantiles
==========================================================

Estimates RIF regressions of the standardised Digital Adoption Index
on covariates at five unconditional quantiles tau in {0.10, 0.25, 0.50,
0.75, 0.90}, with bootstrap standard errors clustered at the 4-digit
TSIC level (1,000 replicates).

This is the main empirical engine of the paper's distributional
analysis. Output is the RIF coefficient table that fills Table A3 of
the Appendix and provides the input data for Figure 5.

Output
------
  output/table_a3_rif_coefficients.csv     (point estimates + SE)
  output/table_a3_rif_se.csv               (SE only, for reference)

Run
---
  python a02_rif_full.py        # ~10-15 minutes for 1,000 bootstraps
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

COVARIATES = ["LOG_EMP", "LOG_AGE", "LOG_CAPITAL", "FOREIGN_LOW",
              "FOREIGN_HIGH", "SECTOR_2", "SECTOR_3D", "SIZE_MED",
              "SIZE_LARGE", "REG_BKKV"]

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
N_BOOT = 1000
CLUSTER_VAR = "TSIC_2DG"
RNG = np.random.default_rng(20260504)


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


def rif_ols_coefs(y: np.ndarray, X: np.ndarray, tau: float) -> np.ndarray:
    rif = rif_quantile(y, tau)
    Xc = sm.add_constant(X, has_constant="add")
    return np.linalg.lstsq(Xc, rif, rcond=None)[0]


def cluster_bootstrap(df: pd.DataFrame, n_boot: int, quantiles: list) -> dict:
    """Cluster bootstrap: resample CLUSTERS (not individual rows) with
    replacement, then re-estimate. This gives valid SEs that account
    for within-cluster correlation."""
    clusters = df[CLUSTER_VAR].unique()
    n_clusters = len(clusters)

    # Pre-build cluster->row mapping
    cluster_to_rows = {c: df.index[df[CLUSTER_VAR] == c].values for c in clusters}

    # Storage: dict of {tau: array of shape (n_boot, n_coefs)}
    results = {tau: [] for tau in quantiles}

    for b in range(n_boot):
        sampled_clusters = RNG.choice(clusters, size=n_clusters, replace=True)
        boot_idx = np.concatenate([cluster_to_rows[c] for c in sampled_clusters])
        boot_df = df.loc[boot_idx]

        y_boot = boot_df["DAI"].values
        X_boot = boot_df[COVARIATES].values

        for tau in quantiles:
            try:
                coefs = rif_ols_coefs(y_boot, X_boot, tau)
                results[tau].append(coefs)
            except Exception:
                results[tau].append(None)

        if (b + 1) % 100 == 0:
            print(f"    bootstrap {b + 1}/{n_boot}")

    # Compute SE per tau
    out = {}
    for tau in quantiles:
        arr = np.array([r for r in results[tau] if r is not None])
        out[tau] = arr.std(axis=0, ddof=1)
    return out


def stars(coef, se):
    if se == 0 or np.isnan(se):
        return ""
    z = abs(coef) / se
    if z > 2.576: return "***"
    if z > 1.960: return "**"
    if z > 1.645: return "*"
    return ""


def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)
    df = df.dropna(subset=COVARIATES + ["DAI", CLUSTER_VAR]).reset_index(drop=True)
    print(f"Sample size: {len(df):,}")
    print(f"Number of clusters (TSIC_2DG): {df[CLUSTER_VAR].nunique()}")

    # -------------------------------------------------------------------
    # Point estimates at each quantile
    # -------------------------------------------------------------------
    print("\nPoint estimates...")
    point = {}
    for tau in QUANTILES:
        coefs = rif_ols_coefs(df["DAI"].values, df[COVARIATES].values, tau)
        point[tau] = coefs[1:]  # drop constant
        print(f"  tau = {tau}: done")

    # -------------------------------------------------------------------
    # Bootstrap SEs
    # -------------------------------------------------------------------
    print(f"\nBootstrap SE ({N_BOOT} replicates, cluster-resampling)...")
    se_dict = cluster_bootstrap(df, N_BOOT, QUANTILES)

    # -------------------------------------------------------------------
    # Build Table A3
    # -------------------------------------------------------------------
    rows = []
    for i, var in enumerate(COVARIATES):
        row = {"Variable": var}
        for tau in QUANTILES:
            c = point[tau][i]
            s = se_dict[tau][i + 1]   # +1 since SE includes constant
            row[f"tau={tau}"] = f"{c:.3f}{stars(c, s)} ({s:.3f})"
        rows.append(row)
    rows.append({"Variable": "Observations",
                 **{f"tau={tau}": f"{len(df):,}" for tau in QUANTILES}})

    a3 = pd.DataFrame(rows)
    print("\nTable A3: RIF coefficients across quantiles")
    print("=" * 70)
    print(a3.to_string(index=False))

    a3.to_csv(OUTPUT_DIR / "table_a3_rif_coefficients.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'table_a3_rif_coefficients.csv'}")

    # SE-only table for reference
    se_rows = []
    for i, var in enumerate(COVARIATES):
        row = {"Variable": var}
        for tau in QUANTILES:
            row[f"se_tau={tau}"] = round(se_dict[tau][i + 1], 4)
        se_rows.append(row)
    pd.DataFrame(se_rows).to_csv(OUTPUT_DIR / "table_a3_rif_se.csv", index=False)


if __name__ == "__main__":
    main()
