"""
Table 7 — Weighted versus unweighted median RIF coefficients
=============================================================

Compares the unweighted baseline RIF coefficients (used as the analytical
default in §6) with sampling-weighted estimates that extrapolate to the
full Thai establishment population (~2.55 million firms). The objective
is to assess whether the qualitative findings of §6 generalise from the
sample to the population.

For each headline covariate, the table reports:
  - mean of the covariate (unweighted vs weighted)
  - median (tau = 0.50) RIF coefficient (unweighted vs weighted)
  - percentage change in coefficient

Output
------
  output/table_07_weighted_rif.csv

Run
---
  python c01_weighted_rif.py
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

REPORTED_COVS = ["LOG_EMP", "LOG_CAPITAL", "FOREIGN_LOW", "FOREIGN_HIGH",
                 "SECTOR_2", "REG_BKKV"]

ALL_COVS = ["LOG_EMP", "LOG_AGE", "LOG_CAPITAL", "HAS_CAPITAL",
            "FOREIGN_LOW", "FOREIGN_HIGH", "REG_BKKV",
            "SECTOR_2", "SECTOR_3D", "SIZE_MED", "SIZE_LARGE"]

TAU = 0.50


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


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile via the cumulative-weight inverse CDF."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w) / w.sum()
    return float(np.interp(q, cum, v))


def weighted_kde_density(values: np.ndarray, weights: np.ndarray, x: float) -> float:
    """Weighted Gaussian KDE evaluated at x using Silverman bandwidth.

    Silverman: h = 1.06 * sigma * n^(-1/5).
    """
    w = weights / weights.sum()
    mu = (w * values).sum()
    sigma = np.sqrt((w * (values - mu) ** 2).sum())
    n_eff = (weights.sum() ** 2) / (weights ** 2).sum()
    h = 1.06 * sigma * n_eff ** (-1.0 / 5.0)
    if h <= 0:
        return np.nan
    z = (values - x) / h
    kernel = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    return float((w * kernel).sum() / h)


def rif_quantile_unweighted(y: np.ndarray, tau: float) -> np.ndarray:
    q = np.quantile(y, tau)
    f_q = gaussian_kde(y, bw_method="silverman")(q)[0]
    return q + (tau - (y <= q).astype(float)) / f_q


def rif_quantile_weighted(y: np.ndarray, w: np.ndarray, tau: float) -> np.ndarray:
    q = weighted_quantile(y, w, tau)
    f_q = weighted_kde_density(y, w, q)
    return q + (tau - (y <= q).astype(float)) / f_q


def ols_unweighted(rif: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = sm.add_constant(X, has_constant="add")
    return np.linalg.lstsq(Xc, rif, rcond=None)[0]


def ols_weighted(rif: np.ndarray, X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted OLS via diag-w transformation."""
    Xc = sm.add_constant(X, has_constant="add")
    sw = np.sqrt(w)
    return np.linalg.lstsq((Xc.T * sw).T, rif * sw, rcond=None)[0]


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)
    df = df.dropna(subset=ALL_COVS + ["DAI", "WEIGHT"]).reset_index(drop=True)
    print(f"Sample size: {len(df):,}")
    print(f"Sum of weights: {df['WEIGHT'].sum():,.0f}")

    y = df["DAI"].values
    X = df[ALL_COVS].values
    w = df["WEIGHT"].values
    w_norm = w * len(w) / w.sum()  # normalise so mean weight = 1

    # -----------------------------------------------------------------
    # Unweighted
    # -----------------------------------------------------------------
    rif_u = rif_quantile_unweighted(y, TAU)
    beta_u = ols_unweighted(rif_u, X)
    means_u = X.mean(axis=0)

    # -----------------------------------------------------------------
    # Weighted
    # -----------------------------------------------------------------
    rif_w = rif_quantile_weighted(y, w, TAU)
    beta_w = ols_weighted(rif_w, X, w_norm)
    means_w = (X * w[:, None]).sum(axis=0) / w.sum()

    # -----------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------
    rows = []
    for var in REPORTED_COVS:
        idx = ALL_COVS.index(var)
        m_u = means_u[idx]
        m_w = means_w[idx]
        b_u = beta_u[idx + 1]   # +1 for constant
        b_w = beta_w[idx + 1]

        d_mean_pct = 100.0 * (m_w - m_u) / m_u if m_u != 0 else np.nan
        d_beta_pct = 100.0 * (b_w - b_u) / b_u if b_u != 0 else np.nan

        rows.append({
            "Variable": var,
            "Mean_unwtd": round(m_u, 3),
            "Mean_wtd":   round(m_w, 3),
            "Delta_mean_pct": round(d_mean_pct, 1),
            "Beta_unwtd": round(b_u, 3),
            "Beta_wtd":   round(b_w, 3),
            "Delta_beta_pct": round(d_beta_pct, 1)
        })

    out = pd.DataFrame(rows)
    print("\nTable 7: Weighted vs unweighted median RIF coefficients")
    print("=" * 70)
    print(out.to_string(index=False))

    out.to_csv(OUTPUT_DIR / "table_07_weighted_rif.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'table_07_weighted_rif.csv'}")


if __name__ == "__main__":
    main()
