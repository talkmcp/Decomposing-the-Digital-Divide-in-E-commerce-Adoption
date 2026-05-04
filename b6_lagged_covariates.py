"""
Table B6 — Lagged-covariate specifications
============================================

Purpose
-------
Re-estimate the headline GOP and median-RIF specifications on the
subsample of firms reporting one-year-lagged values for employment and
capital, in order to address endogeneity concerns flagged in §6.4 (vi)
and §8.3 (i).

Specifications reported:
  - LOG_EMP at the median (τ = 0.50) RIF
  - LOG_CAPITAL at the median (τ = 0.50) RIF
  - FOREIGN_HIGH at GOP threshold y ≥ 1 (entry margin APE)
  - FOREIGN_HIGH at GOP threshold y ≥ 4 (top-stage APE)
  - FOREIGN_HIGH at τ = 0.90 RIF (intensity margin)

Each row reports baseline (contemporaneous) versus lagged (t − 1)
estimates and the percentage change.

Input
-----
A microdata file `microdata.csv` (or .dta) containing the variables
above. The script expects a binary indicator `HAS_LAG` flagging
observations with non-missing one-year lags; it also accepts
`LOG_EMP_L1`, `LOG_CAPITAL_L1`, and `FOREIGN_HIGH_L1` as the lagged
versions. If lagged columns are missing, the script raises a clear
error.

Output
------
Filled values for Table B6 (lagged column and Δ).

Method
------
1. Define analytical sample (full vs lagged subsample).
2. For each statistic (median RIF, GOP APE):
     a. Estimate on full sample (baseline).
     b. Estimate on lagged subsample using lagged regressors.
     c. Report Δ = (lagged − baseline) / baseline × 100%.

Dependencies
------------
  pip install pandas numpy statsmodels scipy

Run
---
  python b6_lagged_covariates.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import gaussian_kde
from pathlib import Path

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

TAU_MEDIAN = 0.50
TAU_HIGH = 0.90

CONTEMP_COVS = ["LOG_EMP", "LOG_AGE", "LOG_CAPITAL", "HAS_CAPITAL",
                "FOREIGN_LOW", "FOREIGN_HIGH", "REG_BKKV",
                "SECTOR_2", "SECTOR_3D"]

LAGGED_COVS = ["LOG_EMP_L1", "LOG_AGE", "LOG_CAPITAL_L1", "HAS_CAPITAL",
               "FOREIGN_LOW_L1", "FOREIGN_HIGH_L1", "REG_BKKV",
               "SECTOR_2", "SECTOR_3D"]

STAGE_VAR = "STAGE"           # 0..4 ordered ladder


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read CSV trying multiple Thai-friendly encodings in turn."""
    encodings = ["utf-8", "utf-8-sig", "cp874", "tis-620", "windows-1252", "latin-1"]
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"  encoding: {enc}")
            return df
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1,
        f"Could not decode {path} with any of {encodings}.")


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def rif_quantile(y: np.ndarray, tau: float) -> np.ndarray:
    q = np.quantile(y, tau)
    f_q = gaussian_kde(y, bw_method="silverman")(q)[0]
    return q + (tau - (y <= q).astype(float)) / f_q


def rif_ols_coef(y: np.ndarray, X: pd.DataFrame, tau: float, target: str) -> float:
    rif = rif_quantile(y, tau)
    Xc = sm.add_constant(X.values, has_constant="add")
    beta = np.linalg.lstsq(Xc, rif, rcond=None)[0]
    names = ["const"] + list(X.columns)
    return dict(zip(names, beta))[target]


def gop_ape(df: pd.DataFrame, covs: list, threshold: int, target: str) -> float:
    """
    Average partial effect of `target` on P(STAGE >= threshold).

    Implementation: probit on the binary indicator 1{STAGE >= threshold}.
    The APE is averaged across observations using the standard normal pdf.
    """
    y = (df[STAGE_VAR] >= threshold).astype(int).values
    X = df[covs].values
    Xc = sm.add_constant(X, has_constant="add")
    model = sm.Probit(y, Xc).fit(disp=False)
    beta = model.params
    target_idx = list(covs).index(target) + 1   # +1 for the constant
    xb = Xc @ beta
    pdf_xb = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * xb ** 2)
    ape = (pdf_xb * beta[target_idx]).mean()
    return float(ape)


def pct_change(baseline: float, lagged: float) -> float:
    if baseline == 0 or np.isnan(baseline):
        return np.nan
    return 100.0 * (lagged - baseline) / baseline


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        print("Tried these paths:")
        for p in CANDIDATE_PATHS:
            print(f"   {'✓' if p.exists() else '✗'}  {p}")
        print("\nFix: place microdata_analytical.csv in one of these locations,")
        print("or edit CANDIDATE_PATHS at the top of this script.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)

    needed_lag_cols = ["LOG_EMP_L1", "LOG_CAPITAL_L1",
                       "FOREIGN_LOW_L1", "FOREIGN_HIGH_L1", "HAS_LAG"]
    missing = [c for c in needed_lag_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing lagged columns: {missing}. The Establishment Survey is "
            "cross-sectional, so a multi-year merge is required to produce "
            "the lagged variables. Specifically:\n"
            "  1. Merge the 2022 ICT Survey with the 2021 (or earlier) "
            "Establishment Survey on a stable firm identifier "
            "(e.g. juristic-person ID).\n"
            "  2. For matched firms, create LOG_EMP_L1 = log(persons "
            "engaged in t-1 + 1) and LOG_CAPITAL_L1 similarly.\n"
            "  3. Set HAS_LAG = 1 for matched firms; HAS_LAG = 0 otherwise.\n"
            "  4. Re-run this script."
        )

    # Define samples
    df_full = df.dropna(subset=CONTEMP_COVS + ["DAI", STAGE_VAR]).reset_index(drop=True)
    df_lag  = df_full[df_full["HAS_LAG"] == 1].dropna(subset=LAGGED_COVS).reset_index(drop=True)

    print(f"Full sample (contemporaneous): {len(df_full):,}")
    print(f"Lagged subsample:              {len(df_lag):,}")
    print()

    rows = []

    # 1. LOG_EMP, median RIF
    base = rif_ols_coef(df_full["DAI"].values, df_full[CONTEMP_COVS], TAU_MEDIAN, "LOG_EMP")
    lag  = rif_ols_coef(df_lag["DAI"].values,  df_lag[LAGGED_COVS],  TAU_MEDIAN, "LOG_EMP_L1")
    rows.append({"Statistic": "LOG_EMP (median RIF)",
                 "Baseline":  round(base, 3),
                 "Lagged":    round(lag, 3),
                 "Delta_pct": round(pct_change(base, lag), 1)})

    # 2. LOG_CAPITAL, median RIF
    base = rif_ols_coef(df_full["DAI"].values, df_full[CONTEMP_COVS], TAU_MEDIAN, "LOG_CAPITAL")
    lag  = rif_ols_coef(df_lag["DAI"].values,  df_lag[LAGGED_COVS],  TAU_MEDIAN, "LOG_CAPITAL_L1")
    rows.append({"Statistic": "LOG_CAPITAL (median RIF)",
                 "Baseline":  round(base, 3),
                 "Lagged":    round(lag, 3),
                 "Delta_pct": round(pct_change(base, lag), 1)})

    # 3. FOREIGN_HIGH, GOP APE at y >= 1
    base = gop_ape(df_full, CONTEMP_COVS, threshold=1, target="FOREIGN_HIGH")
    lag  = gop_ape(df_lag,  LAGGED_COVS,  threshold=1, target="FOREIGN_HIGH_L1")
    rows.append({"Statistic": "FOREIGN_HIGH (y >= 1 APE)",
                 "Baseline":  round(base, 3),
                 "Lagged":    round(lag, 3),
                 "Delta_pct": round(pct_change(base, lag), 1)})

    # 4. FOREIGN_HIGH, GOP APE at y >= 4
    base = gop_ape(df_full, CONTEMP_COVS, threshold=4, target="FOREIGN_HIGH")
    lag  = gop_ape(df_lag,  LAGGED_COVS,  threshold=4, target="FOREIGN_HIGH_L1")
    rows.append({"Statistic": "FOREIGN_HIGH (y >= 4 APE)",
                 "Baseline":  round(base, 3),
                 "Lagged":    round(lag, 3),
                 "Delta_pct": round(pct_change(base, lag), 1)})

    # 5. FOREIGN_HIGH, RIF at tau = 0.90
    base = rif_ols_coef(df_full["DAI"].values, df_full[CONTEMP_COVS], TAU_HIGH, "FOREIGN_HIGH")
    lag  = rif_ols_coef(df_lag["DAI"].values,  df_lag[LAGGED_COVS],  TAU_HIGH, "FOREIGN_HIGH_L1")
    rows.append({"Statistic": "FOREIGN_HIGH (tau=0.90 RIF)",
                 "Baseline":  round(base, 3),
                 "Lagged":    round(lag, 3),
                 "Delta_pct": round(pct_change(base, lag), 1)})

    # Sample sizes
    rows.append({"Statistic": "Sample size",
                 "Baseline":  len(df_full),
                 "Lagged":    len(df_lag),
                 "Delta_pct": "—"})

    out = pd.DataFrame(rows)

    print("=" * 70)
    print("Lagged versus contemporaneous specifications — fills Table B6")
    print("=" * 70)
    print(out.to_string(index=False))

    out_path = OUTPUT_DIR / "table_b6_lagged_covariates.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
