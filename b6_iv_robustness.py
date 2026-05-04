"""
Table B6 — IV-based robustness check (replaces lagged-covariate spec)
=====================================================================

Purpose
-------
Re-estimate the headline GOP and median-RIF specifications using an
instrumental-variables approach to address endogeneity concerns
flagged in §6.4 (vi) and §8.3 (i), without requiring a second-year
panel merge.

Identification strategy
-----------------------
For each firm i, the firm-level regressor x_{i} (LOG_EMP, LOG_CAPITAL,
FOREIGN_HIGH) is instrumented by its leave-one-out peer-cell mean
within the TSIC × REG cell:

   x_{i}^{IV} = (1 / (n_c - 1)) * sum_{j in cell c, j != i} x_j

This "leave-one-out cell mean" identifies effects from variation in
the peer environment of firm i, which plausibly shapes firm i's
exposure to digital adoption pressures (relative-advantage perception,
competitive dynamics, supplier readiness) but is not directly
determined by firm i's own outcome decisions.

Conceptually similar to:
  - Bartik (1991) "shift-share" instruments in regional economics;
  - Manski (1993) reflection problem mitigation via leave-one-out;
  - peer-effect identification in firm-level studies (e.g., Bloom,
    Schankerman, & Van Reenen, 2013, Econometrica).

Validity discussion
-------------------
  Relevance: peer-cell means strongly predict own values for size
    (firms cluster by industry-region size profile) and capital
    (regulatory and sector-specific capital intensity). Foreign
    ownership shows weaker but non-zero clustering (foreign firms
    co-locate in EEC and BoI-promoted zones).

  Exogeneity: assumes peer firms' characteristics affect firm i's
    digital adoption only through firm i's own characteristics — i.e.,
    no direct peer-effect spillover in adoption choices. This is
    a defensible assumption in a cross-sectional setting where firms
    cannot rapidly reorganise their TSIC-REG cell membership.

Specifications reported
-----------------------
  - LOG_EMP at the median (tau = 0.50) RIF
  - LOG_CAPITAL at the median (tau = 0.50) RIF
  - FOREIGN_HIGH at GOP threshold y >= 1 (entry margin APE)
  - FOREIGN_HIGH at GOP threshold y >= 4 (top-stage APE)
  - FOREIGN_HIGH at tau = 0.90 RIF (intensity margin)

Each row reports baseline (OLS/probit) versus IV (2SLS/IV-probit)
estimates and the percentage change.

Run
---
  python b6_iv_robustness.py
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

TAU_MEDIAN = 0.50
TAU_HIGH = 0.90

# Endogenous regressors (instrumented by their peer-cell means)
ENDOG_VARS = ["LOG_EMP", "LOG_CAPITAL", "FOREIGN_HIGH"]

# Exogenous controls (NOT instrumented)
EXOG_CONTROLS = ["LOG_AGE", "HAS_CAPITAL", "FOREIGN_LOW",
                 "REG_BKKV", "SECTOR_2", "SECTOR_3D"]

ALL_COVS = ENDOG_VARS + EXOG_CONTROLS

# Variables for cell construction.
# Use the raw 2-digit TSIC and 6-region NSO codes (TSIC_2DG x REG_RAW)
# for fine-grained cells. This typically yields 100-200 cells, providing
# enough variation to identify the IV separately from the binary
# REG_BKKV / SECTOR_2 / SECTOR_3D controls (which are functions of the
# raw codes but coarser).
CELL_VARS = ["TSIC_2DG", "REG_RAW"]
MIN_CELL_SIZE = 30   # drop firms in cells smaller than this for IV stability

STAGE_VAR = "STAGE"


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def read_csv_robust(path: Path) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "cp874", "tis-620", "windows-1252", "latin-1"]
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            print(f"  encoding: {enc}")
            return df
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Could not decode {path}.")


def build_loo_means(df: pd.DataFrame, target_var: str, cell_vars: list) -> np.ndarray:
    """
    Leave-one-out cell mean of target_var, where the cell is defined by
    the cross-product of cell_vars.

    For firm i in cell c with size n_c and own value x_i:
        loo_i = (S_c - x_i) / (n_c - 1)
    where S_c is the cell sum.

    Returns NaN for singleton cells; we will mean-impute these.
    """
    g = df.groupby(cell_vars)
    n_c = g[target_var].transform("count")
    S_c = g[target_var].transform("sum")
    loo = (S_c - df[target_var]) / (n_c - 1).replace(0, np.nan)
    # Singleton cells: replace with global mean
    loo = loo.fillna(df[target_var].mean())
    return loo.values


def first_stage_diagnostics(df: pd.DataFrame, endog: str,
                             instruments: list, exog: list) -> dict:
    """First-stage F statistic for instrument relevance (manual computation
    for robustness across statsmodels versions)."""
    Z_full = df[instruments + exog].values
    Z_full = sm.add_constant(Z_full, has_constant="add")
    y = df[endog].values
    model = sm.OLS(y, Z_full).fit()
    n_instr = len(instruments)

    # Compute F-statistic manually: F = (RSS_r - RSS_u) / n_instr / (RSS_u / df)
    # via comparing full vs restricted model
    Z_restricted = df[exog].values
    Z_restricted = sm.add_constant(Z_restricted, has_constant="add")
    model_r = sm.OLS(y, Z_restricted).fit()

    rss_u = ((y - model.fittedvalues) ** 2).sum()
    rss_r = ((y - model_r.fittedvalues) ** 2).sum()
    df_resid = len(y) - Z_full.shape[1]
    F = ((rss_r - rss_u) / n_instr) / (rss_u / df_resid)

    from scipy.stats import f as f_dist
    p_value = 1.0 - f_dist.cdf(F, n_instr, df_resid)

    return {
        "endog": endog,
        "first_stage_R2": model.rsquared,
        "first_stage_F": float(F),
        "first_stage_F_pvalue": float(p_value)
    }


def rif_quantile(y: np.ndarray, tau: float) -> np.ndarray:
    q = np.quantile(y, tau)
    f_q = gaussian_kde(y, bw_method="silverman")(q)[0]
    return q + (tau - (y <= q).astype(float)) / f_q


def rif_iv_2sls(df: pd.DataFrame, tau: float, target: str,
                endog: list, exog: list, instr_map: dict) -> float:
    """
    2SLS estimation of the RIF regression.

    Step 1: For each endogenous regressor, fit linear regression on
            (instruments + exog) and obtain fitted values.
    Step 2: Replace endogenous regressors with fitted values and run
            OLS of RIF on (fitted endog + exog).

    Returns the coefficient on `target`.
    """
    rif = rif_quantile(df["DAI"].values, tau)
    n = len(df)

    # First stage: fitted values for each endogenous variable
    fitted = pd.DataFrame(index=df.index)
    for ev in endog:
        instruments = instr_map[ev]
        Z = df[instruments + exog].values
        Z = sm.add_constant(Z)
        y = df[ev].values
        beta_fs = np.linalg.lstsq(Z, y, rcond=None)[0]
        fitted[ev] = Z @ beta_fs

    # Second stage
    X2 = np.column_stack([fitted.values, df[exog].values])
    X2 = sm.add_constant(X2)
    beta_2s = np.linalg.lstsq(X2, rif, rcond=None)[0]
    names = ["const"] + endog + exog
    return dict(zip(names, beta_2s))[target]


def rif_ols_coef(y: np.ndarray, X: pd.DataFrame, tau: float, target: str) -> float:
    rif = rif_quantile(y, tau)
    Xc = sm.add_constant(X.values, has_constant="add")
    beta = np.linalg.lstsq(Xc, rif, rcond=None)[0]
    names = ["const"] + list(X.columns)
    return dict(zip(names, beta))[target]


def fit_probit_robust(y: np.ndarray, Xc: np.ndarray):
    """Fit probit with multiple solver fallbacks; return None if all fail."""
    for method in ["newton", "bfgs", "lbfgs", "nm"]:
        try:
            return sm.Probit(y, Xc).fit(disp=False, maxiter=200, method=method)
        except (np.linalg.LinAlgError, Exception):
            continue
    return None


def gop_ape_ols(df: pd.DataFrame, covs: list, threshold: int, target: str) -> float:
    y = (df[STAGE_VAR] >= threshold).astype(int).values
    X = df[covs].values
    Xc = sm.add_constant(X, has_constant="add")
    model = fit_probit_robust(y, Xc)
    if model is None:
        return np.nan
    beta = model.params
    target_idx = list(covs).index(target) + 1
    xb = Xc @ beta
    pdf_xb = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * xb ** 2)
    return float((pdf_xb * beta[target_idx]).mean())


def gop_ape_iv(df: pd.DataFrame, threshold: int, target: str,
               endog: list, exog: list, instr_map: dict) -> float:
    """IV-probit via control function: project endog on instruments,
    include first-stage residuals as control function in probit."""
    y = (df[STAGE_VAR] >= threshold).astype(int).values

    residuals = pd.DataFrame(index=df.index)
    fitted = pd.DataFrame(index=df.index)
    for ev in endog:
        instruments = instr_map[ev]
        Z = df[instruments + exog].values
        Zc = sm.add_constant(Z, has_constant="add")
        beta_fs = np.linalg.lstsq(Zc, df[ev].values, rcond=None)[0]
        fitted[ev] = Zc @ beta_fs
        residuals[ev + "_resid"] = df[ev].values - fitted[ev].values

    X_design = np.column_stack([fitted.values, df[exog].values, residuals.values])
    Xc = sm.add_constant(X_design, has_constant="add")
    model = fit_probit_robust(y, Xc)
    if model is None:
        return np.nan
    beta = model.params

    target_idx = list(endog).index(target) + 1
    xb = Xc @ beta
    pdf_xb = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * xb ** 2)
    return float((pdf_xb * beta[target_idx]).mean())


def pct_change(baseline: float, alt: float) -> float:
    if baseline == 0 or np.isnan(baseline) or np.isnan(alt):
        return np.nan
    return 100.0 * (alt - baseline) / baseline


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        for p in CANDIDATE_PATHS:
            print(f"   {'OK ' if p.exists() else 'NO '} {p}")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)

    # Ensure cell variables are present
    missing_cells = [c for c in CELL_VARS if c not in df.columns]
    if missing_cells:
        print(f"\nERROR: cell variables missing from analytical file: {missing_cells}")
        print("Re-run preprocessing.py to regenerate the analytical file with")
        print("TSIC_2DG and REG_RAW columns retained (latest version).")
        return

    df = df.dropna(subset=ALL_COVS + ["DAI", STAGE_VAR] + CELL_VARS).reset_index(drop=True)
    print(f"Sample size after dropping missing values: {len(df):,}")

    # Drop firms in tiny cells where leave-one-out cell mean is not
    # meaningfully identified
    cell_id = df[CELL_VARS].astype(str).agg("-".join, axis=1)
    cell_size = cell_id.map(cell_id.value_counts())
    n_unique_cells_pre = cell_id.nunique()
    df = df[cell_size >= MIN_CELL_SIZE].reset_index(drop=True)
    cell_id = df[CELL_VARS].astype(str).agg("-".join, axis=1)
    n_unique_cells = cell_id.nunique()
    print(f"  Cells (TSIC_2DG x REG): {n_unique_cells_pre} -> {n_unique_cells} after MIN_CELL_SIZE={MIN_CELL_SIZE}")
    print(f"  Sample after cell-size filter: {len(df):,}")

    # ----------------------------------------------------------------
    # Build leave-one-out peer-cell instruments
    # ----------------------------------------------------------------
    print("\nBuilding leave-one-out peer-cell means...")
    df["IV_LOG_EMP"]      = build_loo_means(df, "LOG_EMP",      CELL_VARS)
    df["IV_LOG_CAPITAL"]  = build_loo_means(df, "LOG_CAPITAL",  CELL_VARS)
    df["IV_FOREIGN_HIGH"] = build_loo_means(df, "FOREIGN_HIGH", CELL_VARS)

    instr_map = {
        "LOG_EMP":      ["IV_LOG_EMP"],
        "LOG_CAPITAL":  ["IV_LOG_CAPITAL"],
        "FOREIGN_HIGH": ["IV_FOREIGN_HIGH"]
    }

    # ----------------------------------------------------------------
    # First-stage diagnostics (instrument relevance)
    # ----------------------------------------------------------------
    print("\nFirst-stage diagnostics (instrument relevance):")
    print("=" * 70)
    fs_rows = []
    weak_instruments = set()
    for ev in ENDOG_VARS:
        diag = first_stage_diagnostics(df, ev, instr_map[ev], EXOG_CONTROLS)
        fs_rows.append(diag)
        relevance = "STRONG" if diag["first_stage_F"] > 10 else "WEAK (F<10)"
        if diag["first_stage_F"] <= 10:
            weak_instruments.add(ev)
        print(f"  {ev:14s}  R^2={diag['first_stage_R2']:.4f}  "
              f"F={diag['first_stage_F']:.1f}  ({relevance})")

    if weak_instruments:
        print(f"\n  WARNING: weak instruments for: {sorted(weak_instruments)}")
        print( "           IV estimates for these will be reported as n/a")
        print( "           (Stock-Yogo critical value F > 10 for valid inference).")

    # ----------------------------------------------------------------
    # Compute baseline (OLS) and IV estimates
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Baseline (OLS/probit) vs IV-2SLS — fills Table B6")
    print("=" * 70)

    rows = []
    NA = "n/a (weak inst.)"

    # 1. LOG_EMP, median RIF
    base = rif_ols_coef(df["DAI"].values, df[ALL_COVS], TAU_MEDIAN, "LOG_EMP")
    if "LOG_EMP" in weak_instruments:
        iv, delta = NA, NA
    else:
        iv = rif_iv_2sls(df, TAU_MEDIAN, "LOG_EMP", ENDOG_VARS, EXOG_CONTROLS, instr_map)
        delta = round(pct_change(base, iv), 1)
        iv = round(iv, 3)
    rows.append({"Statistic": "LOG_EMP (median RIF)",
                 "Baseline": round(base, 3), "IV": iv, "Delta_pct": delta})

    # 2. LOG_CAPITAL, median RIF
    base = rif_ols_coef(df["DAI"].values, df[ALL_COVS], TAU_MEDIAN, "LOG_CAPITAL")
    if "LOG_CAPITAL" in weak_instruments:
        iv, delta = NA, NA
    else:
        iv = rif_iv_2sls(df, TAU_MEDIAN, "LOG_CAPITAL", ENDOG_VARS, EXOG_CONTROLS, instr_map)
        delta = round(pct_change(base, iv), 1)
        iv = round(iv, 3)
    rows.append({"Statistic": "LOG_CAPITAL (median RIF)",
                 "Baseline": round(base, 3), "IV": iv, "Delta_pct": delta})

    # 3. FOREIGN_HIGH, GOP APE at y >= 1
    base = gop_ape_ols(df, ALL_COVS, threshold=1, target="FOREIGN_HIGH")
    if "FOREIGN_HIGH" in weak_instruments:
        iv, delta = NA, NA
    else:
        iv = gop_ape_iv(df, threshold=1, target="FOREIGN_HIGH",
                        endog=ENDOG_VARS, exog=EXOG_CONTROLS, instr_map=instr_map)
        delta = round(pct_change(base, iv), 1)
        iv = round(iv, 3)
    rows.append({"Statistic": "FOREIGN_HIGH (y>=1 APE)",
                 "Baseline": round(base, 3), "IV": iv, "Delta_pct": delta})

    # 4. FOREIGN_HIGH, GOP APE at y >= 4
    base = gop_ape_ols(df, ALL_COVS, threshold=4, target="FOREIGN_HIGH")
    if "FOREIGN_HIGH" in weak_instruments:
        iv, delta = NA, NA
    else:
        iv = gop_ape_iv(df, threshold=4, target="FOREIGN_HIGH",
                        endog=ENDOG_VARS, exog=EXOG_CONTROLS, instr_map=instr_map)
        delta = round(pct_change(base, iv), 1)
        iv = round(iv, 3)
    rows.append({"Statistic": "FOREIGN_HIGH (y>=4 APE)",
                 "Baseline": round(base, 3), "IV": iv, "Delta_pct": delta})

    # 5. FOREIGN_HIGH, RIF at tau = 0.90
    base = rif_ols_coef(df["DAI"].values, df[ALL_COVS], TAU_HIGH, "FOREIGN_HIGH")
    if "FOREIGN_HIGH" in weak_instruments:
        iv, delta = NA, NA
    else:
        iv = rif_iv_2sls(df, TAU_HIGH, "FOREIGN_HIGH", ENDOG_VARS, EXOG_CONTROLS, instr_map)
        delta = round(pct_change(base, iv), 1)
        iv = round(iv, 3)
    rows.append({"Statistic": "FOREIGN_HIGH (tau=0.90 RIF)",
                 "Baseline": round(base, 3), "IV": iv, "Delta_pct": delta})

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))

    # Also save first-stage diagnostics for the Appendix
    fs_df = pd.DataFrame(fs_rows)

    out_path1 = OUTPUT_DIR / "table_b6_iv_robustness.csv"
    out_path2 = OUTPUT_DIR / "table_b6_first_stage.csv"
    out.to_csv(out_path1, index=False)
    fs_df.to_csv(out_path2, index=False)
    print(f"\nSaved IV results to:        {out_path1}")
    print(f"Saved first-stage diag. to: {out_path2}")


if __name__ == "__main__":
    main()
