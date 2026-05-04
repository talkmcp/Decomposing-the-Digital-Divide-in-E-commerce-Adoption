"""
Tables A1 + A2 — Generalised Ordered Probit (GOP) and Brant test
=================================================================

Estimates the generalised-ordered-probit model on the 5-stage adoption
ladder (STAGE = 0..4), allowing each covariate's coefficient to vary
across the four cumulative thresholds (y >= 1, y >= 2, y >= 3, y >= 4).
Standard errors are clustered at the 4-digit ISIC level (here 2-digit
TSIC; modify CLUSTER_VAR if a finer industry code is available).

Then performs a Brant (1990) test of the proportional-odds assumption,
variable by variable.

Implementation
--------------
  1. Estimate four binary probit models, one per cumulative threshold.
  2. Cluster-robust SEs via sandwich estimator at TSIC_2DG level.
  3. Brant test = chi-squared comparing each variable's coefficients
     across thresholds against the null of equality.

Output
------
  output/table_a1_gop_coefficients.csv
  output/table_a2_brant_test.csv

Run
---
  python a01_gop_brant.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
from scipy.stats import chi2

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

# Note: HAS_CAPITAL is correlated with LOG_CAPITAL; we exclude it from
# GOP to avoid collinearity (it is included in RIF where it carries
# additional variation at the extensive margin).

CLUSTER_VAR = "TSIC_2DG"
THRESHOLDS = [1, 2, 3, 4]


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


def cluster_robust_cov(model, X, cluster_ids):
    """Cluster-robust sandwich variance: V = (X'X)^-1 sum(g_c g_c') (X'X)^-1
    where g_c is the sum of score vectors over observations in cluster c.
    """
    n = len(X)
    K = X.shape[1]
    # Scores: for probit, score_i = (y_i - phi(xb)/Phi(xb) etc.); we use
    # sm's residuals * X as a clean approximation of the score.
    res_pearson = model.resid_response
    scores = X * res_pearson[:, None]
    unique = np.unique(cluster_ids)
    G = np.zeros((K, K))
    for c in unique:
        idx = cluster_ids == c
        s_c = scores[idx].sum(axis=0)
        G += np.outer(s_c, s_c)
    XtX_inv = np.linalg.pinv(X.T @ X)
    n_c = len(unique)
    dof_correction = (n_c / (n_c - 1)) * ((n - 1) / (n - K))
    return dof_correction * (XtX_inv @ G @ XtX_inv)


def fit_probit_clustered(y, X, cluster_ids):
    Xc = sm.add_constant(X, has_constant="add")
    model = sm.Probit(y, Xc).fit(disp=False, maxiter=200)
    cov = cluster_robust_cov(model, Xc, cluster_ids)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    return model.params, se, cov


def stars(coef, se):
    if se == 0 or np.isnan(se):
        return ""
    z = abs(coef) / se
    if z > 2.576: return "***"
    if z > 1.960: return "**"
    if z > 1.645: return "*"
    return ""


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)
    df = df.dropna(subset=COVARIATES + ["STAGE", CLUSTER_VAR]).reset_index(drop=True)
    print(f"Sample size: {len(df):,}")

    cluster_ids = df[CLUSTER_VAR].values
    X = df[COVARIATES].values

    print("\nEstimating four cumulative-threshold probits...")
    print("=" * 70)

    # Store params and covariance matrices per threshold
    all_params = {}
    all_cov = {}
    all_se = {}

    for thr in THRESHOLDS:
        y = (df["STAGE"] >= thr).astype(int).values
        params, se, cov = fit_probit_clustered(y, X, cluster_ids)
        all_params[thr] = params
        all_se[thr] = se
        all_cov[thr] = cov
        print(f"  y >= {thr}: n={len(y):,}, mean(y)={y.mean():.3f}")

    # -------------------------------------------------------------------
    # Table A1: GOP coefficients with clustered SE
    # -------------------------------------------------------------------
    rows = []
    for i, var in enumerate(COVARIATES):
        # +1 for constant offset
        coefs = {thr: all_params[thr][i + 1] for thr in THRESHOLDS}
        ses   = {thr: all_se[thr][i + 1]    for thr in THRESHOLDS}
        row = {"Variable": var}
        for thr in THRESHOLDS:
            c = coefs[thr]
            s = ses[thr]
            row[f"y>={thr}"] = f"{c:.3f}{stars(c, s)} ({s:.3f})"
        rows.append(row)
    rows.append({"Variable": "Observations",
                 **{f"y>={thr}": f"{len(df):,}" for thr in THRESHOLDS}})
    a1 = pd.DataFrame(rows)

    print("\nTable A1: GOP coefficients")
    print("=" * 70)
    print(a1.to_string(index=False))

    a1.to_csv(OUTPUT_DIR / "table_a1_gop_coefficients.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'table_a1_gop_coefficients.csv'}")

    # -------------------------------------------------------------------
    # Table A2: Brant test (variable-by-variable proportional-odds test)
    # -------------------------------------------------------------------
    # For each variable, test H0: beta_thr1 = beta_thr2 = beta_thr3 = beta_thr4
    # Wald statistic: (R*beta)' (R*V*R')^-1 (R*beta) ~ chi2(df=3)
    # where beta stacks coefficients across thresholds, V is block-diag.
    rows_brant = []
    for i, var in enumerate(COVARIATES):
        # Stack the variable's coefficient across 4 thresholds
        beta_stack = np.array([all_params[thr][i + 1] for thr in THRESHOLDS])
        # Block-diagonal covariance (thresholds estimated independently)
        cov_diag = np.diag([all_cov[thr][i + 1, i + 1] for thr in THRESHOLDS])
        # Restriction: differences across thresholds equal zero
        # R is 3x4: [[1,-1,0,0],[1,0,-1,0],[1,0,0,-1]]
        R = np.array([[1, -1, 0, 0],
                      [1, 0, -1, 0],
                      [1, 0, 0, -1]])
        R_beta = R @ beta_stack
        R_cov = R @ cov_diag @ R.T
        try:
            chi2_stat = R_beta @ np.linalg.solve(R_cov, R_beta)
            df_brant = 3
            p_value = 1.0 - chi2.cdf(chi2_stat, df_brant)
            reject = p_value < 0.05
            verdict = "Reject (p < 0.05)" if reject else "Fail to reject"
        except np.linalg.LinAlgError:
            chi2_stat = np.nan
            p_value = np.nan
            verdict = "Singular (could not invert)"
        rows_brant.append({"Variable": var,
                           "chi2": round(chi2_stat, 4) if not np.isnan(chi2_stat) else "n/a",
                           "df": df_brant,
                           "p_value": round(p_value, 4) if not np.isnan(p_value) else "n/a",
                           "Verdict": verdict})
    a2 = pd.DataFrame(rows_brant)

    print("\nTable A2: Brant test of proportional-odds assumption")
    print("=" * 70)
    print(a2.to_string(index=False))

    a2.to_csv(OUTPUT_DIR / "table_a2_brant_test.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'table_a2_brant_test.csv'}")


if __name__ == "__main__":
    main()
