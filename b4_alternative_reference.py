"""
Table B4 — Alternative reference-group decomposition of the size gap
=====================================================================

Purpose
-------
Re-estimate the median-quantile (τ = 0.50) Oaxaca–Blinder decomposition
of the large–SME size gap under three reference-group choices:

  1. Type I  (baseline): group B = SMEs as the reference  (already in Table A4a)
  2. Type II:            group A = large firms as the reference
  3. Pooled (Neumark, 1988): pooled coefficient vector across both groups

Input
-----
A microdata file `microdata.csv` (or .dta) containing one row per
establishment, with the following columns at minimum:

  DAI            continuous Digital Adoption Index (standardised)
  SIZE_LARGE     1 if firm has > 100 persons engaged, 0 otherwise (the SME
                 group is everyone with SIZE_LARGE == 0)
  LOG_EMP        log(persons engaged + 1)
  LOG_AGE        log(years in operation + 1)
  LOG_CAPITAL    log(registered capital + 1)
  HAS_CAPITAL    1 if registered capital > 0, 0 otherwise
  FOREIGN_LOW    1 if foreign ownership < 10%, 0 otherwise
  FOREIGN_HIGH   1 if foreign ownership ≥ 10%, 0 otherwise
  REG_BKKV       1 if Bangkok or vicinity, 0 otherwise
  SECTOR_2       1 if manufacturing/construction, 0 otherwise
  SECTOR_3D      1 if other services (transport/hospitals), 0 otherwise

Output
------
A printed summary that fills the [tbc] cells in Table B4 of Appendix B.

Method
------
1. Compute the RIF for the median (τ = 0.50) of the DAI distribution.
2. Run RIF–OLS separately for each group and for the pooled sample.
3. Decompose the gap using the appropriate reference vector.
4. Bootstrap the standard errors with 1,000 replications.

Dependencies
------------
  pip install pandas numpy statsmodels scipy

Run
---
  python b4_alternative_reference.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import gaussian_kde
from pathlib import Path

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------
# Input file resolution: try the explicit path first, then fall back
# to common locations relative to this script. This makes the script
# work whether you run it from src/, from the project root, or with
# absolute path.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent              # IRF_decomp/

CANDIDATE_PATHS = [
    Path(r"C:\Users\montc\Dropbox\PythonProj\IRF_decomp\data\microdata_analytical.csv"),
    PROJECT_ROOT / "data" / "microdata_analytical.csv",
    SCRIPT_DIR / "microdata_analytical.csv",
    Path.cwd() / "microdata_analytical.csv",
]
INPUT_PATH = next((p for p in CANDIDATE_PATHS if p.exists()), CANDIDATE_PATHS[0])

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTCOME    = "DAI"
GROUP_VAR  = "SIZE_LARGE"                   # 1 = large (group A), 0 = SME (group B)
COVARIATES = [
    "LOG_EMP", "LOG_AGE", "LOG_CAPITAL", "HAS_CAPITAL",
    "FOREIGN_LOW", "FOREIGN_HIGH", "REG_BKKV", "SECTOR_2", "SECTOR_3D"
]
TAU = 0.50
N_BOOT = 1000
RNG = np.random.default_rng(20260504)

def read_csv_robust(path: Path) -> pd.DataFrame:
    """
    Read a CSV file that may use one of several encodings commonly
    found in Thai government microdata (UTF-8, UTF-8 with BOM, TIS-620,
    CP874, Windows-1252). Tries each encoding in turn until one
    succeeds.
    """
    encodings = ["utf-8", "utf-8-sig", "cp874", "tis-620", "windows-1252", "latin-1"]
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"  encoding: {enc}")
            return df
        except (UnicodeDecodeError, UnicodeError) as e:
            last_err = e
            continue
    raise UnicodeDecodeError(
        "utf-8", b"", 0, 1,
        f"Could not decode {path} with any of {encodings}. Last error: {last_err}"
    )


# -------------------------------------------------------------------
# RIF for the τ-th quantile of a continuous outcome
# -------------------------------------------------------------------
def rif_quantile(y: np.ndarray, tau: float) -> np.ndarray:
    """
    Recentred-influence function for the τ-th quantile.
        RIF(y; q_tau) = q_tau + (tau - 1{y <= q_tau}) / f(q_tau)
    The density at q_tau is estimated by Gaussian KDE with Silverman's rule.
    """
    q = np.quantile(y, tau)
    kde = gaussian_kde(y, bw_method="silverman")
    f_q = kde(q)[0]
    return q + (tau - (y <= q).astype(float)) / f_q


# -------------------------------------------------------------------
# OLS regression of RIF on X (returns coefficient vector incl. constant)
# -------------------------------------------------------------------
def rif_ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = sm.add_constant(X, has_constant="add")
    return np.linalg.lstsq(Xc, y, rcond=None)[0]


# -------------------------------------------------------------------
# Decomposition for one reference choice
# -------------------------------------------------------------------
def decompose(df: pd.DataFrame, ref: str) -> dict:
    """
    ref ∈ {"B", "A", "pooled"}
      "B"      → composition uses β_B (baseline, Type I)
      "A"      → composition uses β_A (Type II)
      "pooled" → composition uses β_pooled (Neumark 1988)
    """
    A = df[df[GROUP_VAR] == 1]                       # large firms
    B = df[df[GROUP_VAR] == 0]                       # SMEs

    rif_A = rif_quantile(A[OUTCOME].values, TAU)
    rif_B = rif_quantile(B[OUTCOME].values, TAU)

    XA = A[COVARIATES].values
    XB = B[COVARIATES].values

    beta_A = rif_ols(rif_A, XA)
    beta_B = rif_ols(rif_B, XB)

    # Pooled coefficients (Neumark 1988): regression on the full sample
    if ref == "pooled":
        rif_full = rif_quantile(df[OUTCOME].values, TAU)
        X_full = df[COVARIATES].values
        beta_pool = rif_ols(rif_full, X_full)
        beta_ref = beta_pool
    elif ref == "A":
        beta_ref = beta_A
    elif ref == "B":
        beta_ref = beta_B
    else:
        raise ValueError(f"Unknown reference: {ref}")

    # Add a column of ones for the constant
    XA_c = np.column_stack([np.ones(len(XA)), XA])
    XB_c = np.column_stack([np.ones(len(XB)), XB])

    mean_A = XA_c.mean(axis=0)
    mean_B = XB_c.mean(axis=0)

    # Total gap at the τ-th quantile (population values)
    nu_A = np.quantile(A[OUTCOME].values, TAU)
    nu_B = np.quantile(B[OUTCOME].values, TAU)
    total_gap = nu_A - nu_B

    if ref == "B":
        composition = (mean_A - mean_B) @ beta_B
        structure   = mean_A @ (beta_A - beta_B)
    elif ref == "A":
        composition = (mean_A - mean_B) @ beta_A
        structure   = mean_B @ (beta_A - beta_B)
    else:  # pooled
        composition = (mean_A - mean_B) @ beta_ref
        structure_A = mean_A @ (beta_A - beta_ref)
        structure_B = mean_B @ (beta_ref - beta_B)
        structure   = structure_A + structure_B

    return {
        "reference":   ref,
        "total_gap":   float(total_gap),
        "composition": float(composition),
        "structure":   float(structure)
    }


# -------------------------------------------------------------------
# Bootstrap the three reference choices simultaneously
# -------------------------------------------------------------------
def bootstrap_decompose(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = {ref: {"total": [], "comp": [], "struc": []} for ref in ("B", "A", "pooled")}
    n = len(df)
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        boot = df.iloc[idx]
        for ref in ("B", "A", "pooled"):
            r = decompose(boot, ref)
            out[ref]["total"].append(r["total_gap"])
            out[ref]["comp"].append(r["composition"])
            out[ref]["struc"].append(r["structure"])

    rows = []
    for ref in ("B", "A", "pooled"):
        rows.append({
            "reference":      ref,
            "total_mean":     np.mean(out[ref]["total"]),
            "total_ci_lo":    np.percentile(out[ref]["total"], 2.5),
            "total_ci_hi":    np.percentile(out[ref]["total"], 97.5),
            "comp_mean":      np.mean(out[ref]["comp"]),
            "comp_ci_lo":     np.percentile(out[ref]["comp"], 2.5),
            "comp_ci_hi":     np.percentile(out[ref]["comp"], 97.5),
            "struc_mean":     np.mean(out[ref]["struc"]),
            "struc_ci_lo":    np.percentile(out[ref]["struc"], 2.5),
            "struc_ci_hi":    np.percentile(out[ref]["struc"], 97.5)
        })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not INPUT_PATH.exists():
        print("ERROR: input file not found.")
        print(f"Tried these paths:")
        for p in CANDIDATE_PATHS:
            print(f"   {'✓' if p.exists() else '✗'}  {p}")
        print("\nFix: place microdata_analytical.csv in one of these locations,")
        print("or edit CANDIDATE_PATHS at the top of this script.")
        return

    print(f"Reading: {INPUT_PATH}")
    df = read_csv_robust(INPUT_PATH)
    df = df.dropna(subset=[OUTCOME, GROUP_VAR] + COVARIATES).reset_index(drop=True)

    print(f"Sample size: {len(df):,}")
    print(f"  Group A (large): {(df[GROUP_VAR] == 1).sum():,}")
    print(f"  Group B (SME):   {(df[GROUP_VAR] == 0).sum():,}")
    print()

    print("=" * 70)
    print("Point estimates at τ = 0.50")
    print("=" * 70)
    for ref in ("B", "A", "pooled"):
        r = decompose(df, ref)
        label = {"B": "Type I (B = SMEs)", "A": "Type II (A = large)",
                 "pooled": "Pooled (Neumark, 1988)"}[ref]
        print(f"\n  {label}")
        print(f"    Total gap   : {r['total_gap']:7.3f}")
        print(f"    Composition : {r['composition']:7.3f}")
        print(f"    Structure   : {r['structure']:7.3f}")
        print(f"    (Comp + Struc = {r['composition'] + r['structure']:.3f})")

    print()
    print("=" * 70)
    print(f"Bootstrap 95% CI ({N_BOOT} replicates) — fills Table B4")
    print("=" * 70)
    boot = bootstrap_decompose(df, N_BOOT)
    print(boot.round(3).to_string(index=False))

    out_path = OUTPUT_DIR / "table_b4_alternative_reference.csv"
    boot.to_csv(out_path, index=False)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
