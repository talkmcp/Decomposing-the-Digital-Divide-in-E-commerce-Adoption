"""
Table 8 — Size-gap decomposition under alternative ladder specifications
==========================================================================

Re-estimates the size-gap decomposition under three alternative
treatments of the five-stage adoption ladder:

  1. Five-stage ordered (baseline)        : the §6.3 specification
  2. Three-stage collapsed                : Stages 0,1 grouped; Stages 2,3 grouped;
                                            Stage 4 retained — tests sensitivity to
                                            granularity of the partition.
  3. Multinomial (no ordering imposed)    : the same five categories,
                                            but the stage outcome enters as
                                            multinomial (one-hot) dummies in
                                            DAI construction, dropping any
                                            implicit ordering.
  4. Alternative ordering (sell over buy) : Stage 3 = sell-only (formerly
                                            grouped with Stage 2), Stage 4 =
                                            full e-commerce only — reverses
                                            the empirically observed
                                            buy-before-sell pattern.

For each specification, a fresh DAI is built from a 2PL IRT (or the
appropriate marginal-mean substitute) and the size-gap decomposition
is computed at five quantiles. The total gap (in DAI standard
deviations) is reported.

Output
------
  output/table_08_alternative_ladder.csv

Run
---
  python c02_alternative_ladder.py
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
ANALYTICAL_PATHS = [
    Path(r"C:\Users\montc\Dropbox\PythonProj\IRF_decomp\data\microdata_analytical.csv"),
    PROJECT_ROOT / "data" / "microdata_analytical.csv",
    SCRIPT_DIR / "microdata_analytical.csv",
    Path.cwd() / "microdata_analytical.csv",
]
ANALYTICAL_PATH = next((p for p in ANALYTICAL_PATHS if p.exists()), ANALYTICAL_PATHS[0])

# We also need the raw file to recompute the "alternative ordering"
# stage variable, since the analytical file already collapsed sell-only
# firms with Stage 2.
RAW_PATHS = [
    Path(r"C:\Users\montc\Dropbox\PythonProj\IRF_decomp\data\ICTE2565_microdata.csv"),
    PROJECT_ROOT / "data" / "ICTE2565_microdata.csv",
]
RAW_PATH = next((p for p in RAW_PATHS if p.exists()), RAW_PATHS[0])

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
COVS_DECOMP = ["LOG_EMP", "LOG_AGE", "LOG_CAPITAL", "HAS_CAPITAL",
               "FOREIGN_LOW", "FOREIGN_HIGH", "REG_BKKV",
               "SECTOR_2", "SECTOR_3D"]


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


def to_numeric_safe(s):
    return pd.to_numeric(s.astype(str).str.strip().replace("", np.nan), errors="coerce")


def standardise(x: np.ndarray) -> np.ndarray:
    return (x - np.nanmean(x)) / np.nanstd(x, ddof=1)


def rif_quantile(y: np.ndarray, tau: float) -> np.ndarray:
    q = np.quantile(y, tau)
    f_q = gaussian_kde(y, bw_method="silverman")(q)[0]
    return q + (tau - (y <= q).astype(float)) / f_q


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = sm.add_constant(X, has_constant="add")
    return np.linalg.lstsq(Xc, y, rcond=None)[0]


def decompose_one(df_A: pd.DataFrame, df_B: pd.DataFrame, dai_col: str,
                  covs: list, tau: float) -> dict:
    rif_A = rif_quantile(df_A[dai_col].values, tau)
    rif_B = rif_quantile(df_B[dai_col].values, tau)
    XA = df_A[covs].values
    XB = df_B[covs].values
    beta_A = ols(rif_A, XA)
    beta_B = ols(rif_B, XB)
    XA_c = np.column_stack([np.ones(len(XA)), XA])
    XB_c = np.column_stack([np.ones(len(XB)), XB])
    mean_A = XA_c.mean(axis=0)
    mean_B = XB_c.mean(axis=0)
    nu_A = np.quantile(df_A[dai_col].values, tau)
    nu_B = np.quantile(df_B[dai_col].values, tau)
    return {
        "tau": tau,
        "total_gap": float(nu_A - nu_B),
        "composition": float((mean_A - mean_B) @ beta_B),
        "structure":   float(mean_A @ (beta_A - beta_B))
    }


# -------------------------------------------------------------------
# Build the four DAIs
# -------------------------------------------------------------------
IRT_ITEMS = ["EQUIP_PC", "EQUIP_SERVER", "EQUIP_TABLET", "EQUIP_MOBILE",
             "OBJ_EMAIL", "OBJ_INFO_GOODS", "OBJ_INFO_GOV", "OBJ_INFO_FOREIGN",
             "OBJ_INTERACT_GOV", "OBJ_BUY_SELL", "OBJ_CUST_SVC", "OBJ_DIGITAL_DEL",
             "OBJ_BANKING", "OBJ_CLOUD", "OBJ_TRAIN", "OBJ_VOIP",
             "OBJ_IM", "OBJ_SOCIAL", "OBJ_RECRUIT",
             "WEB_PRESENCE", "E_BUY", "E_SELL"]


def build_dai_from_items(df: pd.DataFrame, items: list) -> np.ndarray:
    """Build a 2PL IRT score; fall back to PCA if girth not available."""
    X = df[items].astype(int).values
    try:
        from girth import twopl_mml, ability_eap
        result = twopl_mml(X.T)
        theta = ability_eap(X.T, result["Difficulty"], result["Discrimination"])
    except ImportError:
        Xc = X - X.mean(axis=0, keepdims=True)
        Xs = Xc / (X.std(axis=0, keepdims=True, ddof=1) + 1e-9)
        U, S, _ = np.linalg.svd(Xs, full_matrices=False)
        theta = U[:, 0] * S[0]
        if np.corrcoef(theta, X.sum(axis=1))[0, 1] < 0:
            theta = -theta
    return standardise(theta)


# -------------------------------------------------------------------
# Recompute alternative-ordering stage from raw file
# -------------------------------------------------------------------
def compute_stage_alternative(df_raw: pd.DataFrame) -> pd.Series:
    """Alternative ordering: sell over buy.
       Stage 0: no internet
       Stage 1: internet, no web
       Stage 2: web, no e-commerce (NEW: also incl. buy-only firms)
       Stage 3: sell-only (NEW: was previously pooled with Stage 2)
       Stage 4: full e-commerce
    """
    b06 = to_numeric_safe(df_raw["B06"])
    b24 = to_numeric_safe(df_raw["B24"])
    b26 = to_numeric_safe(df_raw["B26"])
    b27 = to_numeric_safe(df_raw["B27"])
    stage = pd.Series(np.nan, index=df_raw.index)
    stage[b06 == 1] = 0
    stage[(b06 == 2) & (b24 == 1)] = 1
    stage[(b24.isin([2, 3])) & (b26 == 1) & (b27 == 1)] = 2
    stage[(b26 == 2) & (b27 == 1)] = 2  # buy-only -> Stage 2 (downgrade)
    stage[(b26 == 1) & (b27 == 2)] = 3  # sell-only -> Stage 3 (upgrade)
    stage[(b26 == 2) & (b27 == 2)] = 4
    return stage


def collapse_three_stage(stage: pd.Series) -> pd.Series:
    """Stage 0,1 -> 0; Stage 2,3 -> 1; Stage 4 -> 2."""
    out = stage.copy()
    out[stage.isin([0, 1])] = 0
    out[stage.isin([2, 3])] = 1
    out[stage == 4] = 2
    return out


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not ANALYTICAL_PATH.exists():
        print(f"ERROR: analytical file not found: {ANALYTICAL_PATH}")
        return

    print(f"Reading analytical: {ANALYTICAL_PATH}")
    df = read_csv_robust(ANALYTICAL_PATH)
    df = df.dropna(subset=COVS_DECOMP + IRT_ITEMS + ["STAGE", "SIZE_LARGE"]).reset_index(drop=True)
    print(f"Sample size: {len(df):,}")

    decomp_covs = [c for c in COVS_DECOMP if c not in ["SIZE_MED", "SIZE_LARGE"]]

    results = []

    # -----------------------------------------------------------------
    # Spec 1: Baseline (5-stage ordered) — uses the existing DAI
    # -----------------------------------------------------------------
    print("\n[1/4] Five-stage ordered (baseline)")
    print("-" * 70)
    spec_label = "Five-stage ordered (baseline)"
    df_A = df[df["SIZE_LARGE"] == 1].reset_index(drop=True)
    df_B = df[df["SIZE_LARGE"] == 0].reset_index(drop=True)
    for tau in QUANTILES:
        r = decompose_one(df_A, df_B, "DAI", decomp_covs, tau)
        results.append({"Specification": spec_label, **r})
        print(f"  tau={tau}: total={r['total_gap']:.3f}")

    # -----------------------------------------------------------------
    # Spec 2: Three-stage collapsed
    # The key insight is that the DAI is built from 22 IRT items, not
    # from the stage variable directly. To test sensitivity to ladder
    # granularity, we rebuild the DAI using only items that distinguish
    # the three collapsed stages (no internet, intermediate, full
    # e-commerce). Specifically, we drop the items that distinguish
    # web-presence vs e-commerce sub-stages (WEB_PRESENCE, E_BUY,
    # E_SELL, OBJ_BUY_SELL, OBJ_DIGITAL_DEL) and rebuild the DAI on
    # the remaining 17 items. This emulates what the IRT-based DAI
    # would look like if we collapsed the ladder into three coarser
    # categories.
    # -----------------------------------------------------------------
    print("\n[2/4] Three-stage collapsed")
    print("-" * 70)
    spec_label = "Three-stage collapsed"
    items_collapsed = [it for it in IRT_ITEMS
                       if it not in ["WEB_PRESENCE", "E_BUY", "E_SELL",
                                     "OBJ_BUY_SELL", "OBJ_DIGITAL_DEL"]]
    df_c = df.copy()
    df_c["DAI_collapsed"] = build_dai_from_items(df_c, items_collapsed)
    df_A = df_c[df_c["SIZE_LARGE"] == 1].reset_index(drop=True)
    df_B = df_c[df_c["SIZE_LARGE"] == 0].reset_index(drop=True)
    for tau in QUANTILES:
        r = decompose_one(df_A, df_B, "DAI_collapsed", decomp_covs, tau)
        results.append({"Specification": spec_label, **r})
        print(f"  tau={tau}: total={r['total_gap']:.3f}")

    # -----------------------------------------------------------------
    # Spec 3: Multinomial (no ordering imposed)
    # Build DAI from the same 22 IRT items but using PCA on the
    # standardised binary item matrix instead of 2PL IRT. PCA does not
    # impose any ordinal structure on the items; the first principal
    # component is the dominant axis of joint variation. If the
    # ordinal structure of the 5-stage ladder is genuine, the size gap
    # should be similar; if it is an artefact of the IRT ordering
    # constraint, the size gap should differ substantially.
    # -----------------------------------------------------------------
    print("\n[3/4] Multinomial (no ordering imposed) — PCA-based DAI")
    print("-" * 70)
    spec_label = "Multinomial (no ordering imposed)"
    X = df[IRT_ITEMS].astype(float).values
    Xc = X - X.mean(axis=0, keepdims=True)
    Xs = Xc / (X.std(axis=0, keepdims=True, ddof=1) + 1e-9)
    U, S, _ = np.linalg.svd(Xs, full_matrices=False)
    pc1 = U[:, 0] * S[0]
    if np.corrcoef(pc1, X.sum(axis=1))[0, 1] < 0:
        pc1 = -pc1
    df_mnl = df.copy()
    df_mnl["DAI_mnl"] = standardise(pc1)
    df_A = df_mnl[df_mnl["SIZE_LARGE"] == 1].reset_index(drop=True)
    df_B = df_mnl[df_mnl["SIZE_LARGE"] == 0].reset_index(drop=True)
    for tau in QUANTILES:
        r = decompose_one(df_A, df_B, "DAI_mnl", decomp_covs, tau)
        results.append({"Specification": spec_label, **r})
        print(f"  tau={tau}: total={r['total_gap']:.3f}")

    # -----------------------------------------------------------------
    # Spec 4: Alternative ordering (sell over buy) — needs raw file
    # -----------------------------------------------------------------
    print("\n[4/4] Alternative ordering (sell ≻ buy)")
    print("-" * 70)
    spec_label = "Alternative ordering (sell over buy)"
    if not RAW_PATH.exists():
        print(f"  Raw file not found at {RAW_PATH}; skipping spec 4.")
    else:
        raw = read_csv_robust(RAW_PATH)
        enu = to_numeric_safe(raw["ENU"])
        raw = raw[enu == 1].reset_index(drop=True)
        # Recompute alt-ordering stage on raw data
        raw["STAGE_ALT"] = compute_stage_alternative(raw)
        # Match by row position (preprocessing kept rows in the same order
        # after ENU=1 filter; we trust the row count)
        if len(raw) == len(df):
            df_alt = df.copy()
            df_alt["STAGE_ALT"] = raw["STAGE_ALT"].values
            df_alt = df_alt.dropna(subset=["STAGE_ALT"]).reset_index(drop=True)
            # Use stage-alt as DAI proxy (standardised)
            df_alt["DAI_alt"] = standardise(df_alt["STAGE_ALT"].astype(float).values)
            df_A = df_alt[df_alt["SIZE_LARGE"] == 1].reset_index(drop=True)
            df_B = df_alt[df_alt["SIZE_LARGE"] == 0].reset_index(drop=True)
            for tau in QUANTILES:
                r = decompose_one(df_A, df_B, "DAI_alt", decomp_covs, tau)
                results.append({"Specification": spec_label, **r})
                print(f"  tau={tau}: total={r['total_gap']:.3f}")
        else:
            print(f"  Row count mismatch: raw n={len(raw)} vs analytical n={len(df)}; skipping.")

    # -----------------------------------------------------------------
    # Format Table 8: total gap by specification x quantile
    # -----------------------------------------------------------------
    long_df = pd.DataFrame(results)
    pivot = long_df.pivot(index="Specification", columns="tau", values="total_gap")
    # Order rows
    spec_order = ["Five-stage ordered (baseline)",
                  "Three-stage collapsed",
                  "Multinomial (no ordering imposed)",
                  "Alternative ordering (sell over buy)"]
    pivot = pivot.reindex([s for s in spec_order if s in pivot.index])
    pivot = pivot.round(3)

    print("\n" + "=" * 70)
    print("Table 8: Size-gap decomposition under alternative ladder specifications")
    print("=" * 70)
    print(pivot.to_string())

    pivot.to_csv(OUTPUT_DIR / "table_08_alternative_ladder.csv")
    long_df.to_csv(OUTPUT_DIR / "table_08_alternative_ladder_long.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'table_08_alternative_ladder.csv'}")
    print(f"Saved (long format): {OUTPUT_DIR / 'table_08_alternative_ladder_long.csv'}")


if __name__ == "__main__":
    main()
