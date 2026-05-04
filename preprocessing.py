"""
Preprocessing — build the analytical microdata file from raw NSO data
======================================================================

Reads:   data/ICTE2565_microdata.csv      (raw NSO Establishment Survey)
Writes:  data/microdata_analytical.csv    (clean, analysis-ready)

Derived variables created:

  STAGE          0..4 five-stage adoption ladder
  DAI            2PL IRT Digital Adoption Index, standardised
  LOG_EMP        log(persons engaged + 1)
  LOG_AGE        log(years in operation + 1)
  LOG_CAPITAL    log(registered capital + 1)
  HAS_CAPITAL    1 if registered capital > 0
  FOREIGN_LOW    1 if foreign ownership < 10%
  FOREIGN_HIGH   1 if foreign ownership >= 10%
  REG_BKKV       1 if Bangkok or vicinity
  SECTOR_2       1 if manufacturing/construction
  SECTOR_3D      1 if other services (transport, hospitals)
  SIZE_LARGE     1 if > 100 persons engaged
  SIZE_MED       1 if 26-100 persons engaged

Plus 22 binary IRT items used in the DAI:
  EQUIP_PC, EQUIP_SERVER, EQUIP_TABLET, EQUIP_MOBILE,
  OBJ_EMAIL, OBJ_INFO_GOODS, OBJ_INFO_GOV, OBJ_INFO_FOREIGN,
  OBJ_INTERACT_GOV, OBJ_BUY_SELL, OBJ_CUST_SVC, OBJ_DIGITAL_DEL,
  OBJ_BANKING, OBJ_CLOUD, OBJ_TRAIN, OBJ_VOIP, OBJ_IM,
  OBJ_SOCIAL, OBJ_RECRUIT, WEB_PRESENCE, E_BUY, E_SELL

NSO codebook used (verified by user):
  A04          period of operation, in years (numeric)
  A05          has registered capital (1=no, 2=yes)
  A06          registered capital amount (THB)
  A07          foreign ownership (1=none, 2=<=10%, 3=>10%)
  A08          number of unpaid workers (not used)
  A09          number of paid workers (numeric)
  A10          total persons engaged = A08 + A09 (numeric)
  B01..B04     equipment use (1=not use, 2=use at office, 3=use at others;
               we recode 2|3 -> 1, 1 -> 0 so all become binary "uses item")
  B06          internet access (1=no, 2=yes)
  B08..B22     internet objectives (binary: 0/1 in raw data)
  B24          web presence (1=no, 2=own website, 3=on portal)
  B26          online buying (1=no, 2=yes)
  B27          online selling (1=no, 2=yes)

If your codebook differs, edit the relevant block below.

Run
---
  python preprocessing.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
INPUT_PATH  = PROJECT_ROOT / "data" / "ICTE2565_microdata.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "microdata_analytical.csv"


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read CSV trying multiple Thai-friendly encodings in turn."""
    encodings = ["utf-8", "utf-8-sig", "cp874", "tis-620", "windows-1252", "latin-1"]
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            print(f"  encoding: {enc}")
            return df
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1,
        f"Could not decode {path} with any of {encodings}.")


def to_numeric_safe(s: pd.Series) -> pd.Series:
    """Coerce to numeric, treating blanks/spaces as NaN."""
    return pd.to_numeric(s.astype(str).str.strip().replace("", np.nan),
                         errors="coerce")


# -------------------------------------------------------------------
# Build derived variables
# -------------------------------------------------------------------
def build_variables(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # ------ Filter to ENU == 1 (successfully enumerated firms only) -----
    enu = to_numeric_safe(df["ENU"])
    df = df[enu == 1].reset_index(drop=True)
    print(f"  After ENU = 1 filter: {len(df):,} firms")

    out = pd.DataFrame(index=df.index)
    out["WEIGHT"] = to_numeric_safe(df["WEIGHT"]) if "WEIGHT" in df.columns else 1.0

    # ------ Keep raw cell variables for IV / heterogeneity analysis ------
    # We retain the raw REG (1..6) and TSIC_2DG (10..99) for downstream
    # use as cell identifiers in IV estimation.
    out["REG_RAW"] = to_numeric_safe(df["REG"])
    if "TSIC_2DG" in df.columns:
        out["TSIC_2DG"] = to_numeric_safe(df["TSIC_2DG"])
    if "SIZE_G" in df.columns:
        out["SIZE_G"] = to_numeric_safe(df["SIZE_G"])

    # ------ Region: 1 (Bangkok) or vicinity → REG_BKKV = 1 -----
    # NSO REG codes: 1=Bangkok, 2=Vicinity, 3=Central, 4=Northern, 5=Northeastern, 6=Southern
    reg = to_numeric_safe(df["REG"])
    out["REG_BKKV"] = ((reg == 1) | (reg == 2)).astype(int)

    # ------ Sector from TSIC 2-digit -----
    tsic = to_numeric_safe(df["TSIC_2DG"])
    # Manufacturing / construction (ISIC 10–43)
    out["SECTOR_2"] = ((tsic >= 10) & (tsic <= 43)).astype(int)
    # Other services: transport (49–53), private hospitals (86)
    out["SECTOR_3D"] = (((tsic >= 49) & (tsic <= 53)) | (tsic == 86)).astype(int)
    # Service-led is the implicit reference (TSIC 45–47 retail/wholesale,
    # 55–82 services, etc.) — no dummy needed

    # ------ Firm size from A10 (total persons engaged = paid + unpaid) -----
    persons = to_numeric_safe(df["A10"])
    # Fallback: if A10 missing, try A09 + A08 (paid + unpaid)
    if persons.isna().mean() > 0.5 and "A09" in df.columns:
        a09 = to_numeric_safe(df["A09"]).fillna(0)
        a08 = to_numeric_safe(df["A08"]).fillna(0) if "A08" in df.columns else 0
        persons = a09 + a08
    # Final fallback: SIZE_G (NSO's pre-coded size group)
    if persons.isna().mean() > 0.5 and "SIZE_G" in df.columns:
        size_g = to_numeric_safe(df["SIZE_G"])
        size_to_persons = {1: 5, 2: 18, 3: 38, 4: 75, 5: 150, 6: 350, 7: 750, 8: 1500}
        persons = size_g.map(size_to_persons)
    out["LOG_EMP"]  = np.log(persons.fillna(0) + 1)
    out["SIZE_MED"]   = ((persons >= 26) & (persons <= 100)).astype(int)
    out["SIZE_LARGE"] = (persons > 100).astype(int)

    # ------ Age from A04 (period of operation in years) -----
    age = to_numeric_safe(df["A04"]) if "A04" in df.columns else pd.Series(np.nan, index=df.index)
    out["LOG_AGE"] = np.log(age.fillna(0) + 1)

    # ------ Capital from A06 (THB) -----
    capital = to_numeric_safe(df["A06"]) if "A06" in df.columns else pd.Series(0, index=df.index)
    out["LOG_CAPITAL"] = np.log(capital.fillna(0) + 1)
    # HAS_CAPITAL: A05 (1=no, 2=yes) — direct from codebook
    if "A05" in df.columns:
        a05 = to_numeric_safe(df["A05"])
        out["HAS_CAPITAL"] = (a05 == 2).astype(int)
    else:
        out["HAS_CAPITAL"] = (capital.fillna(0) > 0).astype(int)

    # ------ Foreign ownership from A07 (1=none, 2=<=10%, 3=>10%) -----
    if "A07" in df.columns:
        a07 = to_numeric_safe(df["A07"])
        out["FOREIGN_LOW"]  = (a07 == 2).astype(int)
        out["FOREIGN_HIGH"] = (a07 == 3).astype(int)
    else:
        out["FOREIGN_LOW"]  = 0
        out["FOREIGN_HIGH"] = 0

    # ------ 22 IRT items -----
    # Equipment items (B01-B04): NSO codes 1=not use, 2=use at office, 3=use at others.
    # We recode any positive use (2 or 3) as 1.
    for code, name in [("B01", "EQUIP_PC"), ("B02", "EQUIP_SERVER"),
                       ("B03", "EQUIP_TABLET"), ("B04", "EQUIP_MOBILE")]:
        v = to_numeric_safe(df[code])
        out[name] = (v.isin([2, 3])).astype(int)

    # Internet objectives (B08-B22) — binary 0/1 in raw NSO; coerce
    obj_map = {
        "B08": "OBJ_EMAIL",       "B09": "OBJ_INFO_GOODS",
        "B10": "OBJ_INFO_GOV",    "B11": "OBJ_INFO_FOREIGN",
        "B12": "OBJ_INTERACT_GOV","B13": "OBJ_BUY_SELL",
        "B14": "OBJ_CUST_SVC",    "B15": "OBJ_DIGITAL_DEL",
        "B16": "OBJ_BANKING",     "B17": "OBJ_CLOUD",
        "B18": "OBJ_TRAIN",       "B19": "OBJ_VOIP",
        "B20": "OBJ_IM",          "B21": "OBJ_SOCIAL",
        "B22": "OBJ_RECRUIT"
    }
    for code, name in obj_map.items():
        v = to_numeric_safe(df[code]).fillna(0)
        out[name] = (v > 0).astype(int)

    # Web presence (B24): 1=no → 0; 2=own → 1; 3=portal → 1
    b24 = to_numeric_safe(df["B24"])
    out["WEB_PRESENCE"] = b24.isin([2, 3]).astype(int)

    # E-commerce participation (B26 buying, B27 selling): 2=yes
    out["E_BUY"]  = (to_numeric_safe(df["B26"]) == 2).astype(int)
    out["E_SELL"] = (to_numeric_safe(df["B27"]) == 2).astype(int)

    # ------ Five-stage ladder -----
    # Stage 0: no internet (B06=1)
    # Stage 1: internet, no web presence (B06=2 ∧ B24=1)
    # Stage 2: web, no e-commerce (B24∈{2,3} ∧ B26=1 ∧ B27=1)
    # Stage 3: buying only (B26=2 ∧ B27=1)
    # Stage 4: full e-commerce (B26=2 ∧ B27=2)
    # Sell-only (B26=1 ∧ B27=2): pooled with Stage 2 in baseline
    b06 = to_numeric_safe(df["B06"])
    b24 = to_numeric_safe(df["B24"])
    b26 = to_numeric_safe(df["B26"])
    b27 = to_numeric_safe(df["B27"])

    stage = pd.Series(np.nan, index=df.index)
    stage[b06 == 1] = 0                                                  # no internet
    stage[(b06 == 2) & (b24 == 1)] = 1                                   # internet, no web
    stage[(b24.isin([2, 3])) & (b26 == 1) & (b27 == 1)] = 2              # web, no e-com
    stage[(b26 == 1) & (b27 == 2)] = 2                                   # sell-only → pooled
    stage[(b26 == 2) & (b27 == 1)] = 3                                   # buy only
    stage[(b26 == 2) & (b27 == 2)] = 4                                   # full e-com
    out["STAGE"] = stage

    return out, df


# -------------------------------------------------------------------
# Build the IRT-based DAI
# -------------------------------------------------------------------
def build_dai(out: pd.DataFrame) -> pd.Series:
    """
    Construct the 2PL IRT Digital Adoption Index.

    Tries girth (proper 2PL MML estimation); falls back to a polychoric-
    PCA-based proxy if girth is not installed. Both produce a continuous
    score that respects the ordinal structure of the staged ladder.
    """
    items = ["EQUIP_PC", "EQUIP_SERVER", "EQUIP_TABLET", "EQUIP_MOBILE",
             "OBJ_EMAIL", "OBJ_INFO_GOODS", "OBJ_INFO_GOV", "OBJ_INFO_FOREIGN",
             "OBJ_INTERACT_GOV", "OBJ_BUY_SELL", "OBJ_CUST_SVC", "OBJ_DIGITAL_DEL",
             "OBJ_BANKING", "OBJ_CLOUD", "OBJ_TRAIN", "OBJ_VOIP",
             "OBJ_IM", "OBJ_SOCIAL", "OBJ_RECRUIT",
             "WEB_PRESENCE", "E_BUY", "E_SELL"]

    X = out[items].astype(int).values

    try:
        from girth import twopl_mml, ability_eap
        print("  Estimating 2PL IRT (girth)...")
        result = twopl_mml(X.T)
        difficulties = result["Difficulty"]
        discriminations = result["Discrimination"]
        theta = ability_eap(X.T, difficulties, discriminations)
    except ImportError:
        print("  girth not installed — falling back to PCA-based DAI.")
        print("  (For the proper 2PL DAI, run: pip install girth)")
        Xc = X - X.mean(axis=0, keepdims=True)
        Xs = Xc / X.std(axis=0, keepdims=True, ddof=1)
        U, S, _ = np.linalg.svd(Xs, full_matrices=False)
        theta = U[:, 0] * S[0]
        # Sign-align with the simple sum of items
        if np.corrcoef(theta, X.sum(axis=1))[0, 1] < 0:
            theta = -theta

    # Standardise
    theta = (theta - theta.mean()) / theta.std(ddof=1)
    return pd.Series(theta, index=out.index, name="DAI")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not INPUT_PATH.exists():
        print(f"ERROR: input file not found: {INPUT_PATH}")
        return

    print(f"Reading: {INPUT_PATH}")
    raw = read_csv_robust(INPUT_PATH)
    print(f"Raw shape: {raw.shape}")

    print("\nBuilding derived variables...")
    out, raw_filtered = build_variables(raw)

    print("\nBuilding Digital Adoption Index...")
    out["DAI"] = build_dai(out)

    # Quick sanity checks
    print("\nSanity checks:")
    print(f"  Stage distribution (unweighted):")
    print(out["STAGE"].value_counts().sort_index().to_string())
    print(f"\n  DAI by stage (mean):")
    print(out.groupby("STAGE")["DAI"].mean().round(3).to_string())

    n_before = len(out)
    out = out.dropna(subset=["STAGE", "DAI"])
    print(f"\n  Dropped {n_before - len(out):,} rows with missing STAGE or DAI")
    print(f"  Final analytical sample: {len(out):,}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"\nSaved analytical file to: {OUTPUT_PATH}")
    print(f"  Columns: {list(out.columns)}")


if __name__ == "__main__":
    main()
