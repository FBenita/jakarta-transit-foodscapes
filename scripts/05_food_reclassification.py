#!/usr/bin/env python3
"""
Step 5 - Classify informal and obesogenic food outlets (all Overture food POIs).

Input   data/raw/overture/jakarta_food_pois.parquet           (step 4, not modified)
Output  data/processed/jakarta_food_pois_classified.parquet

Flags (kept separate so each can be tested on its own in the spatial audit)
  is_convenience       food_group == convenience_store OR minimarket chain name
  is_informal_vendor   food_group == street_food OR informal-vendor keyword in
                       the name (warung, warteg, bakso, ...), minus formal chains
  is_formal_fast_food  formal fast-food / chain cafe brands (KFC, McDonald's, ...)
  is_obesogenic_swamp  any of the three above
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/overture/jakarta_food_pois.parquet"
OUT = ROOT / "data/processed/jakarta_food_pois_classified.parquet"

# Candidate name columns, most specific first (step 4 flattens names.primary -> names_primary).
NAME_COLS = ["names_primary", "name", "primary_name", "names"]

CONVENIENCE_RX = re.compile(r"\b(?:indomaret|alfamart|alfamidi|circle k|familymart|lawson)\b")
INFORMAL_RX = re.compile(
    r"\b(?:warung|warteg|wrg|wr|warkop|warmindo|kaki lima|pkl|gerobak|gorengan|pecel lele|"
    r"pecel ayam|nasgor|nasi goreng|martabak|bakso|baso|mie ayam|mi ayam|soto|seblak|cilok|"
    r"cimol|siomay|batagor|ketoprak|bubur ayam|ayam geprek|es teh)\b")
# Formal businesses whose names contain informal keywords: never informal vendors.
FORMAL_NOT_INFORMAL_RX = re.compile(
    r"\b(?:warung pasta|warung tekko|warung leko|bakso boedjangan|lapangan tembak)\b")
# Formal fast-food / chain cafe brands: excluded from informal AND flagged separately.
# (McDonald's also matched as "mcdonalds" / "mcdonald's".)
FAST_FOOD_RX = re.compile(
    r"\b(?:starbucks|mcdonald(?:'?s)?|kfc|burger king|pizza hut|hokben|solaria|chatime|"
    r"j\.co|breadtalk)\b")


def find_name_column(df: pd.DataFrame) -> str:
    for c in NAME_COLS:
        if c in df.columns:
            return c
    raise KeyError(f"No name column found; looked for {NAME_COLS}")


def clean(s: pd.Series) -> pd.Series:
    return (s.fillna("").astype(str).str.lower()
            .str.replace(r"\s+", " ", regex=True).str.strip())


def main() -> int:
    gdf = gpd.read_parquet(SRC)
    name_col = find_name_column(gdf)
    gdf["clean_name"] = clean(gdf[name_col])
    print(f"Loaded {len(gdf)} POIs | name column: '{name_col}' | "
          f"empty names: {(gdf.clean_name == '').sum()}")

    n = gdf["clean_name"]
    is_street = gdf["food_group"].eq("street_food")
    kw = n.str.contains(INFORMAL_RX)
    formal_named = n.str.contains(FORMAL_NOT_INFORMAL_RX)
    fast_food = n.str.contains(FAST_FOOD_RX)

    # 2. baseline flags
    gdf["is_convenience"] = gdf["food_group"].eq("convenience_store") | n.str.contains(CONVENIENCE_RX)
    gdf["is_informal_vendor"] = is_street
    # 3. keyword sweep over the entire dataset
    gdf["is_informal_vendor"] |= kw
    # 4. formal chains are never informal; fast-food chains get their own flag
    gdf["is_formal_fast_food"] = fast_food
    gdf.loc[formal_named | fast_food, "is_informal_vendor"] = False
    # A chain minimarket is not an informal vendor either (e.g. "Indomaret ... warung" names).
    gdf.loc[n.str.contains(CONVENIENCE_RX), "is_informal_vendor"] = False
    # 5. combined metric
    gdf["is_obesogenic_swamp"] = (gdf["is_convenience"] | gdf["is_informal_vendor"]
                                  | gdf["is_formal_fast_food"])

    # 6. audit
    rescued = gdf["is_informal_vendor"] & ~is_street
    print("\n=== Flag totals (all rows) ===")
    for c in ["is_informal_vendor", "is_convenience", "is_formal_fast_food", "is_obesogenic_swamp"]:
        print(f"  {c:22s} {int(gdf[c].sum()):6d}  "
              f"(inside Jakarta: {int((gdf[c] & gdf['in_jakarta']).sum())})")
    print("\n=== Informal vendors ===")
    print(f"  from food_group == street_food:            {int((gdf.is_informal_vendor & is_street).sum())}")
    print(f"  rescued by name keywords (total):          {int(rescued.sum())}")
    print(f"    of which food_group == 'restaurant':     "
          f"{int((rescued & gdf.food_group.eq('restaurant')).sum())}")
    print(f"    of which food_category == 'indonesian_restaurant': "
          f"{int((rescued & gdf.food_category.eq('indonesian_restaurant')).sum())}")
    print(f"  street_food rows overridden as formal:      {int((is_street & ~gdf.is_informal_vendor).sum())}")
    print(f"  keyword hits removed as formal chains:      {int((kw & (formal_named | fast_food)).sum())}")
    print("  rescued by food_group:", gdf.loc[rescued, "food_group"].value_counts().to_dict())
    kw_hit = n[rescued].str.extract(f"({INFORMAL_RX.pattern})", expand=False)
    print("  top matched keywords:", kw_hit.value_counts().head(12).to_dict())

    print("\n=== Random sample of 20 rescued vendor names (seed 42) ===")
    sample = gdf.loc[rescued, [name_col, "food_category"]].sample(
        n=min(20, int(rescued.sum())), random_state=42)
    for name, cat in sample.itertuples(index=False):
        print(f"  - {name}  [{cat}]")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(OUT, index=False)
    print(f"\nWrote {OUT.relative_to(ROOT)} ({len(gdf)} rows, {gdf.shape[1]} cols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
