#!/usr/bin/env python3
"""
Step 4 - Baseline food environment from Overture Maps Places.

1. Dissolve the kelurahan boundaries and take the exact bounding box.
2. Stream the Overture `place` type for that bbox with the official
   `overturemaps` library (GeoParquet on cloud storage, filtered server-side
   by bbox, read in Arrow batches - nothing outside the bbox is downloaded).
3. Keep places whose primary OR alternate categories (and, on newer releases,
   taxonomy hierarchy / basic_category) relate to food: restaurants, cafes,
   street food, bakeries/snacks, convenience stores, groceries/markets.
   Rows are filtered batch by batch so non-food places never accumulate in memory.
4. Flatten every nested column (structs -> prefixed columns, lists -> " | "
   joined strings, maps -> JSON), so all metadata (names, categories, brand,
   addresses, sources, confidence, contacts, ...) survives as readable columns.
   A derived `food_group` column summarises the vendor type, and each POI is
   tagged with the kelurahan it falls in (POIs in the bbox but outside Jakarta
   are kept and flagged `in_jakarta = False`, not dropped).
5. Save data/raw/overture/jakarta_food_pois.parquet (GeoParquet).

With --buildings, instead extracts Overture building footprints for mainland
Jakarta as compact points (UTM centroid, footprint area, height, floors,
subtype/class, source) for building-based population allocation in step 6:
  data/raw/overture/jakarta_buildings_points.parquet

Usage
  python scripts/04_overture_food_extraction.py                 # latest release
  python scripts/04_overture_food_extraction.py --buildings     # building footprints
  python scripts/04_overture_food_extraction.py --release 2025-10-22.0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from shapely import wkb

ROOT = Path(__file__).resolve().parents[1]
VILLAGES_SHP = ROOT / "data/raw/Jakarta_VIllages/Village_boundary.shp"
OUT = ROOT / "data/raw/overture/jakarta_food_pois.parquet"
BUILDINGS_OUT = ROOT / "data/raw/overture/jakarta_buildings_points.parquet"
CRS_UTM = "EPSG:32748"
CRS_WGS84 = "EPSG:4326"
LIST_SEP = " | "

# --------------------------------------------------------------------------- #
# Food category rules (Overture category ids are snake_case, e.g.
# "indonesian_restaurant", "coffee_shop", "convenience_store").
# Order matters: first matching group wins for `food_group`.
# --------------------------------------------------------------------------- #
FOOD_GROUPS = [
    ("street_food",       r"street_vendor|food_stand|food_truck|hawker|kiosk|warung|food_court"),
    ("convenience_store", r"convenience_store|minimarket|mini_market"),
    ("grocery_market",    r"grocery|supermarket|hypermarket|farmers_market|wet_market|"
                          r"public_market|fruit|vegetable|butcher|meat_shop|seafood_market|"
                          r"fish_market|health_food_store|organic|deli\b|delicatessen|food_store"),
    ("cafe_beverage",     r"cafe|coffee|tea_room|teahouse|tea_house|bubble_tea|juice|smoothie|"
                          r"beverage|kopitiam"),
    ("bakery_snack",      r"bakery|bakeries|pastry|cake|donut|doughnut|dessert|ice_cream|gelato|"
                          r"frozen_yogurt|snack|candy|chocolate|confectioner|patisserie"),
    ("bar_alcohol",       r"^(?:bar|pub|.*_bar|.*_pub)$|brewery|winery|liquor|beer|wine|spirits|"
                          r"alcoholic|nightclub|lounge"),
    ("restaurant",        r"restaurant|diner|bistro|eatery|buffet|canteen|noodle|bar_and_grill|"
                          r"steakhouse|pizza|burger|sushi|ramen|barbecue|bbq|chicken|seafood|"
                          r"fast_food|food\b|^food|_food"),
]
FOOD_RX = re.compile("|".join(f"(?:{rx})" for _, rx in FOOD_GROUPS))
GROUP_RX = [(g, re.compile(rx)) for g, rx in FOOD_GROUPS]
# Category ids that match a food word but are not food vendors.
NOT_FOOD_RX = re.compile(
    r"pet_food|pet_store|food_bank|food_safety|food_consultant|equipment|machinery|"
    r"packaging|cosmetic|tobacco|cannabis|vape|kitchen_supply|restaurant_supply|"
    r"food_delivery_service|catering_equipment|school|university|college|distributor|"
    r"supplier|wholesale|exporter|b2b|vitamin|supplement")


# --------------------------------------------------------------------------- #
# 1. Bounding box
# --------------------------------------------------------------------------- #
def jakarta_bbox() -> tuple[gpd.GeoDataFrame, tuple[float, float, float, float]]:
    v = gpd.read_file(VILLAGES_SHP).to_crs(CRS_WGS84)
    dissolved = v.dissolve()
    xmin, ymin, xmax, ymax = (float(c) for c in dissolved.total_bounds)
    return v, (xmin, ymin, xmax, ymax)


# --------------------------------------------------------------------------- #
# 3. Category filter (vectorised on Arrow batches)
# --------------------------------------------------------------------------- #
def _str_field(batch: pa.RecordBatch, *path: str) -> pa.Array | None:
    """Fetch a (possibly nested) column; None if it does not exist in this release."""
    names = batch.schema.names
    if path[0] not in names:
        return None
    arr = batch.column(names.index(path[0]))
    for p in path[1:]:
        if not pa.types.is_struct(arr.type) or arr.type.get_field_index(p) < 0:
            return None
        arr = pc.struct_field(arr, p)
    return arr


def _categories_text(batch: pa.RecordBatch) -> pd.Series:
    """All category-like strings of each row, lower-cased and space-joined."""
    parts = []
    for path in [("categories", "primary"), ("categories", "alternate"),
                 ("basic_category",), ("taxonomy", "primary"),
                 ("taxonomy", "hierarchy"), ("taxonomy", "alternates")]:
        arr = _str_field(batch, *path)
        if arr is None:
            continue
        if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
            s = pd.Series(arr.to_pylist()).map(lambda x: " ".join(x) if x else "")
        else:
            s = pd.Series(arr.to_pylist()).fillna("")
        parts.append(s.astype(str))
    if not parts:
        return pd.Series([""] * batch.num_rows)
    return pd.concat(parts, axis=1).agg(" ".join, axis=1).str.lower()


def food_mask(batch: pa.RecordBatch) -> pa.Array:
    text = _categories_text(batch)
    keep = text.str.contains(FOOD_RX) & ~_only_not_food(text)
    return pa.array(keep.to_numpy())


def _only_not_food(text: pd.Series) -> pd.Series:
    """True when every food-matching token is an excluded (non-vendor) category."""
    def check(t: str) -> bool:
        toks = [x for x in t.split() if FOOD_RX.search(x)]
        return bool(toks) and all(NOT_FOOD_RX.search(x) for x in toks)
    return text.map(check)


def food_group(primary, alternate, hierarchy=None) -> str:
    """Vendor type from the most specific category available.

    Tries the primary category, then alternates, then the taxonomy hierarchy
    from most to least specific (newer releases: "food_and_drink | restaurant | ...").
    """
    as_list = lambda x: [t.strip() for t in x.split(LIST_SEP)] if isinstance(x, str) else []
    cands = as_list(primary) + as_list(alternate) + as_list(hierarchy)[::-1]
    for cat in cands:
        cat = cat.lower()
        if not cat or NOT_FOOD_RX.search(cat):
            continue
        for g, rx in GROUP_RX:
            if rx.search(cat):
                return g
    return "other_food"


# --------------------------------------------------------------------------- #
# 4. Flattening
# --------------------------------------------------------------------------- #
def _scalar(x):
    if isinstance(x, (dict, list, tuple)):
        return json.dumps(x, ensure_ascii=False, default=str)
    return x


def flatten_value(prefix: str, value, out: dict) -> None:
    """Recursively flatten one cell into `out` (column -> value)."""
    if isinstance(value, list) and value and all(isinstance(v, tuple) and len(v) == 2 for v in value):
        out[prefix] = json.dumps(dict(value), ensure_ascii=False, default=str)  # Arrow map
    elif isinstance(value, dict):
        for k, v in value.items():
            flatten_value(f"{prefix}_{k}", v, out)
    elif isinstance(value, list):
        if value and all(isinstance(v, dict) for v in value if v is not None):
            # list of structs -> one column per field, values joined in order
            keys = list(dict.fromkeys(k for v in value if v for k in v))
            for k in keys:
                vals = [v.get(k) if v else None for v in value]
                flat = ["" if x is None else str(_scalar(x)) for x in vals]
                out[f"{prefix}_{k}"] = LIST_SEP.join(flat)
            out[f"{prefix}_count"] = len(value)
        else:
            out[prefix] = LIST_SEP.join("" if v is None else str(_scalar(v)) for v in value)
    else:
        out[prefix] = value


def flatten_table(tbl: pa.Table) -> pd.DataFrame:
    rows = []
    cols = [c for c in tbl.column_names if c != "geometry"]
    data = {c: tbl.column(c).to_pylist() for c in cols}
    for i in range(tbl.num_rows):
        out: dict = {}
        for c in cols:
            v = data[c][i]
            # Arrow maps arrive as lists of (key, value) tuples -> JSON object
            if isinstance(v, list) and v and isinstance(v[0], tuple):
                v = json.dumps(dict(v), ensure_ascii=False)
            flatten_value(c, v, out)
        rows.append(out)
    df = pd.DataFrame(rows)
    # A null struct leaves an empty placeholder column next to its flattened
    # children (e.g. `brand` beside `brand_names_primary`): drop only those.
    empty_parents = [c for c in df if df[c].isna().all()
                     and any(o.startswith(c + "_") for o in df.columns)]
    return df.drop(columns=empty_parents)


# --------------------------------------------------------------------------- #
def extract(bbox, release: str | None) -> pa.Table:
    import overturemaps.core as om
    rel = release or om.get_latest_release()
    print(f"Overture release {rel} | bbox {tuple(round(c, 5) for c in bbox)}")
    reader = om.record_batch_reader("place", bbox=bbox, release=rel)
    if reader is None:
        raise RuntimeError("overturemaps returned no reader (network or release error)")
    kept, n_seen, t0 = [], 0, time.time()
    for batch in reader:
        n_seen += batch.num_rows
        if batch.num_rows:
            kept.append(batch.filter(food_mask(batch)))
    print(f"Scanned {n_seen} places in bbox, kept {sum(b.num_rows for b in kept)} "
          f"food places ({time.time() - t0:.0f}s)")
    if not kept:
        raise RuntimeError("no food places found")
    return pa.Table.from_batches(kept)


def build_gdf(tbl: pa.Table, villages: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    df = flatten_table(tbl)
    geom = [wkb.loads(g) if g is not None else None for g in tbl.column("geometry").to_pylist()]
    gdf = gpd.GeoDataFrame(df, geometry=geom, crs=CRS_WGS84)
    # Overture renamed `categories` -> `taxonomy` (2025/26 releases); support both.
    col = lambda *names: next((gdf[n] for n in names if n in gdf),
                              pd.Series([None] * len(gdf), index=gdf.index))
    primary = col("categories_primary", "taxonomy_primary")
    alternate = col("categories_alternate", "taxonomy_alternates")
    hierarchy = col("taxonomy_hierarchy")
    gdf["food_category"] = primary
    # Drop non-vendors whose primary category only looked food-related
    # (distributors, consultants, tobacco, supplements, ...).
    bad = primary.fillna("").str.lower().str.contains(NOT_FOOD_RX)
    if bad.any():
        print(f"Dropped {int(bad.sum())} non-vendor places "
              f"({primary[bad].value_counts().head(5).to_dict()})")
    gdf, alternate, hierarchy = gdf[~bad], alternate[~bad], hierarchy[~bad]
    gdf["food_group"] = [food_group(p, a, h) for p, a, h in
                         zip(gdf["food_category"], alternate, hierarchy)]
    kel = villages[["ID", "NAME", "geometry"]].rename(columns={"ID": "kel_id", "NAME": "kelurahan"})
    j = gpd.sjoin(gdf, kel, how="left", predicate="within").drop(columns="index_right")
    j = j[~j.index.duplicated()]
    j["in_jakarta"] = j["kel_id"].notna()
    return j


def extract_buildings(villages: gpd.GeoDataFrame, release: str | None) -> None:
    """Mainland-Jakarta buildings -> one UTM point per building with size attributes.

    Streams only the needed columns, batch by batch, so the ~2.7 M footprints
    never sit in memory as polygons.
    """
    import numpy as np
    import overturemaps.core as om
    import shapely

    mainland = villages[villages["IS_IN_TOWN"] != "Kepulauan Seribu"]
    area = mainland.to_crs(CRS_UTM).geometry.union_all()
    shapely.prepare(area)
    bbox = tuple(float(c) for c in mainland.total_bounds)
    rel = release or om.get_latest_release()
    dset, flt = om._prepare_query("building", bbox, release=rel, stac=True)
    cols = ["geometry", "height", "num_floors", "subtype", "class", "is_underground", "sources"]
    print(f"Overture release {rel} | buildings in mainland bbox: {dset.count_rows(filter=flt):,}")
    parts, t0 = [], time.time()
    for batch in dset.to_batches(columns=cols, filter=flt, batch_size=250_000):
        if batch.num_rows == 0:
            continue
        geom = gpd.GeoSeries(shapely.from_wkb(batch.column("geometry").to_numpy(zero_copy_only=False)),
                             crs=CRS_WGS84).to_crs(CRS_UTM)
        cen = geom.centroid
        x, y = cen.x.to_numpy(), cen.y.to_numpy()
        inside = shapely.contains_xy(area, x, y)
        src = pc.struct_field(pc.list_element(batch.column("sources"), 0), "dataset")
        df = pd.DataFrame({
            "x": x.astype("float32"), "y": y.astype("float32"),
            "footprint_m2": geom.area.to_numpy().astype("float32"),
            "height": batch.column("height").to_numpy(zero_copy_only=False),
            "num_floors": batch.column("num_floors").to_pandas(),
            "subtype": batch.column("subtype").to_pandas(),
            "class": batch.column("class").to_pandas(),
            "is_underground": batch.column("is_underground").to_pandas(),
            "source": src.to_pandas(),
        })[inside]
        parts.append(df)
        print(f"  {sum(len(p) for p in parts):,} buildings kept | {time.time() - t0:.0f}s", flush=True)
    b = pd.concat(parts, ignore_index=True)
    for c in ["subtype", "class", "source"]:
        b[c] = b[c].astype("category")
    b["num_floors"] = b["num_floors"].astype("Int16")
    BUILDINGS_OUT.parent.mkdir(parents=True, exist_ok=True)
    b.to_parquet(BUILDINGS_OUT, index=False, compression="zstd")
    print(f"\nBuildings inside mainland Jakarta: {len(b):,} | footprint {b.footprint_m2.sum() / 1e6:,.1f} km2")
    print(f"  with height: {b.height.notna().mean():.1%} | with num_floors: {b.num_floors.notna().mean():.1%} "
          f"| with subtype: {b.subtype.notna().mean():.1%}")
    print("  sources:", b.source.value_counts(normalize=True).round(3).head(5).to_dict())
    print("  subtypes:", b.subtype.value_counts().head(8).to_dict())
    print(f"Wrote {BUILDINGS_OUT.relative_to(ROOT)} ({BUILDINGS_OUT.stat().st_size / 1e6:.0f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=None, help="Overture release (default: latest)")
    ap.add_argument("--buildings", action="store_true",
                    help="extract building footprints (as points) instead of food places")
    args = ap.parse_args()
    if args.buildings:
        extract_buildings(gpd.read_file(VILLAGES_SHP).to_crs(CRS_WGS84), args.release)
        return 0

    villages, bbox = jakarta_bbox()
    tbl = extract(bbox, args.release)
    gdf = build_gdf(tbl, villages)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(OUT, index=False)

    print(f"\nTotal food POIs in bbox: {len(gdf)} | inside Jakarta kelurahan: "
          f"{int(gdf.in_jakarta.sum())} | columns: {gdf.shape[1]}")
    print("\nTop 10 food sub-categories (primary):")
    print(gdf["food_category"].value_counts().head(10).to_string())
    print("\nFood groups:", gdf["food_group"].value_counts().to_dict())
    print(f"Wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
