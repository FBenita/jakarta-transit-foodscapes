#!/usr/bin/env python3
"""
Step 6 - Multi-scale feature grid (100 m / 250 m / 500 m) for Jakarta, with an
explicit analysis frame, kelurahan population-weighted rollups and MAUP
sensitivity diagnostics.

All work is in EPSG:32748 (UTM 48S). The 250 m grid is the primary unit of
analysis; 100 m and 500 m support MAUP sensitivity checks. All grids share an
origin on a 500 m lattice, so 100 m and 250 m cells nest inside 500 m cells.

Inputs (loaded once)
  data/raw/Jakarta_VIllages/Village_boundary.shp             kelurahan (+ kota)
  data/raw/osm/jakarta_walk_network.gpkg (edges, nodes)       walk network (local, not in git)
  data/raw/transit/jakarta_transit.geojson                    raw OSM transit points
  data/processed/transit_hubs.parquet                         KRL / MRT-LRT / BRT hubs (step 3)
  data/processed/mapillary_features.parquet                   Mapillary detections (last seen 2018+)
  data/processed/jakarta_food_pois_classified.parquet         food POIs (in_jakarta == True)
  data/raw/worldpop/Jakarta_worldpop_100m.tif                 WorldPop 2020 100 m raster (pixels)
  data/raw/population/jakarta_pop_count.csv                   official (BPS) kelurahan population
  data/raw/overture/jakarta_buildings_points.parquet          building footprints (step 4 --buildings)
  data/raw/mapillary/coverage_sequences.parquet               imagery capture tracks (step 1 --coverage;
                                                              optional - coverage columns are NaN without it)

Method notes
  * Streets: every edge is clipped exactly to every cell it crosses. `gang_*`
    = narrow-alley / pedestrian ways (living_street, footway, path, pedestrian,
    steps, service=alley), the usual OSM tagging of kampung gang in Jakarta.
  * Points (nodes, transit, Mapillary, food) are assigned to cells by integer
    grid arithmetic, so a point on a shared edge is counted exactly once.
  * Node degree = OSMnx `street_count`: intersections >= 3, dead ends == 1.
  * Transit: Euclidean distances via KD-trees, plus true walking-network
    distance to the nearest rail/BRT hub (multi-source Dijkstra on the walk
    graph) and the detour ratio network / Euclidean.
  * Population: `pop_worldpop` = WorldPop pixels split across cells by area.
    `pop_bps_dasy` = dasymetric official population: each kelurahan's BPS total
    distributed over its WorldPop pixels in proportion to WorldPop. Totals match
    BPS exactly; WorldPop only decides where people sit inside a kelurahan.
    `pop_bps_model` (the rollup weight, POP_WEIGHT) corrects WorldPop's
    documented kampung bias: each WorldPop pixel is re-weighted by
    exp(b_gang * gang_share + b_art * arterial_share) of its 100 m neighbourhood
    (shrunk toward the kelurahan value where there is little street), then
    rescaled so every kelurahan sums to its BPS total. b_* are fitted at
    kelurahan level, log(BPS) - log(WorldPop) ~ gang_share + arterial_share,
    and evaluated leave-one-out (data/processed/population_model.csv). Building
    footprints from Overture add no information beyond WorldPop in that test and
    are kept only as a covariate (building_coverage_ratio).
  * Mapillary coverage: street length within 15 m of a capture track taken in
    2018+ (10 m sampling along every edge). Detection rates per 100 m of
    *covered* street separate "not photographed" from "photographed, nothing found".
  * Densities are reported per full cell area (as specified) and per land area
    (`*_land_*`, cells with land_frac >= 0.1).
  * Analysis frame (`in_frame`): mainland Jakarta (Kepulauan Seribu excluded),
    land_frac >= 0.5, populated. `exclusion_reason` says why a cell is out.
    Rollup means and MAUP statistics use frame cells only.
  * Per-100 m-street rates are NaN where street_length_m < 10; ratios with a
    zero denominator are NaN.

Outputs
  data/processed/jakarta_grid_{100,250,500}m.parquet
  data/processed/kelurahan_rollup_from_{100,250,500}m.parquet
  data/processed/maup_sensitivity_summary.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
P = {
    "kel": ROOT / "data/raw/Jakarta_VIllages/Village_boundary.shp",
    "net": ROOT / "data/raw/osm/jakarta_walk_network.gpkg",
    "transit": ROOT / "data/raw/transit/jakarta_transit.geojson",
    "hubs": ROOT / "data/processed/transit_hubs.parquet",
    "mly": ROOT / "data/processed/mapillary_features.parquet",
    "food": ROOT / "data/processed/jakarta_food_pois_classified.parquet",
    "pop": ROOT / "data/raw/worldpop/Jakarta_worldpop_100m.tif",
    "bps": ROOT / "data/raw/population/jakarta_pop_count.csv",          # BPS 2019
    "crosswalk": ROOT / "data/raw/population/kelurahan_crosswalk.csv",  # shapefile FID -> BPS row
    "bldg": ROOT / "data/raw/overture/jakarta_buildings_points.parquet",
    "cov": ROOT / "data/raw/mapillary/coverage_sequences.parquet",
}
OUT_DIR = ROOT / "data/processed"
UTM = "EPSG:32748"

RESOLUTIONS = [100, 250, 500]
ORIGIN_STEP = 500                       # shared lattice -> nested grids
ARTERIAL = {"primary", "secondary", "tertiary", "trunk", "motorway"}
GANG = {"living_street", "footway", "path", "pedestrian", "steps"}
MIN_STREET_M = 10
MLY_MIN_YEAR = 2018
FOOD_FLAGS = {"is_informal_vendor": "informal_vendor_count",
              "is_convenience": "convenience_count",
              "is_formal_fast_food": "formal_fast_food_count",
              "is_obesogenic_swamp": "obesogenic_swamp_count"}
HUB_MODES = {"krl", "mrt_lrt", "transjakarta_brt"}
POP_WEIGHT = "pop_bps_model"
POP_MODEL_PRIOR_M = 200        # shrinkage: metres of street that weigh as much as the kelurahan share
POP_MODEL_OUT = OUT_DIR / "population_model.csv"
COVERAGE_BUFFER_M = 15
COVERAGE_MIN_YEAR = 2018
SAMPLE_STEP_M = 10
PED_CATEGORIES = ["crosswalk", "pedestrian_signal", "pedestrian_sign"]
FRAME_MIN_LAND_FRAC = 0.5
DENSITY_MIN_LAND_FRAC = 0.1
DETOUR_MIN_EUCLID_M = 100

# Intensive metrics rolled up to kelurahan as population-weighted means (frame cells).
ROLLUP_METRICS = [
    "street_density_land_km_per_km2", "intersection_density_land_km2",
    "arterial_share", "gang_share", "dead_end_ratio",
    "dist_nearest_transit_m", "dist_nearest_hub_m", "netdist_nearest_hub_m",
    "detour_ratio_hub", "mapillary_per_100m_street", "mly_coverage_share",
    "mapillary_per_100m_covered", "mly_ped_per_100m_covered",
    "building_coverage_ratio", "informal_per_100m_street",
    "swamp_per_100m_street", "obesogenic_ratio",
]
# Extensive counts summed over all cells dominated by the kelurahan.
ROLLUP_SUMS = ["pop_bps_model", "pop_bps_dasy", "pop_worldpop", "street_length_m",
               "mly_covered_street_m", "bldg_footprint_m2", "arterial_length_m",
               "gang_length_m", "intersection_count", "dead_end_count",
               "transit_nodes_count", "mly_total", "total_food_pois", *FOOD_FLAGS.values()]
MAUP_METRICS = ["swamp_per_100m_street", "mapillary_per_100m_street"]

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def xy(geoms) -> np.ndarray:
    return np.column_stack([shapely.get_x(geoms), shapely.get_y(geoms)])


def safe_div(num, den, min_den=0.0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    out = np.full(num.shape, np.nan)
    ok = den > min_den
    out[ok] = num[ok] / den[ok]
    return out


# --------------------------------------------------------------------------- #
# 1. Shared layers
# --------------------------------------------------------------------------- #
def load_kelurahan() -> gpd.GeoDataFrame:
    kel = gpd.read_file(P["kel"]).to_crs(UTM)
    kel = kel[["ID", "NAME", "IS_IN_TOWN", "geometry"]].rename(
        columns={"ID": "kelurahan_id", "NAME": "kelurahan", "IS_IN_TOWN": "kota"}).reset_index(drop=True)
    kel["geometry"] = kel.geometry.make_valid()
    kel["is_mainland"] = kel["kota"].ne("Kepulauan Seribu")
    # crosswalk fixes the two swapped shapefile NAMEs (FID 69 = PAL MERIAM, FID 90 = PALMERAH)
    cw = pd.read_csv(P["crosswalk"]).set_index("FID")
    fid = pd.Series(np.arange(1, len(kel) + 1))                      # FID = shapefile row + 1
    bps = pd.read_csv(P["bps"]).set_index("FID")["total_pop"]
    kel["kelurahan"] = fid.map(cw["kelurahan"]).to_numpy()
    kel["pop_bps"] = fid.map(cw["bps_fid"]).map(bps).to_numpy()
    return kel


def walk_distance_to_hubs(edges, node_osmid, node_xy, hub_xy) -> tuple[cKDTree, np.ndarray]:
    """Walking-network distance (m) from every node to the nearest hub."""
    n = len(node_osmid)
    pos = pd.Series(np.arange(n), index=node_osmid)
    ui = pos.reindex(edges["u"].to_numpy()).to_numpy(float)
    vi = pos.reindex(edges["v"].to_numpy()).to_numpy(float)
    ok = np.isfinite(ui) & np.isfinite(vi) & (ui != vi)
    ew = pd.DataFrame({"a": np.minimum(ui, vi)[ok].astype(int), "b": np.maximum(ui, vi)[ok].astype(int),
                       "w": np.maximum(edges["edge_length_m"].to_numpy()[ok], 0.01)})
    ew = ew.groupby(["a", "b"], as_index=False)["w"].min()           # parallel edges -> shortest
    graph = csr_matrix((ew.w, (ew.a, ew.b)), shape=(n, n))
    tree = cKDTree(node_xy)
    snap_d, snap_i = tree.query(hub_xy)
    src = pd.DataFrame({"i": snap_i, "d": snap_d}).groupby("i")["d"].min()
    dist, _, nearest = dijkstra(graph, directed=False, indices=src.index.to_numpy(),
                                min_only=True, return_predecessors=True)
    snap = np.zeros(n)
    snap[src.index.to_numpy()] = src.to_numpy()
    node_dist = np.where(nearest >= 0, dist + snap[np.clip(nearest, 0, None)], np.inf)
    return tree, node_dist


def load_layers() -> dict:
    L: dict = {}
    kel = load_kelurahan()
    L["kel"] = kel
    L["jakarta"] = kel.geometry.union_all()
    shapely.prepare(L["jakarta"])
    inside = lambda pts: shapely.contains_xy(L["jakarta"], pts[:, 0], pts[:, 1])

    # Street network
    edges = gpd.read_file(P["net"], layer="edges", columns=["u", "v", "highway", "service"]).to_crs(UTM)
    edges["edge_length_m"] = edges.length
    tokens = edges["highway"].astype(str).str.findall(r"[a-z_]+")
    edges["is_arterial"] = tokens.map(lambda t: any(x in ARTERIAL for x in t))
    edges["is_gang"] = tokens.map(lambda t: any(x in GANG for x in t)) | \
        edges["service"].astype(str).eq("alley")
    L["edges"] = edges[["edge_length_m", "is_arterial", "is_gang", "geometry"]]
    nodes = gpd.read_file(P["net"], layer="nodes", columns=["osmid", "street_count"]).to_crs(UTM)
    L["node_xy"] = xy(nodes.geometry.values)
    L["node_deg"] = nodes["street_count"].to_numpy()
    log(f"network: {len(edges)} edges ({edges.edge_length_m.sum() / 1e3:,.0f} km; "
        f"{edges.is_arterial.mean():.1%} arterial, "
        f"{edges.loc[edges.is_gang, 'edge_length_m'].sum() / edges.edge_length_m.sum():.1%} gang by length), "
        f"{len(nodes)} nodes")

    # Transit
    tr = gpd.read_file(P["transit"]).to_crs(UTM)
    t_xy = xy(tr.geometry.representative_point().values)
    L["transit_xy"] = t_xy[inside(t_xy)]
    hubs = gpd.read_parquet(P["hubs"]).to_crs(UTM)
    L["hub_xy"] = xy(hubs[hubs["mode"].isin(HUB_MODES)].geometry.values)
    L["transit_tree"] = cKDTree(L["transit_xy"])
    L["hub_tree"] = cKDTree(L["hub_xy"])
    L["node_tree"], L["node_hub_dist"] = walk_distance_to_hubs(
        edges, nodes["osmid"].to_numpy(), L["node_xy"], L["hub_xy"])
    reach = np.isfinite(L["node_hub_dist"]).mean()
    log(f"transit: {len(L['transit_xy'])} raw points in Jakarta, {len(L['hub_xy'])} rail/BRT hubs; "
        f"{reach:.1%} of network nodes can reach a hub on the walk network")

    # Mapillary (same 2018+ filter as step 2)
    m = gpd.read_parquet(P["mly"], columns=["category", "last_seen_at", "geometry"])
    m = m[m["last_seen_at"].dt.year >= MLY_MIN_YEAR].to_crs(UTM)
    L["mly_xy"] = xy(m.geometry.values)
    L["mly_cat"] = m["category"].to_numpy()
    log(f"mapillary: {len(m)} detections (last seen {MLY_MIN_YEAR}+)")

    # Food POIs inside Jakarta
    f = gpd.read_parquet(P["food"], columns=["in_jakarta", *FOOD_FLAGS, "geometry"])
    f = f[f["in_jakarta"]].to_crs(UTM)
    L["food_xy"] = xy(f.geometry.values)
    L["food_flags"] = {k: f[k].to_numpy(bool) for k in FOOD_FLAGS}
    log(f"food: {len(f)} POIs in Jakarta")

    # WorldPop pixels (centre in Jakarta) + dasymetric BPS rescaling per kelurahan
    with rasterio.open(P["pop"]) as r:
        arr, t, crs = r.read(1, masked=True), r.transform, r.crs
    rows, cols = np.nonzero(~np.ma.getmaskarray(arr) & (arr.filled(0) > 0))
    vals = np.asarray(arr[rows, cols], float)
    x0, y0 = t * (cols, rows)
    x1, y1 = t * (cols + 1, rows + 1)
    cells = gpd.GeoSeries(shapely.box(x0, np.minimum(y0, y1), x1, np.maximum(y0, y1)),
                          crs=crs).to_crs(UTM)
    c_xy = xy(cells.centroid.values)
    keep = inside(c_xy)
    wp = vals[keep]
    pi, ki = kel.sindex.query(shapely.points(c_xy[keep]), predicate="within")
    pix_kel = np.full(len(wp), -1)
    pix_kel[pi] = ki
    has = pix_kel >= 0
    wp_sum = np.bincount(pix_kel[has], weights=wp[has], minlength=len(kel))
    bps = kel["pop_bps"].to_numpy(float)
    factor = np.where(np.isfinite(bps) & (wp_sum > 0), bps / np.where(wp_sum > 0, wp_sum, 1), 1.0)
    L["pix_xy"] = c_xy[keep]
    L["pop_geom"] = cells.values[keep]
    L["pop_val"] = wp
    L["pop_bps_val"] = wp * np.where(has, factor[np.clip(pix_kel, 0, None)], 1.0)
    L["pop_area"] = shapely.area(L["pop_geom"])
    lost = kel.loc[np.isfinite(bps) & (wp_sum == 0), "kelurahan"].tolist()
    no_bps = kel.loc[~np.isfinite(bps), "kelurahan"].tolist()
    log(f"population: WorldPop {wp.sum():,.0f} | BPS-dasymetric {L['pop_bps_val'].sum():,.0f} "
        f"(BPS file {np.nansum(bps):,.0f}); kelurahan with BPS but no WorldPop pixel: {lost or 'none'}; "
        f"no BPS value (WorldPop kept): {no_bps or 'none'}")
    kel["pop_worldpop_px"] = wp_sum
    L["pix_kel"] = pix_kel

    load_buildings(L, kel)
    model_population(L, kel)
    load_coverage(L, edges)
    return L


def load_buildings(L: dict, kel: gpd.GeoDataFrame) -> None:
    b = pd.read_parquet(P["bldg"], columns=["x", "y", "footprint_m2"])
    L["bldg_xy"] = b[["x", "y"]].to_numpy(float)
    L["bldg_foot"] = b["footprint_m2"].to_numpy(float)
    bi, ki = kel.sindex.query(shapely.points(L["bldg_xy"]), predicate="within")
    kel["bldg_footprint_m2"] = np.bincount(ki, weights=L["bldg_foot"][bi], minlength=len(kel))
    log(f"buildings: {len(b):,} footprints ({L['bldg_foot'].sum() / 1e6:,.1f} km2)")


def street_lengths(g: gpd.GeoDataFrame, edges: gpd.GeoDataFrame) -> dict:
    """Exact clipped street / arterial / gang length per cell."""
    n = len(g)
    ei, ci = g.sindex.query(edges.geometry.values, predicate="intersects")
    seg = shapely.length(shapely.intersection(edges.geometry.values[ei], g.geometry.values[ci]))
    out = {"street": np.bincount(ci, weights=seg, minlength=n)}
    for name, flag in [("arterial", "is_arterial"), ("gang", "is_gang")]:
        sel = edges[flag].to_numpy()[ei]
        out[name] = np.bincount(ci[sel], weights=seg[sel], minlength=n)
    return out


def model_population(L: dict, kel: gpd.GeoDataFrame) -> None:
    """BPS population distributed over WorldPop pixels re-weighted by street mix."""
    fn = Fishnet(100, kel, L["jakarta"])
    g = fn.gdf
    sl = street_lengths(g, L["edges"])
    kpos = pd.Series(np.arange(len(kel)), index=kel["kelurahan_id"])
    k_cell = kpos.loc[g["kelurahan_id"]].to_numpy()

    # kelurahan design: shares from street length, WorldPop from exact pixel sums
    K = pd.DataFrame({"k": k_cell, "street": sl["street"], "gang": sl["gang"],
                      "art": sl["arterial"]}).groupby("k").sum().reindex(range(len(kel)), fill_value=0)
    gang_k = safe_div(K["gang"], K["street"])
    art_k = safe_div(K["art"], K["street"])
    bps = kel["pop_bps"].to_numpy(float)
    wp_k = kel["pop_worldpop_px"].to_numpy(float)
    use = kel["is_mainland"].to_numpy() & np.isfinite(bps) & (wp_k > 0) & np.isfinite(gang_k)
    y = np.log(bps[use]) - np.log(wp_k[use])
    X = np.column_stack([np.ones(use.sum()), gang_k[use], art_k[use]])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    # leave-one-out check against plain WorldPop (median absolute log error)
    loo = np.empty(len(y))
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        loo[i] = X[i] @ np.linalg.lstsq(X[m], y[m], rcond=None)[0]
    err_model = np.median(np.abs(y - loo))
    loo0 = np.array([np.mean(np.delete(y, i)) for i in range(len(y))])   # WorldPop x constant
    err_wp = np.median(np.abs(y - loo0))
    pd.DataFrame({"term": ["intercept", "gang_share", "arterial_share",
                           "loo_median_abs_log_error_model", "loo_median_abs_log_error_worldpop",
                           "n_kelurahan"],
                  "value": [*beta, err_model, err_wp, int(use.sum())]}).to_csv(POP_MODEL_OUT, index=False)

    # pixel weights from shrunk 100 m street mix
    st = sl["street"]
    gang_c = (sl["gang"] + POP_MODEL_PRIOR_M * np.nan_to_num(gang_k[k_cell])) / (st + POP_MODEL_PRIOR_M)
    art_c = (sl["arterial"] + POP_MODEL_PRIOR_M * np.nan_to_num(art_k[k_cell])) / (st + POP_MODEL_PRIOR_M)
    cell = fn.assign(L["pix_xy"])
    has = cell >= 0
    mult = np.ones(len(cell))
    mult[has] = np.exp(beta[1] * gang_c[cell[has]] + beta[2] * art_c[cell[has]])
    w = L["pop_val"] * mult
    pk = L["pix_kel"]
    inkel = pk >= 0
    w_sum = np.bincount(pk[inkel], weights=w[inkel], minlength=len(kel))
    ok_kel = np.isfinite(bps) & (w_sum > 0)
    factor = np.where(ok_kel, bps / np.where(w_sum > 0, w_sum, 1), np.nan)
    f_pix = np.where(inkel, factor[np.clip(pk, 0, None)], np.nan)
    # no BPS (TMII) or outside kelurahan: keep the WorldPop-based value
    L["pop_model_val"] = np.where(np.isfinite(f_pix), w * f_pix, L["pop_bps_val"])
    log(f"population model: log(BPS/WorldPop) = {beta[0]:+.2f} {beta[1]:+.2f}*gang_share "
        f"{beta[2]:+.2f}*arterial_share (n={use.sum()}); LOO median error x{np.exp(err_model):.2f} "
        f"vs WorldPop x{np.exp(err_wp):.2f}; total {L['pop_model_val'].sum():,.0f}")


def load_coverage(L: dict, edges: gpd.GeoDataFrame) -> None:
    """Sample every street edge at ~10 m and flag samples near a 2018+ capture track."""
    L["cov"] = None
    if not P["cov"].exists():
        log("coverage: no capture-track file (run step 1 --coverage); coverage columns will be NaN")
        return
    cov = gpd.read_parquet(P["cov"])
    cov = cov[cov["captured_at"].dt.year >= COVERAGE_MIN_YEAR].to_crs(UTM)
    length = edges["edge_length_m"].to_numpy()
    n = np.maximum(1, np.ceil(length / SAMPLE_STEP_M)).astype(int)
    idx = np.repeat(np.arange(len(edges)), n)
    start = np.repeat(np.cumsum(n) - n, n)
    frac = (np.arange(n.sum()) - start + 0.5) / np.repeat(n, n)
    pts = shapely.line_interpolate_point(edges.geometry.values[idx], frac, normalized=True)
    tree = shapely.STRtree(cov.geometry.values)
    hit = tree.query(pts, predicate="dwithin", distance=COVERAGE_BUFFER_M)[0]
    covered = np.zeros(len(pts), bool)
    covered[np.unique(hit)] = True
    L["cov"] = {"xy": xy(pts), "w": (length / n)[idx], "covered": covered,
                "gang": edges["is_gang"].to_numpy()[idx]}
    w = L["cov"]["w"]
    log(f"coverage: {len(cov)} track pieces ({COVERAGE_MIN_YEAR}+) | {covered.mean():.1%} of street samples "
        f"covered; gang {np.average(covered[L['cov']['gang']], weights=w[L['cov']['gang']]):.1%}, "
        f"other {np.average(covered[~L['cov']['gang']], weights=w[~L['cov']['gang']]):.1%}")


# --------------------------------------------------------------------------- #
# 2. Grid
# --------------------------------------------------------------------------- #
class Fishnet:
    """Regular grid over the Jakarta bbox; cells kept only where they overlap Jakarta."""

    def __init__(self, res: int, kel: gpd.GeoDataFrame, jakarta):
        self.res = res
        minx, miny, maxx, maxy = jakarta.bounds
        self.x0 = np.floor(minx / ORIGIN_STEP) * ORIGIN_STEP
        self.y0 = np.floor(miny / ORIGIN_STEP) * ORIGIN_STEP
        self.nx = int(np.ceil((maxx - self.x0) / res))
        self.ny = int(np.ceil((maxy - self.y0) / res))
        ix, iy = (a.ravel() for a in np.meshgrid(np.arange(self.nx), np.arange(self.ny)))
        boxes = shapely.box(self.x0 + ix * res, self.y0 + iy * res,
                            self.x0 + (ix + 1) * res, self.y0 + (iy + 1) * res)

        # cell x kelurahan overlaps -> keep overlapping cells, dominant kelurahan
        ci, ki = kel.sindex.query(boxes, predicate="intersects")
        area = shapely.area(shapely.intersection(boxes[ci], kel.geometry.values[ki]))
        pairs = pd.DataFrame({"ci": ci, "ki": ki, "area": area})
        pairs = pairs[pairs.area > 0]
        dom = pairs.loc[pairs.groupby("ci")["area"].idxmax()]
        land = pairs.groupby("ci")["area"].sum()

        keep = dom["ci"].to_numpy()
        dk = dom["ki"].to_numpy()
        self.ix, self.iy = ix[keep], iy[keep]
        self.lookup = np.full(self.nx * self.ny, -1, dtype=np.int64)
        self.lookup[self.iy * self.nx + self.ix] = np.arange(len(keep))
        self.gdf = gpd.GeoDataFrame({
            "grid_id": [f"{res}m_{a}_{b}" for a, b in zip(self.ix, self.iy)],
            "col": self.ix, "row": self.iy,
            "kelurahan_id": kel["kelurahan_id"].to_numpy()[dk],
            "kelurahan": kel["kelurahan"].to_numpy()[dk],
            "kota": kel["kota"].to_numpy()[dk],
            "is_mainland": kel["is_mainland"].to_numpy()[dk],
            "land_frac": (land.loc[keep].to_numpy() / res ** 2).clip(0, 1),
        }, geometry=boxes[keep], crs=UTM)

    def assign(self, pts: np.ndarray) -> np.ndarray:
        """Row index of the cell containing each point (-1 if none)."""
        if len(pts) == 0:
            return np.empty(0, dtype=np.int64)
        cx = np.floor((pts[:, 0] - self.x0) / self.res).astype(np.int64)
        cy = np.floor((pts[:, 1] - self.y0) / self.res).astype(np.int64)
        ok = (cx >= 0) & (cx < self.nx) & (cy >= 0) & (cy < self.ny)
        out = np.full(len(pts), -1, dtype=np.int64)
        out[ok] = self.lookup[cy[ok] * self.nx + cx[ok]]
        return out

    def count(self, rows: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        sel = rows >= 0 if mask is None else (rows >= 0) & mask
        return np.bincount(rows[sel], minlength=len(self.gdf))

    def centroids(self) -> np.ndarray:
        return np.column_stack([self.x0 + (self.ix + 0.5) * self.res,
                                self.y0 + (self.iy + 0.5) * self.res])


def build_grid(res: int, L: dict) -> gpd.GeoDataFrame:
    fn = Fishnet(res, L["kel"], L["jakarta"])
    g = fn.gdf
    n = len(g)
    cells = g.geometry.values
    cell_km2 = res * res / 1e6
    land_km2 = np.where(g.land_frac >= DENSITY_MIN_LAND_FRAC, g.land_frac * cell_km2, 0)
    log(f"{res} m: {n} cells overlap Jakarta")

    # --- streets: exact clipped lengths
    sl = street_lengths(g, L["edges"])
    g["street_length_m"] = sl["street"]
    for name in ["arterial", "gang"]:
        g[f"{name}_length_m"] = sl[name]
        g[f"{name}_share"] = safe_div(g[f"{name}_length_m"], g.street_length_m)
    g["street_density_km_per_km2"] = g.street_length_m / 1e3 / cell_km2
    g["street_density_land_km_per_km2"] = safe_div(g.street_length_m / 1e3, land_km2)

    rows = fn.assign(L["node_xy"])
    g["intersection_count"] = fn.count(rows, L["node_deg"] >= 3)
    g["dead_end_count"] = fn.count(rows, L["node_deg"] == 1)
    g["intersection_density_km2"] = g.intersection_count / cell_km2
    g["intersection_density_land_km2"] = safe_div(g.intersection_count, land_km2)
    g["dead_end_ratio"] = safe_div(g.dead_end_count, g.intersection_count + g.dead_end_count)

    # --- transit (Euclidean + walking network)
    g["transit_nodes_count"] = fn.count(fn.assign(L["transit_xy"]))
    cxy = fn.centroids()
    g["dist_nearest_transit_m"] = L["transit_tree"].query(cxy)[0]
    g["dist_nearest_hub_m"] = L["hub_tree"].query(cxy)[0]
    snap_d, nid = L["node_tree"].query(cxy)
    net = snap_d + L["node_hub_dist"][nid]
    net[(snap_d > res * np.sqrt(0.5)) | ~np.isfinite(net)] = np.nan   # no network in/near cell
    g["netdist_nearest_hub_m"] = net
    g["detour_ratio_hub"] = np.where(g.dist_nearest_hub_m >= DETOUR_MIN_EUCLID_M,
                                     net / g.dist_nearest_hub_m, np.nan)

    # --- Mapillary
    rows = fn.assign(L["mly_xy"])
    g["mly_total"] = fn.count(rows)
    for cat in sorted(set(L["mly_cat"])):
        g[f"mly_{cat}"] = fn.count(rows, L["mly_cat"] == cat)
    g["mapillary_per_100m_street"] = safe_div(g.mly_total * 100, g.street_length_m, MIN_STREET_M - 1e-9)
    g["mly_ped_total"] = g[[f"mly_{c}" for c in PED_CATEGORIES]].sum(axis=1)
    if L["cov"] is not None:
        c = L["cov"]
        rows = fn.assign(c["xy"])
        ok = rows >= 0
        sampled = np.bincount(rows[ok], weights=c["w"][ok], minlength=n)
        cov_m = np.bincount(rows[ok], weights=(c["w"] * c["covered"])[ok], minlength=n)
        gk = ok & c["gang"]
        g["mly_covered_street_m"] = cov_m
        g["mly_coverage_share"] = safe_div(cov_m, sampled)
        g["mly_gang_coverage_share"] = safe_div(
            np.bincount(rows[gk], weights=(c["w"] * c["covered"])[gk], minlength=n),
            np.bincount(rows[gk], weights=c["w"][gk], minlength=n))
    else:
        g["mly_covered_street_m"] = np.nan
        g["mly_coverage_share"] = np.nan
        g["mly_gang_coverage_share"] = np.nan
    g["mapillary_per_100m_covered"] = safe_div(g.mly_total * 100, g.mly_covered_street_m, MIN_STREET_M - 1e-9)
    g["mly_ped_per_100m_covered"] = safe_div(g.mly_ped_total * 100, g.mly_covered_street_m, MIN_STREET_M - 1e-9)

    # --- food
    rows = fn.assign(L["food_xy"])
    g["total_food_pois"] = fn.count(rows)
    for flag, col in FOOD_FLAGS.items():
        g[col] = fn.count(rows, L["food_flags"][flag])
    g["informal_per_100m_street"] = safe_div(g.informal_vendor_count * 100, g.street_length_m, MIN_STREET_M - 1e-9)
    g["swamp_per_100m_street"] = safe_div(g.obesogenic_swamp_count * 100, g.street_length_m, MIN_STREET_M - 1e-9)
    g["obesogenic_ratio"] = safe_div(g.obesogenic_swamp_count, g.total_food_pois)

    # --- population (area-weighted apportionment of pixels)
    pi, ci = g.sindex.query(L["pop_geom"], predicate="intersects")
    share = shapely.area(shapely.intersection(L["pop_geom"][pi], cells[ci])) / L["pop_area"][pi]
    g["pop_worldpop"] = np.bincount(ci, weights=L["pop_val"][pi] * share, minlength=n)
    g["pop_bps_dasy"] = np.bincount(ci, weights=L["pop_bps_val"][pi] * share, minlength=n)
    g["pop_bps_model"] = np.bincount(ci, weights=L["pop_model_val"][pi] * share, minlength=n)
    rows = fn.assign(L["bldg_xy"])
    ok = rows >= 0
    g["bldg_footprint_m2"] = np.bincount(rows[ok], weights=L["bldg_foot"][ok], minlength=n)
    g["building_coverage_ratio"] = safe_div(g.bldg_footprint_m2, land_km2 * 1e6)
    g["pop_density_land_km2"] = safe_div(g[POP_WEIGHT], land_km2)

    # --- analysis frame
    g["street_ok"] = g.street_length_m >= MIN_STREET_M
    g["exclusion_reason"] = np.select(
        [~g.is_mainland, g.land_frac < FRAME_MIN_LAND_FRAC, g[POP_WEIGHT] <= 0],
        ["kepulauan_seribu", f"land_frac<{FRAME_MIN_LAND_FRAC}", "unpopulated"], default="")
    g["in_frame"] = g["exclusion_reason"].eq("")
    log(f"{res} m: street {g.street_length_m.sum() / 1e3:,.0f} km | pop BPS-dasy {g.pop_bps_dasy.sum():,.0f} "
        f"| BPS-model {g.pop_bps_model.sum():,.0f} "
        f"| WorldPop {g.pop_worldpop.sum():,.0f} | food {g.total_food_pois.sum()} | "
        f"mapillary {g.mly_total.sum()} | frame {int(g.in_frame.sum())}/{n} cells")
    return g


# --------------------------------------------------------------------------- #
# 3. Kelurahan population-weighted rollup
# --------------------------------------------------------------------------- #
def rollup(g: gpd.GeoDataFrame, kel: gpd.GeoDataFrame) -> pd.DataFrame:
    """Sums over all cells a kelurahan dominates; population-weighted means over
    its frame cells. Every kelurahan gets a row (NaN where it has no frame cell,
    e.g. Kepulauan Seribu, or GALUR at 500 m which is smaller than one cell)."""
    df = pd.DataFrame(g.drop(columns="geometry"))
    k = df["kelurahan_id"]
    out = df.groupby("kelurahan_id").agg(n_cells=("grid_id", "size"))
    out["n_cells_in_frame"] = df["in_frame"].groupby(k).sum()
    for c in ROLLUP_SUMS:
        out[c] = df.groupby("kelurahan_id")[c].sum()
    fr = df[df["in_frame"]]
    w, kf = fr[POP_WEIGHT], fr["kelurahan_id"]
    for m in ROLLUP_METRICS:
        valid = fr[m].notna()
        num = (fr[m].where(valid, 0) * w).groupby(kf).sum()
        den = w.where(valid, 0).groupby(kf).sum()
        out[f"pw_{m}"] = num / den.replace(0, np.nan)
    meta = kel.set_index("kelurahan_id")[["kelurahan", "kota", "is_mainland", "pop_bps",
                                           "pop_worldpop_px", "bldg_footprint_m2"]] \
        .rename(columns={"bldg_footprint_m2": "kel_bldg_footprint_m2"})
    out = meta.join(out)
    out[["n_cells", "n_cells_in_frame"]] = out[["n_cells", "n_cells_in_frame"]].fillna(0).astype(int)
    return out.reset_index()


# --------------------------------------------------------------------------- #
# 4. MAUP diagnostics (frame cells; mainland kelurahan)
# --------------------------------------------------------------------------- #
def grid_diagnostics(g: gpd.GeoDataFrame) -> dict:
    fr = g[g.in_frame]
    d = {
        "total_cells": len(g),
        "frame_cells": len(fr),
        "pct_frame_zero_street": 100 * (fr.street_length_m == 0).mean(),
        "pct_frame_with_mapillary": 100 * (fr.mly_total > 0).mean(),
        "total_pop_bps_dasy": g.pop_bps_dasy.sum(),
        "total_pop_bps_model": g.pop_bps_model.sum(),
        "total_pop_worldpop": g.pop_worldpop.sum(),
        "total_street_km": g.street_length_m.sum() / 1e3,
    }
    for m in MAUP_METRICS:
        v = fr[m].dropna()
        q1, q3 = v.quantile([0.25, 0.75])
        d[f"{m}__n_valid"] = len(v)
        d[f"{m}__mean"] = v.mean()
        d[f"{m}__median"] = v.median()
        d[f"{m}__iqr"] = q3 - q1
        d[f"{m}__cv"] = v.std() / v.mean() if v.mean() else np.nan
    return d


def main() -> int:
    L = load_layers()
    diags, rolls = {}, {}
    for res in RESOLUTIONS:
        g = build_grid(res, L)
        g.to_parquet(OUT_DIR / f"jakarta_grid_{res}m.parquet", index=False)
        r = rollup(g, L["kel"])
        r.to_parquet(OUT_DIR / f"kelurahan_rollup_from_{res}m.parquet", index=False)
        diags[f"{res}m"] = grid_diagnostics(g)
        rolls[res] = r[r.is_mainland].set_index("kelurahan_id")
        log(f"{res} m: saved grid ({g.shape[1]} cols) and rollup ({len(r)} kelurahan)")

    diag = pd.DataFrame(diags)
    diag.index.name = "metric"
    diag.insert(0, "section", "grid_frame")

    spear = []
    print("\n=== Kelurahan rank stability (Spearman, mainland, population-weighted) ===")
    for m in MAUP_METRICS:
        tbl = pd.DataFrame({f"{res}m": rolls[res][f"pw_{m}"] for res in RESOLUTIONS})
        corr = tbl.corr(method="spearman")
        print(f"\n{m}  (n kelurahan with values: {len(tbl.dropna())})")
        print(corr.round(3).to_string())
        c = corr.copy()
        c.index = [f"{m} vs {i}" for i in c.index]
        c.insert(0, "section", "spearman_kelurahan")
        spear.append(c)

    summary = pd.concat([diag, *spear])
    summary.index.name = "metric"
    summary.to_csv(OUT_DIR / "maup_sensitivity_summary.csv")
    print("\n=== Grid-level MAUP comparison (analysis-frame cells) ===")
    with pd.option_context("display.float_format", "{:,.3f}".format, "display.width", 140):
        print(diag.drop(columns="section").to_string())
    log("wrote data/processed/maup_sensitivity_summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
