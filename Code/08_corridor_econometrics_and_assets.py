"""Reproduce the Jakarta corridor analyses from the four processed GeoParquet inputs."""

import argparse
import warnings
from hashlib import file_digest
from pathlib import Path
from platform import python_version

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyarrow
import scipy
from matplotlib import cm, colors
from scipy import stats

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", message="divide by zero encountered in log", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)

WORKSPACE = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--processed-dir", type=Path, default=WORKSPACE / "data" / "processed",
    help="Directory containing jakarta_grid_{100,250,500}m.parquet and transit_hubs.parquet.",
)
parser.add_argument(
    "--results-dir", type=Path, default=WORKSPACE / "reproduced",
    help="Output directory for Tables, Figures, and log.tex.",
)
args = parser.parse_args()
PROCESSED_DIR = args.processed_dir.resolve()
RESULTS_DIR = args.results_dir.resolve()
FIGURES_DIR = RESULTS_DIR / "Figures"
TABLES_DIR = RESULTS_DIR / "Tables"

log_buffer = []

def record_log(text=""):
    print(text)
    log_buffer.append(str(text))

record_log(r"\documentclass[10pt,a4paper]{article}")
record_log(r"\usepackage[utf8]{inputenc}")
record_log(r"\usepackage[margin=0.8in]{geometry}")
record_log(r"\usepackage{booktabs}")
record_log(r"\usepackage{adjustbox}")
record_log(r"\usepackage{verbatim}")
record_log(r"\begin{document}")
record_log(r"\section*{Harmonized Statistical and Methodological Audit Log (log.tex)}")
record_log(r"\begin{verbatim}")
record_log(f"Python version: {python_version()}")
record_log(
    "Python packages: " + ", ".join(
        f"{module.__name__}=={module.__version__}"
        for module in (gpd, matplotlib, np, pd, pyarrow, scipy, sns)
    )
)

# ==============================================================================
# 2. Data Loading, Dasymetric Population Density (Eq. 1), and Variable Repair
# ==============================================================================
def load_dataset(filename):
    path = PROCESSED_DIR / filename
    if not path.is_file():
        parser.error(f"Missing GeoParquet input: {path} (see --processed-dir).")
    with path.open("rb") as source:
        record_log(f"Input SHA-256 {filename}: {file_digest(source, 'sha256').hexdigest()}")
    return gpd.read_parquet(path)


grid_250 = load_dataset("jakarta_grid_250m.parquet")
grid_100 = load_dataset("jakarta_grid_100m.parquet")
grid_500 = load_dataset("jakarta_grid_500m.parquet")
hubs_raw = load_dataset("transit_hubs.parquet")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

def prepare_grid_dataset(gdf, cell_size_m):
    """
    1. Computes land-normalized BPS-WorldPop dasymetric population count and density (per km2)
       matching Equation (1) in main.tex: P_i = Pop_i / (l_i * A_cell),
       without relying on street-morphology regression weights (arterial_share or gang_share).
    2. Recomputes swamp_per_100m_street and informal_per_100m_street directly from
       obesogenic_swamp_count, informal_vendor_count, and street_length_m (> 0) so that
       valid street cells do not suffer from artificial NaN attrition (restoring all 9,625
       routed cells).
    3. Defines binary pedestrian crossing/signal indicator: I(F_i > 0) for photographed cells.
    """
    gdf = gdf.copy()
    cell_area_km2 = (cell_size_m / 1000.0) ** 2
    land_area_km2 = np.maximum(gdf["land_frac"].fillna(1.0) * cell_area_km2, 1e-4)
    gdf["eff_land_area_km2"] = land_area_km2

    if not gdf["pop_bps_dasy"].notna().any():
        raise ValueError(f"The {cell_size_m:g} m grid has no BPS–WorldPop population counts.")
    gdf["pop_exog_count"] = gdf["pop_bps_dasy"].fillna(0.0)

    # Matches Equation (1) in main.tex
    gdf["pop_exog_density_km2"] = gdf["pop_exog_count"] / land_area_km2

    if "pop_worldpop" in gdf.columns and gdf["pop_worldpop"].notna().any():
        gdf["pop_worldpop_density_km2"] = gdf["pop_worldpop"].fillna(0.0) / land_area_km2
    else:
        gdf["pop_worldpop_density_km2"] = gdf["pop_exog_density_km2"]

    # Repair 10 missing values in swamp_per_100m_street / informal_per_100m_street where street_length_m > 0
    valid_street = gdf["street_length_m"].fillna(0.0) > 0
    if "obesogenic_swamp_count" in gdf.columns:
        gdf["swamp_per_100m_street"] = np.where(
            valid_street,
            100.0 * gdf["obesogenic_swamp_count"].fillna(0.0) / gdf["street_length_m"],
            np.nan
        )
    if "informal_vendor_count" in gdf.columns:
        gdf["informal_per_100m_street"] = np.where(
            valid_street,
            100.0 * gdf["informal_vendor_count"].fillna(0.0) / gdf["street_length_m"],
            np.nan
        )
    if "total_food_pois" in gdf.columns and "obesogenic_swamp_count" in gdf.columns:
        gdf["obesogenic_ratio"] = np.where(
            gdf["total_food_pois"].fillna(0) > 0,
            gdf["obesogenic_swamp_count"].fillna(0.0) / gdf["total_food_pois"],
            np.nan
        )

    # Mapillary coverage and binary pedestrian crossing/signal feature presence
    if "mly_coverage_share" in gdf.columns:
        gdf["mly_coverage_clean"] = gdf["mly_coverage_share"].fillna(0.0).clip(0.0, 1.0)
    if "mly_ped_per_100m_covered" in gdf.columns:
        gdf["has_ped_feature"] = np.where(
            gdf["mly_ped_per_100m_covered"].notna(),
            (gdf["mly_ped_per_100m_covered"] > 0).astype(float),
            np.nan
        )

    return gdf

grid_250 = prepare_grid_dataset(grid_250, 250.0)
grid_100 = prepare_grid_dataset(grid_100, 100.0)
grid_500 = prepare_grid_dataset(grid_500, 500.0)

# Match the transit layer to the projected grid used for maps.
hubs_gdf = hubs_raw.to_crs(grid_250.crs)

# ==============================================================================
# 2B. Section 0 Audit: Parquet Columns, Mapillary Composition & Transit Nodes
# ==============================================================================
record_log("\n=== 0. PARQUET SCHEMA, MAPILLARY FEATURE BREAKDOWN & TRANSIT AUDIT ===")
all_cols_250 = [c for c in grid_250.columns if c != "geometry"]
record_log(f"jakarta_grid_250m.parquet columns ({len(all_cols_250)}): {', '.join(all_cols_250)}")

if hubs_raw is not None:
    hub_cols = [c for c in hubs_raw.columns if c != "geometry"]
    record_log(f"transit_hubs.parquet rows: {len(hubs_raw)}, columns: {', '.join(hub_cols)}")
    for hc in hub_cols:
        if hubs_raw[hc].dtype == "object" or str(hubs_raw[hc].dtype).startswith("category"):
            vc = hubs_raw[hc].value_counts(dropna=False).head(10).to_dict()
            record_log(f"  transit_hubs['{hc}'] breakdown: {vc}")

# Primary Descriptive Sample (Mainland populated cells with OSM street network > 0)
n_total_loaded = len(grid_250)
n_mainland_frame = int((grid_250["in_frame"] == True).sum())
df = grid_250[(grid_250["in_frame"] == True) & (grid_250["street_length_m"] > 0)].copy()
n_street_cells = len(df)

mly_cols = [c for c in df.columns if c.startswith("mly_") or c.startswith("mapillary_")]
record_log(f"Mapillary columns in grid_250: {mly_cols}")
for mc in mly_cols:
    non_na = int(df[mc].notna().sum())
    pos_cnt = int((df[mc].fillna(0) > 0).sum())
    s_val = float(df[mc].fillna(0).sum())
    m_val = float(df[mc].mean())
    record_log(f"  {mc:28s}: non-null={non_na:4d}, >0 cells={pos_cnt:4d} ({100*pos_cnt/len(df):5.1f}%), sum={s_val:10.1f}, mean={m_val:.4f}")

for tc in ["dist_nearest_transit_m", "dist_nearest_hub_m", "netdist_nearest_hub_m", "detour_ratio_hub"]:
    if tc in df.columns:
        record_log(
            f"  {tc:28s}: non-null={int(df[tc].notna().sum()):4d}, "
            f"median={df[tc].median():.2f}, mean={df[tc].mean():.2f}, iqr={np.nanpercentile(df[tc].dropna(),75)-np.nanpercentile(df[tc].dropna(),25):.2f}"
        )

# ==============================================================================
# 3. Sample Attrition Waterfall & Analytical Definitions
# ==============================================================================
n_valid_netdist = int(df["netdist_nearest_hub_m"].notna().sum())
n_valid_detour = int(df["detour_ratio_hub"].notna().sum())
n_valid_ped = int(df["mly_ped_per_100m_covered"].notna().sum())
n_cov_ge25 = int((df["mly_coverage_clean"] >= 0.25).sum())

# Full Routed Econometric Sample (n = 9,625: all populated street cells with valid walking detour ratio)
routed_cols = [
    "swamp_per_100m_street", "informal_per_100m_street",
    "detour_ratio_hub", "netdist_nearest_hub_m",
    "arterial_share", "gang_share", "pop_exog_density_km2",
    "kota", "kelurahan"
]
routed_df = df.dropna(subset=routed_cols).copy()
n_routed_reg = len(routed_df)
n_clusters_routed = routed_df["kelurahan"].nunique()

# Photographed Subsample (n = 8,256: routed cells that also have Mapillary imagery > 0m)
photo_df = routed_df.dropna(subset=["mly_ped_per_100m_covered", "mly_coverage_share"]).copy()
n_photo_reg = len(photo_df)
n_clusters_photo = photo_df["kelurahan"].nunique()

record_log("\n=== 1. SAMPLE ATTRITION WATERFALL & ANALYTICAL DEFINITIONS ===")
record_log(f"Step 1 - Total 250m grid cells covering DKI Jakarta: {n_total_loaded}")
record_log(f"Step 2 - Mainland populated in-frame cells (excluding Kepulauan Seribu & water): {n_mainland_frame}")
record_log(f"Step 3 - Populated cells with OSM street network > 0m (Primary Descriptive Sample): {n_street_cells}")
record_log(f"         -> Total Dasymetric Population (BPS-WorldPop, Eq. 1): {df['pop_exog_count'].sum():,.0f}")
if "pop_worldpop" in df.columns:
    record_log(f"         -> Uncalibrated WorldPop Total (for audit comparison): {df['pop_worldpop'].sum():,.0f}")
if "pop_bps_model" in df.columns:
    record_log(f"         -> Legacy Street-Weighted Population (pop_bps_model): {df['pop_bps_model'].sum():,.0f}")
record_log(f"         -> Cells with valid network distance (netdist_nearest_hub_m notna): {n_valid_netdist} (unrouted isolated cells = {n_street_cells - n_valid_netdist})")
record_log(f"         -> Cells with valid detour ratio (detour_ratio_hub notna, Full Routed Sample): {n_routed_reg} across {n_clusters_routed} Kelurahan clusters")
record_log(f"         -> Cells with valid photographed-street feature density: {n_valid_ped} (coverage >= 25% street length: {n_cov_ge25})")
record_log(f"         -> Photographed cells with a detected crossing/sign/signal: {int(df['has_ped_feature'].sum())} ({100 * df['has_ped_feature'].mean():.1f}%)")
record_log(f"Step 4 - Photographed Routed Subsample (both valid detour ratio & Mapillary > 0m): {n_photo_reg} across {n_clusters_photo} Kelurahan clusters")
record_log(f"Step 5a - Full Routed cells with Calorie-Dense Outlet > 0: {int((routed_df['swamp_per_100m_street'] > 0).sum())} ({100*(routed_df['swamp_per_100m_street'] > 0).mean():.1f}%)")
record_log(f"         (Photographed subsample with Calorie-Dense Outlet > 0: {int((photo_df['swamp_per_100m_street'] > 0).sum())} / {n_photo_reg})")
record_log(f"Step 5b - Full Routed cells with Total Food POIs > 0 (Valid Relative Swamp Ratio): {int(routed_df['obesogenic_ratio'].notna().sum())} ({100*routed_df['obesogenic_ratio'].notna().mean():.1f}%)")
record_log(f"         (Photographed subsample with Total Food POIs > 0: {int(photo_df['obesogenic_ratio'].notna().sum())} / {n_photo_reg})")
if "total_food_pois" in routed_df.columns:
    record_log(f"         -> Routed cells with Total Food POIs >= 3: {int((routed_df['total_food_pois'] >= 3).sum())}; Total Food POIs >= 5: {int((routed_df['total_food_pois'] >= 5).sum())}")

total_swamp_pois = int(df["obesogenic_swamp_count"].sum()) if "obesogenic_swamp_count" in df.columns else 0
total_inf_pois = int(df["informal_vendor_count"].sum()) if "informal_vendor_count" in df.columns else 0
total_conv_pois = int(df["convenience_count"].sum()) if "convenience_count" in df.columns else 0
total_ff_pois = int(df["formal_fast_food_count"].sum()) if "formal_fast_food_count" in df.columns else 0
total_all_pois = int(df["total_food_pois"].sum()) if "total_food_pois" in df.columns else 0
record_log(
    f"POI Counts across Descriptive Sample (n={n_street_cells}): Total Food POIs = {total_all_pois}, "
    f"Calorie-Dense (Swamp) POIs = {total_swamp_pois} [Fast Food={total_ff_pois}, Convenience={total_conv_pois}, Informal={total_inf_pois}]"
)

# ==============================================================================
# 4. Harmonized Mathematical Definitions & Spatial Stratifications
# ==============================================================================
record_log("\n=== 2. HARMONIZED VARIABLE DEFINITIONS & FORMULAS ===")
record_log("1. Walking Detour Ratio (detour_ratio_hub): D_i = d_N,i / d_E,i")
record_log("2. Pedestrian Crossing/Signal Presence (has_ped_feature) & Density (mly_ped_per_100m_covered):")
record_log(
    "   F_i = mly_ped_total (crosswalks, pedestrian signs, and pedestrian signals;"
    " excludes streetlights, generic furniture, and general traffic lights)"
)
record_log("   Presence I(F_i > 0) = 1 if cell i has >= 1 detected pedestrian crossing/signal feature (defined on photographed cells)")
record_log("3. Calorie-Dense Outlet Density (swamp_per_100m_street): Y_i = 100 * M_i / L_i")
record_log("4. Relative Food Swamp Ratio (obesogenic_ratio): R_i = M_i / T_i for cells with T_i > 0")
record_log("5. Dasymetric Population Density (pop_exog_density_km2): P_i = Pop_BPS_WorldPop_i / (l_i * A_cell) [Matches Eq. 1]")

dist_bins = [0, 400, 800, 1500, np.inf]
dist_labels = ["<= 400m", "400m - 800m", "800m - 1500m", "> 1500m"]
df["distance_band"] = pd.cut(df["netdist_nearest_hub_m"], bins=dist_bins, labels=dist_labels, include_lowest=True)

tex_band_map = {
    "<= 400m": "$\\le 400$ m",
    "400m - 800m": "400--800 m",
    "800m - 1500m": "800--1500 m",
    "> 1500m": "$> 1500$ m"
}

def assign_morphology(row):
    if row["arterial_share"] >= 0.25:
        return "Arterial Commercial Core"
    elif row["gang_share"] >= 0.50:
        return "Dense Kampung Alley"
    return "Mixed Residential Street"

df["morphology"] = df.apply(assign_morphology, axis=1)

CORRIDOR_A_WARDS = {
    "CIKINI", "GONDANGDIA", "KEBON SIRIH", "MENTENG",
    "MENTENG ATAS", "MENTENG DALAM", "PEGANGSAAN"
}
CORRIDOR_B_WARDS = {
    "DUREN TIGA", "JATI PADANG", "KALIBATA", "PASAR MINGGU",
    "PEJATEN BARAT", "PEJATEN TIMUR", "TEBET BARAT", "TEBET TIMUR"
}
CORRIDOR_C_WARDS = {
    "BENDUNGAN HILIR", "KARET", "KARET KUNINGAN", "KARET SEMANGGI",
    "KARET TENGSIN", "MANGGARAI", "MANGGARAI SELATAN", "PASAR MANGGIS", "SETIA BUDI"
}

def assign_corridor_row(row):
    name = str(row["kelurahan"]).strip().upper()
    kota = str(row["kota"]).strip()
    if name in CORRIDOR_A_WARDS and kota in {"Jakarta Pusat", "Jakarta Selatan"}:
        return "Corridor A (Menteng-Cikini)"
    elif name in CORRIDOR_B_WARDS and kota == "Jakarta Selatan":
        return "Corridor B (Tebet-Pasar Minggu)"
    elif name in CORRIDOR_C_WARDS and kota in {"Jakarta Pusat", "Jakarta Selatan"}:
        return "Corridor C (Manggarai-Sudirman)"
    return "Rest of Mainland Jakarta"

df["corridor"] = df.apply(assign_corridor_row, axis=1)

record_log("\n=== 3. STREET MORPHOLOGY & CORRIDOR TYPOLOGY RULES (FIXED EXACT WARDS) ===")
for m_type, grp in df.groupby("morphology", observed=False):
    record_log(
        f"Morphology '{m_type}': n = {len(grp)} cells ({100*len(grp)/len(df):.1f}%), "
        f"Routed_n = {int(grp['netdist_nearest_hub_m'].notna().sum())}, "
        f"Detour_Valid_n = {int(grp['detour_ratio_hub'].notna().sum())}, "
        f"Dasy_Pop = {grp['pop_exog_count'].sum():,.0f} ({100*grp['pop_exog_count'].sum()/df['pop_exog_count'].sum():.1f}%)"
    )

for c_type, grp in df.groupby("corridor", observed=False):
    kels = sorted(grp["kelurahan"].astype(str).unique())
    kotas = sorted(grp["kota"].astype(str).unique())
    record_log(
        f"Corridor '{c_type}': n = {len(grp)} cells (routed = {int(grp['netdist_nearest_hub_m'].notna().sum())}), "
        f"Dasy_Pop = {grp['pop_exog_count'].sum():,.0f}, Kota = {kotas}"
    )
    if c_type != "Rest of Mainland Jakarta":
        record_log(f"   Included Kelurahan ({len(kels)}): {', '.join(kels)}")

# ==============================================================================
# 5. Distributional Diagnostics (Logged for Manuscript Text)
# ==============================================================================
record_log("\n=== 4. DISTRIBUTIONAL DIAGNOSTICS BY WALKING DISTANCE BAND ===")
audit_vars = [
    "detour_ratio_hub", "mly_coverage_share", "mly_ped_per_100m_covered",
    "has_ped_feature", "swamp_per_100m_street", "informal_per_100m_street",
    "obesogenic_ratio", "gang_share", "arterial_share", "pop_exog_density_km2"
]
if "mapillary_per_100m_covered" in df.columns:
    audit_vars.insert(4, "mapillary_per_100m_covered")
if "dead_end_ratio" in df.columns:
    audit_vars.append("dead_end_ratio")

for var in audit_vars:
    if var not in df.columns:
        continue
    record_log(f"\nVariable: {var}")
    summary = df.groupby("distance_band", observed=False)[var].agg(
        n="count", mean="mean", std="std", median="median",
        q25=lambda x: np.nanpercentile(x.dropna(), 25) if len(x.dropna()) > 0 else np.nan,
        q75=lambda x: np.nanpercentile(x.dropna(), 75) if len(x.dropna()) > 0 else np.nan,
        iqr=lambda x: (np.nanpercentile(x.dropna(), 75) - np.nanpercentile(x.dropna(), 25)) if len(x.dropna()) > 0 else np.nan,
        zero_pct=lambda x: 100.0 * (x.dropna() == 0).mean() if len(x.dropna()) > 0 else np.nan
    )
    record_log(summary.round(3).to_string())
    groups = [g[var].dropna().values for _, g in df.groupby("distance_band", observed=False) if len(g[var].dropna()) > 0]
    kw_h, kw_p = stats.kruskal(*groups)
    record_log(f"Kruskal-Wallis H = {kw_h:.3f}, p = {kw_p:.4e}")

record_log("\n=== 5. DISTRIBUTIONAL DIAGNOSTICS BY STREET MORPHOLOGY ===")
for var in audit_vars:
    if var not in df.columns:
        continue
    record_log(f"\nVariable: {var}")
    summary = df.groupby("morphology", observed=False)[var].agg(
        n="count", mean="mean", std="std", median="median",
        q25=lambda x: np.nanpercentile(x.dropna(), 25) if len(x.dropna()) > 0 else np.nan,
        q75=lambda x: np.nanpercentile(x.dropna(), 75) if len(x.dropna()) > 0 else np.nan,
        iqr=lambda x: (np.nanpercentile(x.dropna(), 75) - np.nanpercentile(x.dropna(), 25)) if len(x.dropna()) > 0 else np.nan,
        zero_pct=lambda x: 100.0 * (x.dropna() == 0).mean() if len(x.dropna()) > 0 else np.nan
    )
    record_log(summary.round(3).to_string())
    groups = [g[var].dropna().values for _, g in df.groupby("morphology", observed=False) if len(g[var].dropna()) > 0]
    kw_h, kw_p = stats.kruskal(*groups)
    record_log(f"Kruskal-Wallis H = {kw_h:.3f}, p = {kw_p:.4e}")

# ==============================================================================
# 6. Econometric Models:
#    - Models 1-4 estimated on Full Routed Sample (n=9,625) WITHOUT irrelevant
#      Mapillary coverage covariate (avoiding selection/proxy distortion).
#    - Model 5 (Pr(Pedestrian Feature > 0)) estimated on Photographed Sample
#      (n=8,256) WITH Mapillary coverage share control.
#    - Full suite of robustness checks logged in Section 6B & 6C.
# ==============================================================================
record_log("\n=== 6. ECONOMETRIC MODELS: FULL ROUTED SAMPLE, PHOTOGRAPHED SUBSAMPLE & ROBUSTNESS ===")

def fit_ols_clustered(data, y_col, x_cols, cluster_col="kelurahan"):
    """
    Fits OLS with Cameron-Gelbach-Miller (2011) cluster-robust standard errors
    clustered at the kelurahan level (with finite-sample adjustment G/(G-1) * (N-1)/(N-K)).
    """
    sub = data[[y_col, cluster_col] + x_cols].dropna().copy()
    y = sub[y_col].values
    X_raw = sub[x_cols].values
    X = np.column_stack([np.ones(len(sub)), X_raw])
    clusters = sub[cluster_col].astype(str).values
    unique_clusters, cluster_idx = np.unique(clusters, return_inverse=True)
    G = len(unique_clusters)
    n, k = X.shape

    inv_xx = np.linalg.inv(X.T @ X)
    beta = inv_xx @ (X.T @ y)
    resid = y - (X @ beta)

    score_by_row = X * resid[:, None]
    cluster_scores = np.zeros((G, k))
    np.add.at(cluster_scores, cluster_idx, score_by_row)

    meat = cluster_scores.T @ cluster_scores
    dof_scale = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    cov_cl = dof_scale * (inv_xx @ meat @ inv_xx)
    se = np.sqrt(np.diag(cov_cl))
    t_stat = beta / se
    p_val = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df=G - 1))

    tss = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - (np.sum(resid ** 2) / tss)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    names = ["Intercept"] + x_cols
    return {
        "n": n,
        "clusters": G,
        "r2": r2,
        "adj_r2": adj_r2,
        "params": dict(zip(names, zip(beta, se, t_stat, p_val)))
    }

def prepare_reg_frame(frame_in):
    f = frame_in.copy()
    f["log_netdist"] = np.log1p(f["netdist_nearest_hub_m"])
    f["log_pop_dens_exog"] = np.log(np.maximum(f["pop_exog_density_km2"], 1.0))
    f["log_street_len"] = np.log(np.maximum(f["street_length_m"], 1.0))
    f["mly_coverage_share"] = f["mly_coverage_share"].fillna(0.0).clip(0.0, 1.0)

    mean_ld = f["log_netdist"].mean()
    mean_as = f["arterial_share"].mean()
    f["log_netdist_c"] = f["log_netdist"] - mean_ld
    f["arterial_share_c"] = f["arterial_share"] - mean_as
    f["interaction_dist_art_c"] = f["log_netdist_c"] * f["arterial_share_c"]

    f["has_swamp"] = (f["swamp_per_100m_street"] > 0).astype(float)
    f["log_pos_swamp"] = np.where(f["swamp_per_100m_street"] > 0, np.log(f["swamp_per_100m_street"]), np.nan)
    f["has_ped_feature"] = np.where(
        f["mly_ped_per_100m_covered"].notna(),
        (f["mly_ped_per_100m_covered"] > 0).astype(float),
        np.nan
    )

    kota_d = pd.get_dummies(f["kota"], prefix="kota", drop_first=True, dtype=float)
    fe_c = list(kota_d.columns)
    f = pd.concat([f, kota_d], axis=1)
    return f, fe_c, mean_ld, mean_as

routed_reg, fe_cols_routed, m_ld_r, m_as_r = prepare_reg_frame(routed_df)
photo_reg, fe_cols_photo, m_ld_p, m_as_p = prepare_reg_frame(photo_df)

record_log(f"Full Routed Sample (n={len(routed_reg)}): mean(log_netdist)={m_ld_r:.4f}, mean(arterial_share)={m_as_r:.4f}")
record_log(f"Photographed Subsample (n={len(photo_reg)}): mean(log_netdist)={m_ld_p:.4f}, mean(arterial_share)={m_as_p:.4f}")

# Primary Regressor List for Models 1-4 (Full Routed Sample, NO Mapillary coverage share)
x_routed_nomly = [
    "log_netdist_c", "arterial_share_c", "interaction_dist_art_c",
    "gang_share", "log_pop_dens_exog"
] + fe_cols_routed

# Primary Regressor List for Model 5 (Photographed Sample, WITH Mapillary coverage share)
x_photo_withmly = [
    "log_netdist_c", "arterial_share_c", "interaction_dist_art_c",
    "gang_share", "log_pop_dens_exog", "mly_coverage_share"
] + fe_cols_photo

# Estimate Primary Models for Table 2 (tab_02_econometric_models.tex)
m1_routed = fit_ols_clustered(routed_reg, "has_swamp", x_routed_nomly)
m2_routed = fit_ols_clustered(routed_reg[routed_reg["has_swamp"] == 1], "log_pos_swamp", x_routed_nomly)
m3_routed = fit_ols_clustered(routed_reg, "obesogenic_ratio", x_routed_nomly)
m4_routed = fit_ols_clustered(routed_reg, "detour_ratio_hub", x_routed_nomly)
m5_ped_bin = fit_ols_clustered(photo_reg, "has_ped_feature", x_photo_withmly)

record_log("\n--- 6A. PRIMARY TABLE 2 MODELS (M1-M4 Full Routed Sample without Mapillary Control; M5 Binary Pedestrian Feature Presence on Photographed Sample) ---")
for title, res in [
    ("M1_Primary (Extensive LPM: Pr(Outlet > 0), All Routed Cells, No Mly Control)", m1_routed),
    ("M2_Primary (Intensive OLS: log(Outlet Density), Outlet > 0, No Mly Control)", m2_routed),
    ("M3_Primary (Relative Swamp Ratio R_i, Any Food POI > 0, No Mly Control)", m3_routed),
    ("M4_Primary (Walking Detour Ratio D_i, All Routed Cells, No Mly Control)", m4_routed),
    ("M5_Primary (Binary Pedestrian Feature Presence Pr(F_i > 0), Photographed Cells)", m5_ped_bin),
]:
    record_log(f"\n{title}\n  n = {res['n']}, Clusters G = {res['clusters']}, R2 = {res['r2']:.4f}, Adj_R2 = {res['adj_r2']:.4f}")
    for p_name, (b, s, t, p) in res["params"].items():
        record_log(f"  {p_name:24s}: beta = {b:+.4f}, se = {s:.4f}, t = {t:+.2f}, p = {p:.3e}")

# --- 6B. ROBUSTNESS CHECKS: PHOTOGRAPHED SUBSAMPLE & CONTINUOUS PEDESTRIAN DENSITY ---
m1_photo = fit_ols_clustered(photo_reg, "has_swamp", x_photo_withmly)
m2_photo = fit_ols_clustered(photo_reg[photo_reg["has_swamp"] == 1], "log_pos_swamp", x_photo_withmly)
m3_photo = fit_ols_clustered(photo_reg, "obesogenic_ratio", x_photo_withmly)
m4_photo = fit_ols_clustered(photo_reg, "detour_ratio_hub", x_photo_withmly)
m5_ped_cont = fit_ols_clustered(photo_reg, "mly_ped_per_100m_covered", x_photo_withmly)

record_log("\n--- 6B. AUXILIARY COMPARISON: PHOTOGRAPHED SUBSAMPLE MODELS (WITH MAPILLARY COVERAGE CONTROL) ---")
for title, res in [
    ("M1_Photo (Extensive LPM: Pr(Outlet > 0), Photographed Cells)", m1_photo),
    ("M2_Photo (Intensive OLS: log(Outlet Density), Photographed Outlet > 0)", m2_photo),
    ("M3_Photo (Relative Swamp Ratio R_i, Photographed Food POI > 0)", m3_photo),
    ("M4_Photo (Walking Detour Ratio D_i, Photographed Cells)", m4_photo),
    ("M5_Ped_Continuous (Pedestrian Feature Density S_i, Photographed Cells)", m5_ped_cont),
]:
    record_log(f"\n{title}\n  n = {res['n']}, Clusters G = {res['clusters']}, R2 = {res['r2']:.4f}, Adj_R2 = {res['adj_r2']:.4f}")
    for p_name, (b, s, t, p) in res["params"].items():
        if not p_name.startswith("kota_"):
            record_log(f"  {p_name:24s}: beta = {b:+.4f}, se = {s:.4f}, t = {t:+.2f}, p = {p:.3e}")

# --- 6C. ROBUSTNESS CHECKS: DENOMINATOR CUTOFFS (T_i >= 3, >= 5), STREET LENGTH, HIGH COVERAGE ---
record_log("\n--- 6C. ROBUSTNESS CHECKS (Denominator Cutoffs T_i>=3, T_i>=5; Street Length Control; Coverage>=0.25) ---")
if "total_food_pois" in routed_reg.columns:
    m3_t3 = fit_ols_clustered(routed_reg[routed_reg["total_food_pois"] >= 3], "obesogenic_ratio", x_routed_nomly)
    m3_t5 = fit_ols_clustered(routed_reg[routed_reg["total_food_pois"] >= 5], "obesogenic_ratio", x_routed_nomly)
    for title, res in [
        ("M3_Robust_T>=3 (Relative Swamp Ratio R_i in cells with >= 3 Food POIs, No Mly Control)", m3_t3),
        ("M3_Robust_T>=5 (Relative Swamp Ratio R_i in cells with >= 5 Food POIs, No Mly Control)", m3_t5),
    ]:
        record_log(f"\n{title}\n  n = {res['n']}, Clusters G = {res['clusters']}, R2 = {res['r2']:.4f}, Adj_R2 = {res['adj_r2']:.4f}")
        for p_name, (b, s, t, p) in res["params"].items():
            if not p_name.startswith("kota_"):
                record_log(f"  {p_name:24s}: beta = {b:+.4f}, se = {s:.4f}, t = {t:+.2f}, p = {p:.3e}")

x_with_len = [
    "log_netdist_c", "arterial_share_c", "interaction_dist_art_c",
    "gang_share", "log_pop_dens_exog", "log_street_len"
] + fe_cols_routed
m2_len_ctrl = fit_ols_clustered(routed_reg[routed_reg["has_swamp"] == 1], "log_pos_swamp", x_with_len)
record_log(f"\nM2_Robust_StreetLen (log(Outlet Density) controlling for log(Street Length))\n  n = {m2_len_ctrl['n']}, R2 = {m2_len_ctrl['r2']:.4f}")
for p_name, (b, s, t, p) in m2_len_ctrl["params"].items():
    if not p_name.startswith("kota_"):
        record_log(f"  {p_name:24s}: beta = {b:+.4f}, se = {s:.4f}, t = {t:+.2f}, p = {p:.3e}")

photo_cov25 = photo_reg[photo_reg["mly_coverage_share"] >= 0.25].copy()
m5_cov25_bin = fit_ols_clustered(photo_cov25, "has_ped_feature", x_photo_withmly)
m5_cov25_cont = fit_ols_clustered(photo_cov25, "mly_ped_per_100m_covered", x_photo_withmly)
for title, res in [
    ("M5_Robust_Cov>=25_Binary (Pr(Ped Feature > 0) where Coverage >= 0.25)", m5_cov25_bin),
    ("M5_Robust_Cov>=25_Continuous (Ped Density S_i where Coverage >= 0.25)", m5_cov25_cont),
]:
    record_log(f"\n{title}\n  n = {res['n']}, Clusters G = {res['clusters']}, R2 = {res['r2']:.4f}, Adj_R2 = {res['adj_r2']:.4f}")
    for p_name, (b, s, t, p) in res["params"].items():
        if not p_name.startswith("kota_"):
            record_log(f"  {p_name:24s}: beta = {b:+.4f}, se = {s:.4f}, t = {t:+.2f}, p = {p:.3e}")

# ==============================================================================
# 7. Case-Study Corridor Summaries & Multi-Scale MAUP Diagnostics
# ==============================================================================
record_log("\n=== 7. CASE-STUDY CORRIDOR SUMMARY (TABLE 3 DATA) ===")
corridor_table_df = df.groupby(["corridor", "distance_band"], observed=False).agg(
    cells=("grid_id", "count"),
    pop_sum=("pop_exog_count", "sum"),
    detour_med=("detour_ratio_hub", "median"),
    detour_iqr=("detour_ratio_hub", lambda x: np.nanpercentile(x.dropna(), 75) - np.nanpercentile(x.dropna(), 25) if len(x.dropna()) > 0 else np.nan),
    ped_mean=("mly_ped_per_100m_covered", "mean"),
    ped_pos_pct=("mly_ped_per_100m_covered", lambda x: 100.0 * (x.dropna() > 0).mean() if len(x.dropna()) > 0 else np.nan),
    swamp_mean=("swamp_per_100m_street", "mean"),
    swamp_med=("swamp_per_100m_street", "median"),
    obeso_mean=("obesogenic_ratio", "mean"),
    informal_mean=("informal_per_100m_street", "mean"),
    gang_mean=("gang_share", "mean"),
    art_mean=("arterial_share", "mean")
).reset_index()
record_log(corridor_table_df.round(3).to_string(index=False))
record_log("800 m population reachability by corridor (all populated street cells in each area):")
for corridor, cells in df.groupby("corridor"):
    population = cells["pop_exog_count"]
    euclidean_share = 100 * population[cells["dist_nearest_hub_m"] <= 800].sum() / population.sum()
    network_share = 100 * population[cells["netdist_nearest_hub_m"] <= 800].sum() / population.sum()
    record_log(f"  {corridor}: Euclidean={euclidean_share:.1f}%, network={network_share:.1f}%")

record_log("\n=== 8. MULTI-SCALE MAUP DIAGNOSTICS (100m, 250m, 500m) & SPEARMAN RHO ===")
maup_records = []
for scale_label, g_data in [("100m", grid_100), ("250m", grid_250), ("500m", grid_500)]:
    sub_g = g_data[(g_data["in_frame"] == True) & (g_data["street_length_m"] > 0)].copy()
    tot_p = sub_g["pop_exog_count"].sum()
    pop_euc_800 = 100.0 * sub_g.loc[sub_g["dist_nearest_hub_m"] <= 800, "pop_exog_count"].sum() / tot_p
    pop_net_800 = 100.0 * sub_g.loc[sub_g["netdist_nearest_hub_m"] <= 800, "pop_exog_count"].sum() / tot_p
    r_sa, _ = stats.spearmanr(sub_g["swamp_per_100m_street"], sub_g["arterial_share"], nan_policy="omit")
    r_sd, _ = stats.spearmanr(sub_g["swamp_per_100m_street"], sub_g["netdist_nearest_hub_m"], nan_policy="omit")
    r_pa, _ = stats.spearmanr(sub_g["has_ped_feature"], sub_g["arterial_share"], nan_policy="omit")
    maup_records.append({
        "Scale": scale_label,
        "Cells": len(sub_g),
        "Med_Detour": sub_g["detour_ratio_hub"].median(),
        "Detour_IQR": np.nanpercentile(sub_g["detour_ratio_hub"].dropna(), 75) - np.nanpercentile(sub_g["detour_ratio_hub"].dropna(), 25),
        "Pop_Euc800_Pct": pop_euc_800,
        "Pop_Net800_Pct": pop_net_800,
        "Zero_Swamp_Pct": 100.0 * (sub_g["swamp_per_100m_street"].fillna(0) == 0).mean(),
        "Rho_Swamp_Art": r_sa,
        "Rho_Swamp_Dist": r_sd,
        "Rho_Ped_Art": r_pa
    })
maup_summary_df = pd.DataFrame(maup_records)
record_log(maup_summary_df.round(3).to_string(index=False))

# ==============================================================================
# 8. Kelurahan-Level Aggregation & Quintile Classes for Figure 1(b)
# ==============================================================================
kel_dissolved = df.dissolve(by="kelurahan", aggfunc={
    "pop_exog_count": "sum",
    "detour_ratio_hub": "median",
    "swamp_per_100m_street": "mean",
    "obesogenic_ratio": "mean",
    "informal_per_100m_street": "mean",
    "mly_ped_per_100m_covered": "mean",
    "has_ped_feature": "mean",
    "arterial_share": "mean",
    "gang_share": "mean"
}).reset_index()

kota_dissolved = grid_250[grid_250["is_mainland"] == True].dissolve(by="kota").reset_index()

q_edges = np.quantile(kel_dissolved["swamp_per_100m_street"].dropna(), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
q_labels = [
    f"Q1 (Lowest): {q_edges[0]:.2f} - {q_edges[1]:.2f}",
    f"Q2 (Low): {q_edges[1]:.2f} - {q_edges[2]:.2f}",
    f"Q3 (Moderate): {q_edges[2]:.2f} - {q_edges[3]:.2f}",
    f"Q4 (High): {q_edges[3]:.2f} - {q_edges[4]:.2f}",
    f"Q5 (Highest): {q_edges[4]:.2f} - {q_edges[5]:.2f}"
]
kel_dissolved["swamp_q_bin"] = pd.qcut(
    kel_dissolved["swamp_per_100m_street"].rank(method="first"),
    q=5, labels=q_labels
)

record_log("\n=== 9. KELURAHAN-LEVEL AGGREGATED SUMMARY (MAINLAND WARDS) ===")
record_log(f"Dissolved Kelurahan polygons: {len(kel_dissolved)}")
record_log(f"Ward-Level Calorie-Dense Outlet Density Quintile Cutoffs: {[round(float(x), 3) for x in q_edges]}")
record_log(
    kel_dissolved[[
        "detour_ratio_hub", "swamp_per_100m_street",
        "obesogenic_ratio", "informal_per_100m_street", "has_ped_feature"
    ]].describe().round(3).to_string()
)

# ==============================================================================
# 9. Export Harmonized Publication-Ready LaTeX Tables (No Bold, Consistent Metrics)
# ==============================================================================

# Table 1: 9-column layout using Cells with Ped. Features > 0 (%)
tab1_data = df.groupby(["morphology", "distance_band"], observed=False).agg(
    cells=("grid_id", "count"),
    pop_pct=("pop_exog_count", lambda x: 100.0 * x.sum() / df["pop_exog_count"].sum()),
    detour_med=("detour_ratio_hub", "median"),
    detour_iqr=("detour_ratio_hub", lambda x: np.nanpercentile(x.dropna(), 75) - np.nanpercentile(x.dropna(), 25) if len(x.dropna()) > 0 else np.nan),
    ped_pos_pct=("has_ped_feature", lambda x: 100.0 * x.dropna().mean() if len(x.dropna()) > 0 else np.nan),
    swamp_mean=("swamp_per_100m_street", "mean"),
    obeso_mean=("obesogenic_ratio", "mean")
).reset_index()

n_routed_band_sum = int(tab1_data["cells"].sum())

tab1_tex = f"""\\begin{{table}}[htpb]
\\centering
\\caption{{Citywide Walking Detour Ratio, Street-Level Pedestrian Feature Presence, Calorie-Dense Outlet Density, and Relative Food Swamp Ratio by Street Morphology and Walking Network Distance (250m Grid, $n = {n_routed_band_sum:,}$ Routed Street Cells)}}
\\label{{tab:citywide_morphology_decay}}
\\begin{{adjustbox}}{{max width=\\textwidth}}
\\begin{{tabular}}{{llccccccc}}
\\toprule
Street Network & Walking Distance & Grid & Dasymetric & Median & Detour & Cells with & Mean Outlet & Mean Relative \\\\
Morphology & to Nearest Node & Cells & Population & Detour & Ratio & Ped. Features & Density & Swamp Ratio \\\\
Typology & Band & ($n$) & Share (\\%) & Ratio & IQR & $>0$ (\\%) & (outlets/100m) & ($M_i/T_i$) \\\\
\\midrule
"""
last_morph = ""
for _, r in tab1_data.iterrows():
    m_label = r["morphology"] if r["morphology"] != last_morph else ""
    last_morph = r["morphology"]
    b_tex = tex_band_map.get(str(r["distance_band"]), str(r["distance_band"]))
    tab1_tex += (
        f"{m_label} & {b_tex} & {int(r['cells'])} & {r['pop_pct']:.1f} & "
        f"{r['detour_med']:.2f} & {r['detour_iqr']:.2f} & {r['ped_pos_pct']:.1f} & "
        f"{r['swamp_mean']:.2f} & {r['obeso_mean']:.2f} \\\\\n"
    )
tab1_tex += f"""\\bottomrule
\\multicolumn{{9}}{{l}}{{\\footnotesize Note: Population shares use all {n_street_cells:,} populated street cells. Feature percentages use photographed cells.}} \\\\
\\multicolumn{{9}}{{l}}{{\\footnotesize Mean $R_i$ uses cells with $T_i>0$. Detour statistics use cells with a valid $D_i$.}} \\\\
\\multicolumn{{9}}{{l}}{{\\footnotesize Arterial Commercial Core: $A_i\\ge 0.25$. Dense Kampung Alley: $A_i<0.25$ and $G_i\\ge 0.50$. Mixed Residential: remaining cells.}} \\\\
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}
"""
with open(TABLES_DIR / "tab_01_citywide_morphology_decay.tex", "w", encoding="utf-8") as f:
    f.write(tab1_tex)

# Table 2: Econometric Models (M1-M4 on Full Routed Sample without Mapillary Control, M5 on Photographed Sample with Coverage Control)
def fmt_coef(model_res, param_name):
    if param_name not in model_res["params"]:
        return "--"
    b, s, _, p = model_res["params"][param_name]
    stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    return f"${b:+.3f}${stars} ({s:.3f})"

reg_rows = [
    ("Log Walking Network Distance (centered)", "log_netdist_c"),
    ("Arterial Street Share (centered)", "arterial_share_c"),
    ("Log Distance $\\times$ Arterial Share (centered)", "interaction_dist_art_c"),
    ("Kampung Alley Share (\\textit{gang})", "gang_share"),
    ("Log Dasymetric Population Density", "log_pop_dens_exog"),
    ("Mapillary Coverage Share", "mly_coverage_share"),
    ("Intercept", "Intercept")
]

tab2_tex = r"""\begin{table}[htpb]
\centering
\caption{Two-Part Hurdle and Spatial Fixed-Effects Regression Models of Calorie-Dense Outlet Density, Relative Food Swamp Ratio, and Last-Mile Built Environment (250m Grid)}
\label{tab:econometric_models}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lccccc}
\toprule
 & Model 1 & Model 2 & Model 3 & Model 4 & Model 5 \\
Explanatory Variables & $\Pr(Y_i>0)$ & $\ln(Y_i)$ & Relative Food Swamp & Walking Detour & $\Pr(F_i>0)$ \\
(Kelurahan-Clustered SEs) & Hurdle Stage 1 & Hurdle Stage 2 & Ratio ($R_i$) & Ratio ($D_i$) & Ped. Feature Presence \\
 & (Valid Detour Ratio) & ($Y_i>0$ Only) & (Cells with $T_i>0$) & (Valid Detour Ratio) & (Photographed, Valid Detour) \\
\midrule
"""
for label, key in reg_rows:
    tab2_tex += (
        f"{label} & {fmt_coef(m1_routed, key)} & {fmt_coef(m2_routed, key)} & "
        f"{fmt_coef(m3_routed, key)} & {fmt_coef(m4_routed, key)} & {fmt_coef(m5_ped_bin, key)} \\\\\n"
    )

tab2_tex += r"""\midrule
Municipality (\textit{Kota}) Fixed Effects & Yes & Yes & Yes & Yes & Yes \\
"""
tab2_tex += f"Kelurahan Clusters ($G$) & {m1_routed['clusters']} & {m2_routed['clusters']} & {m3_routed['clusters']} & {m4_routed['clusters']} & {m5_ped_bin['clusters']} \\\\\n"
tab2_tex += f"Grid Cell Observations ($n$) & {m1_routed['n']} & {m2_routed['n']} & {m3_routed['n']} & {m4_routed['n']} & {m5_ped_bin['n']} \\\\\n"
tab2_tex += f"$R^2$ & {m1_routed['r2']:.3f} & {m2_routed['r2']:.3f} & {m3_routed['r2']:.3f} & {m4_routed['r2']:.3f} & {m5_ped_bin['r2']:.3f} \\\\\n"
tab2_tex += f"Adjusted $R^2$ & {m1_routed['adj_r2']:.3f} & {m2_routed['adj_r2']:.3f} & {m3_routed['adj_r2']:.3f} & {m4_routed['adj_r2']:.3f} & {m5_ped_bin['adj_r2']:.3f} \\\\\n"
tab2_tex += r"""\bottomrule
\multicolumn{6}{l}{\footnotesize Note: Log distance and arterial share are centered in the full routed frame (Models 1--4) or the photographed frame (Model 5).} \\
\multicolumn{6}{l}{\footnotesize Ward-clustered standard errors are in parentheses. * $p<0.05$, ** $p<0.01$, *** $p<0.001$.} \\
\multicolumn{6}{l}{\footnotesize Population density uses BPS-WorldPop counts per km$^2$ of land (Eq.~\eqref{eq:dasymetric}).} \\
\end{tabular}
\end{adjustbox}
\end{table}
"""
with open(TABLES_DIR / "tab_02_econometric_models.tex", "w", encoding="utf-8") as f:
    f.write(tab2_tex)

# Table 3: 9-column Case-Study Corridor Comparison with Complete 9-Ward Footnote
tab3_tex = r"""\begin{table}[htpb]
\centering
\caption{Walking Detour Ratio, Pedestrian Feature Presence, Calorie-Dense Outlet Density, and Relative Swamp Ratio across Case-Study Commuter Corridors vs. Rest of Mainland Jakarta}
\label{tab:corridor_archetypes}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llccccccc}
\toprule
Case-Study Corridor & Walking & Grid & Dasymetric & Median & Detour & Cells with & Mean Outlet & Mean Relative \\
and Transit & Distance & Cells & Population & Detour & Ratio & Ped. Features & Density & Swamp Ratio \\
Station Zone & Band & ($n$) & (1,000s) & Ratio & IQR & $>0$ (\%) & (outlets/100m) & ($M_i/T_i$) \\
\midrule
"""
last_corr = ""
for _, r in corridor_table_df.iterrows():
    c_label = r["corridor"] if r["corridor"] != last_corr else ""
    last_corr = r["corridor"]
    b_tex = tex_band_map.get(str(r["distance_band"]), str(r["distance_band"]))
    tab3_tex += (
        f"{c_label} & {b_tex} & {int(r['cells'])} & {r['pop_sum']/1000.0:.1f} & "
        f"{r['detour_med']:.2f} & {r['detour_iqr']:.2f} & "
        f"{r['ped_pos_pct']:.1f} & {r['swamp_mean']:.2f} & {r['obeso_mean']:.2f} \\\\\n"
    )
tab3_tex += r"""\bottomrule
\multicolumn{9}{l}{\footnotesize Note: Feature percentages use photographed cells. Mean $R_i$ uses cells with $T_i>0$.} \\
\multicolumn{9}{l}{\footnotesize Corridor A (7 wards): Menteng, Cikini, Pegangsaan, Gondangdia, Kebon Sirih, Menteng Atas, Menteng Dalam; Corridor B (8 wards):} \\
\multicolumn{9}{l}{\footnotesize Tebet Barat/Timur, Pasar Minggu, Kalibata, Duren Tiga, Pejaten Barat/Timur, Jati Padang; Corridor C (9 wards): Manggarai, Manggarai} \\
\multicolumn{9}{l}{\footnotesize Selatan, Pasar Manggis, Setiabudi, Karet, Karet Kuningan, Karet Semanggi, Karet Tengsin, and Bendungan Hilir. Detour statistics use cells with a valid $D_i$.} \\
\end{tabular}
\end{adjustbox}
\end{table}
"""
with open(TABLES_DIR / "tab_03_corridor_archetypes.tex", "w", encoding="utf-8") as f:
    f.write(tab3_tex)

# Table 4: Grid-resolution sensitivity
tab4_tex = r"""\begin{table}[htpb]
\centering
\caption{Modifiable Areal Unit Problem (MAUP) Spatial Scale Sensitivity Diagnostics across 100m, 250m, and 500m Grids}
\label{tab:maup_diagnostics}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lcccccc}
\toprule
Grid & Populated & Median & Detour & Population $\le 800$m & Population $\le 800$m & Zero Calorie-Dense \\
Resolution & Street Cells & Detour & Ratio & Euclidean & Walking Network & Outlet Cells \\
Scale & ($n$) & Ratio & IQR & Distance (\%) & Distance (\%) & (\%) \\
\midrule
"""
for _, r in maup_summary_df.iterrows():
    tab4_tex += (
        f"{r['Scale']} & {int(r['Cells'])} & {r['Med_Detour']:.2f} & {r['Detour_IQR']:.2f} & "
        f"{r['Pop_Euc800_Pct']:.1f} & {r['Pop_Net800_Pct']:.1f} & {r['Zero_Swamp_Pct']:.1f} \\\\\n"
    )
tab4_tex += r"""\bottomrule
\multicolumn{7}{l}{\footnotesize Note: Diagnostics evaluate the sensitivity of circuity, reachability and outlet presence across spatial grid resolutions.} \\
\multicolumn{7}{l}{\footnotesize Population shares use BPS-WorldPop dasymetric counts (Eq.~\eqref{eq:dasymetric}).} \\
\end{tabular}
\end{adjustbox}
\end{table}
"""
with open(TABLES_DIR / "tab_04_maup_diagnostics.tex", "w", encoding="utf-8") as f:
    f.write(tab4_tex)


# ==============================================================================
# 10. Render Harmonized 300 DPI Publication Figures
# ==============================================================================
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 12

if isinstance(df, gpd.GeoDataFrame) and "geometry" in df.columns:

    # --------------------------------------------------------------------------
    # FIGURE 1: Study Area, Transit Nodes, Contiguous Corridors, and Ward Quintiles
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.2))

    morph_palette = {
        "Arterial Commercial Core": "#d95f02",
        "Mixed Residential Street": "#e0e0e0",
        "Dense Kampung Alley": "#7570b3"
    }
    df["morph_color"] = df["morphology"].map(morph_palette).fillna("#e0e0e0")
    df.plot(color=df["morph_color"], ax=axes[0], linewidth=0, alpha=0.55)

    kota_dissolved.boundary.plot(ax=axes[0], color="#222222", linewidth=1.0, linestyle="--")
    for _, k_row in kota_dissolved.iterrows():
        pt = k_row.geometry.representative_point()
        k_short = str(k_row["kota"]).replace("Jakarta ", "")
        axes[0].text(
            pt.x, pt.y, k_short, fontsize=12, fontweight="bold", color="#111111",
            ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=0.5, alpha=0.95)
        )

    corridor_colors = {
        "Corridor A (Menteng-Cikini)": "#1b9e77",
        "Corridor B (Tebet-Pasar Minggu)": "#e7298a",
        "Corridor C (Manggarai-Sudirman)": "#005a32"
    }
    for c_name, c_col in corridor_colors.items():
        c_sub = df[df["corridor"] == c_name]
        if len(c_sub) > 0:
            c_poly = c_sub.dissolve()
            c_poly.plot(ax=axes[0], facecolor=c_col, edgecolor="black", linewidth=1.5, alpha=0.85)
            minx, miny, maxx, maxy = c_sub.total_bounds
            rect = mpatches.Rectangle((minx - 250, miny - 250), (maxx - minx) + 500, (maxy - miny) + 500,
                                      fill=False, edgecolor=c_col, linewidth=2.0)
            axes[0].add_patch(rect)

    if hubs_gdf is not None and len(hubs_gdf) > 0:
        hubs_gdf.plot(ax=axes[0], color="#ffff00", edgecolor="black", markersize=18, marker="^", zorder=5)

    legend_handles_a = [
        mpatches.Patch(facecolor="#d95f02", alpha=0.65, label="Arterial Commercial Core"),
        mpatches.Patch(facecolor="#7570b3", alpha=0.65, label="Dense Kampung Alley"),
        mpatches.Patch(facecolor="#e0e0e0", alpha=0.85, label="Mixed Residential Street"),
        mpatches.Patch(facecolor="#1b9e77", edgecolor="black", label="Corridor A: Menteng-Cikini"),
        mpatches.Patch(facecolor="#e7298a", edgecolor="black", label="Corridor B: Tebet-Pasar Minggu"),
        mpatches.Patch(facecolor="#005a32", edgecolor="black", label="Corridor C: Manggarai-Sudirman"),
        mlines.Line2D([], [], color="#ffff00", marker="^", markeredgecolor="black", linestyle="None", markersize=7, label="Transit node")
    ]
    axes[0].legend(handles=legend_handles_a, loc="lower left", fontsize=9.2, frameon=True, facecolor="white", framealpha=0.94)
    axes[0].set_title("(a) Study Area, Street Morphology, Transit Nodes, and Corridors", fontsize=13.5, pad=12)
    axes[0].set_axis_off()

    q_colors = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
    q_color_map = dict(zip(q_labels, q_colors))
    kel_dissolved["q_color"] = kel_dissolved["swamp_q_bin"].map(q_color_map).fillna("#eeeeee")

    kel_dissolved.plot(color=kel_dissolved["q_color"], edgecolor="#555555", linewidth=0.4, ax=axes[1])
    kota_dissolved.boundary.plot(ax=axes[1], color="black", linewidth=1.1)

    for _, k_row in kota_dissolved.iterrows():
        pt = k_row.geometry.representative_point()
        k_short = str(k_row["kota"]).replace("Jakarta ", "")
        axes[1].text(
            pt.x, pt.y, k_short, fontsize=12, fontweight="bold", color="#111111",
            ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=0.5, alpha=0.95)
        )

    if hubs_gdf is not None and len(hubs_gdf) > 0:
        hubs_gdf.plot(ax=axes[1], color="#00e5ff", edgecolor="black", markersize=18, marker="^", zorder=5)

    legend_handles_b = [
        mpatches.Patch(facecolor=c_hex, edgecolor="#444444", label=lbl)
        for lbl, c_hex in zip(q_labels, q_colors)
    ]
    legend_handles_b.append(
        mlines.Line2D([], [], color="#00e5ff", marker="^", markeredgecolor="black", linestyle="None", markersize=7, label="Transit node")
    )
    axes[1].legend(
        handles=legend_handles_b, loc="lower left", fontsize=9.2, frameon=True,
        facecolor="white", framealpha=0.94,
        title="Ward Mean Calorie-Dense Outlet Density\n(Quintiles, outlets/100m)", title_fontsize=10
    )
    axes[1].set_title("(b) Ward-Level Calorie-Dense Outlet Quintiles and Transit Nodes", fontsize=13.5, pad=12)
    axes[1].set_axis_off()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_01_macro_spatial_clean.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --------------------------------------------------------------------------
    # FIGURE 2: 1x3 Corridor Zoom-In Maps
    # --------------------------------------------------------------------------
    corridor_specs = [
        ("Corridor A (Menteng-Cikini)", "(a) Menteng–Cikini"),
        ("Corridor B (Tebet-Pasar Minggu)", "(b) Tebet–Pasar Minggu"),
        ("Corridor C (Manggarai-Sudirman)", "(c) Manggarai–Sudirman"),
    ]

    corridor_keys = [name for name, _ in corridor_specs]
    corridor_grids = [df[df["corridor"] == name] for name in corridor_keys]
    if any(cells.empty for cells in corridor_grids):
        raise ValueError("Figure 2 requires cells in each of the three study corridors.")

    pad = 450
    bounds = np.array([cells.total_bounds for cells in corridor_grids])
    bounds += [-pad, -pad, pad, pad]
    dx = bounds[:, 2] - bounds[:, 0]
    dy_max = (bounds[:, 3] - bounds[:, 1]).max()
    y_mid = bounds[:, [1, 3]].mean(axis=1)
    bounds[:, 1] = y_mid - dy_max / 2
    bounds[:, 3] = y_mid + dy_max / 2

    # Size the page around the common map scale plus space for titles and legends.
    fig_width = 14.5
    left, right, gap = 0.018, 0.982, 0.12
    map_width = fig_width * (right - left) / (1 + 2 * gap / 3)
    map_height = map_width * dy_max / dx.sum()
    fig_height = map_height + 1.7
    fig, axes = plt.subplots(
        1, 3, figsize=(fig_width, fig_height),
        gridspec_kw={"width_ratios": dx},
    )
    fig.subplots_adjust(
        left=left, right=right, wspace=gap,
        bottom=1.3 / fig_height, top=1 - 0.4 / fig_height,
    )

    corridor_density = df.loc[
        df["corridor"].isin(corridor_keys), "swamp_per_100m_street"
    ].dropna()
    if corridor_density.empty:
        raise ValueError("Figure 2 requires outlet densities in the case-study corridors.")
    vmax = float(corridor_density.quantile(0.99))
    if vmax <= 0:
        vmax = float(corridor_density.max()) or 1.0
    norm = colors.Normalize(vmin=0, vmax=vmax)
    cmap = plt.get_cmap("magma_r")
    extend = "max" if corridor_density.max() > vmax else "neither"
    record_log(f"Figure 2 shared outlet density scale: vmin=0, vmax={vmax:.6f} outlets/100m")

    grid_x, grid_y = grid_250.total_bounds[:2]
    for ax, (_, title), sub_gdf, box in zip(axes, corridor_specs, corridor_grids, bounds):
        minx, miny, maxx, maxy = box
        # Continue the grid lattice across the full viewport. Only observed
        # street cells receive the darker grey contextual fill.
        ax.add_patch(mpatches.Rectangle(
            (minx, miny), maxx - minx, maxy - miny, facecolor="#fafafa", linewidth=0,
        ))
        x_edges = np.arange(grid_x + 250 * np.ceil((minx - grid_x) / 250), maxx, 250)
        y_edges = np.arange(grid_y + 250 * np.ceil((miny - grid_y) / 250), maxy, 250)
        ax.vlines(x_edges, miny, maxy, colors="#e7e7e7", linewidth=0.35, zorder=1)
        ax.hlines(y_edges, minx, maxx, colors="#e7e7e7", linewidth=0.35, zorder=1)

        ctx_gdf = df.cx[minx:maxx, miny:maxy]
        ctx_gdf.plot(ax=ax, color="#ededed", edgecolor="#d0d0d0", linewidth=0.35, zorder=2)
        sub_gdf.plot(
            column="swamp_per_100m_street", cmap=cmap, norm=norm, ax=ax,
            edgecolor="#444444", linewidth=0.4, zorder=3,
        )

        walk800 = sub_gdf[sub_gdf["netdist_nearest_hub_m"] <= 800]
        if not walk800.empty:
            walk800.dissolve().boundary.plot(ax=ax, color="#00d5ff", linewidth=1.8, zorder=4)

        hubs_in_box = hubs_gdf.cx[minx:maxx, miny:maxy]
        if not hubs_in_box.empty:
            hubs_in_box.plot(
                ax=ax, color="#00ff66", edgecolor="black", markersize=20, marker="^", zorder=6,
            )

        # The top and bottom padding strips are outside the corridor cells.
        # Prefer the corner with the fewest nearby transit markers.
        bar_width, bar_height = 1280, 335
        corners = [
            (x, y)
            for y in (miny + 65, maxy - 65 - bar_height)
            for x in (minx + 100, maxx - 100 - bar_width)
        ]
        bar_x, bar_y = min(corners, key=lambda xy: len(hubs_in_box.cx[
            xy[0] - 80:xy[0] + bar_width + 80, xy[1] - 80:xy[1] + bar_height + 80
        ]))
        ax.add_patch(mpatches.Rectangle(
            (bar_x, bar_y), bar_width, bar_height, facecolor="white",
            edgecolor="#555555", linewidth=0.45, zorder=7,
        ))
        start = bar_x + (bar_width - 1000) / 2
        end = start + 1000
        line_y = bar_y + 90
        ax.hlines(line_y, start, end, colors="#202020", linewidth=1.6, zorder=8)
        ax.vlines([start, end], line_y - 33, line_y + 33, colors="#202020", linewidth=1.15, zorder=8)
        ax.text((start + end) / 2, bar_y + 224, "1 km",
                ha="center", va="center", fontsize=8.5, zorder=8)

        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11.5, pad=8)
        ax.set_axis_off()

    fig.legend(
        handles=[
            mpatches.Patch(
                facecolor="none", edgecolor="#00d5ff", linewidth=1.8,
                label="Cells within an 800 m walk of transit",
            ),
            mlines.Line2D(
                [], [], color="#00ff66", marker="^", markeredgecolor="black",
                linestyle="None", markersize=6.5, label="Transit node",
            ),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.04 / fig_height),
        ncols=2, frameon=False, fontsize=10,
    )
    colorbar_ax = fig.add_axes([0.20, 0.88 / fig_height, 0.60, 0.14 / fig_height])
    fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap), cax=colorbar_ax,
        orientation="horizontal", extend=extend,
        label="Calorie-dense outlet density (outlets per 100 m of street)",
    )
    fig.canvas.draw()
    cell_sizes_in = np.array([
        (ax.transData.transform((250, 250)) - ax.transData.transform((0, 0))) / fig.dpi
        for ax in axes
    ])
    if not np.allclose(cell_sizes_in, cell_sizes_in[0, 0], rtol=1e-9, atol=1e-9):
        raise RuntimeError("Figure 2 panels do not have a common geographic scale.")
    record_log(
        f"Figure 2 geographic scale: {250 / cell_sizes_in[0, 0]:.3f} m/in, "
        f"250 m cell sides {300 * cell_sizes_in[0, 0]:.3f} px at 300 dpi"
    )
    fig.savefig(FIGURES_DIR / "fig_02_corridor_zoom_maps.png", dpi=300)
    plt.close(fig)

# ------------------------------------------------------------------------------
# FIGURE 3: 1x2 De-Cluttered Gradients
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))
sns.set_theme(style="whitegrid", font_scale=1.1)

sns.boxplot(
    data=df, x="distance_band", y="detour_ratio_hub",
    hue="morphology", showfliers=False, ax=axes[0], palette="muted"
)
axes[0].axhline(1.5, color="#d62728", linestyle="--", linewidth=1.5)
axes[0].set_title("(a) Walking Detour Ratio by Distance Band and Morphology", fontsize=13, pad=12)
axes[0].set_xlabel("Walking Network Distance to Nearest Transit Node", fontsize=11.5)
axes[0].set_ylabel("Walking Detour Ratio (Network / Euclidean)", fontsize=11.5)
axes[0].legend(title="Street Morphology Typology", fontsize=10, title_fontsize=10.5, loc="upper right")

corr_only = df[df["corridor"] != "Rest of Mainland Jakarta"]
corridor_order = [
    "Corridor A (Menteng-Cikini)",
    "Corridor B (Tebet-Pasar Minggu)",
    "Corridor C (Manggarai-Sudirman)",
]
sns.pointplot(
    data=corr_only, x="distance_band", y="swamp_per_100m_street",
    hue="corridor", hue_order=corridor_order, estimator=np.mean, errorbar=None,
    dodge=0.1, markers=["o", "s", "D"], ax=axes[1], palette="Set2"
)
axes[1].set_title("(b) Mean Calorie-Dense Outlet Density across Corridors", fontsize=13, pad=12)
axes[1].set_xlabel("Walking Network Distance to Nearest Transit Node", fontsize=11.5)
axes[1].set_ylabel("Calorie-Dense Outlet Density (outlets/100m)", fontsize=11.5)
axes[1].legend(title="Case-Study Commuter Corridor", fontsize=10, title_fontsize=10.5, loc="upper right")
band_tick_labels = [r"$\leq 400$ m", "400–800 m", "800–1,500 m", "> 1,500 m"]
for ax in axes:
    ax.set_xticks(range(len(band_tick_labels)), band_tick_labels)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_03_multivariate_clean.png", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------------------
# FIGURE 4: 1x2 Reachability Curve (Dasymetric Pop) & Kampung Alley Gradient
#           (Harmonized with Proportion of Photographed Cells with Ped. Features)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))

thresholds = np.union1d(np.linspace(100, 3000, 60), [800])
total_pop = df["pop_exog_count"].sum()
euc_pop_share = [100.0 * df.loc[df["dist_nearest_hub_m"] <= d, "pop_exog_count"].sum() / total_pop for d in thresholds]
net_pop_share = [100.0 * df.loc[df["netdist_nearest_hub_m"] <= d, "pop_exog_count"].sum() / total_pop for d in thresholds]

axes[0].plot(thresholds, euc_pop_share, linestyle="--", linewidth=2.2, color="#1f77b4", label="Euclidean Straight-Line Distance")
axes[0].plot(thresholds, net_pop_share, linestyle="-", linewidth=2.6, color="#d62728", label="Walking Network Distance")
axes[0].axvline(800, color="black", linestyle=":", linewidth=1.3, label="800 m threshold")
axes[0].set_title("(a) Cumulative Population Reachable from Mass Transit Nodes", fontsize=13, pad=12)
axes[0].set_xlabel("Distance Threshold from Nearest Transit Node (meters)", fontsize=11.5)
axes[0].set_ylabel("Cumulative Share of DKI Jakarta Population (%)", fontsize=11.5)
axes[0].legend(fontsize=10.5, loc="lower right")

df["gang_quintile"] = pd.qcut(df["gang_share"].rank(method="first"), q=5, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"])
gq_stats = df.groupby("gang_quintile", observed=False).agg(
    swamp=("swamp_per_100m_street", "mean"),
    obeso=("obesogenic_ratio", "mean"),
    ped=("mly_ped_per_100m_covered", "mean"),
    ped_pos=("has_ped_feature", "mean")
).reset_index()

record_log("\n=== 10. KAMPUNG ALLEY QUINTILE SUMMARY (FIGURE 4B DATA) ===")
record_log(gq_stats.round(3).to_string(index=False))

x_pos = np.arange(len(gq_stats))
bar_w = 0.28
axes[1].bar(x_pos - bar_w, gq_stats["swamp"], width=bar_w, label="Calorie-Dense Outlets (outlets/100m)", color="#8c62aa")
axes[1].bar(x_pos, gq_stats["obeso"], width=bar_w, label="Relative food swamp ratio", color="#5ac8c8")
axes[1].bar(x_pos + bar_w, gq_stats["ped_pos"], width=bar_w, label="Pedestrian Feature Presence (share > 0)", color="#e69f00")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(gq_stats["gang_quintile"])
axes[1].set_title("(b) Built Environment and Food Exposure by Kampung Alley Quintile", fontsize=13, pad=12)
axes[1].set_xlabel("Kampung Alley Share Quintile", fontsize=11.5)
axes[1].set_ylabel("Mean Density or Proportion", fontsize=11.5)
axes[1].set_ylim(0, 0.46)
axes[1].legend(fontsize=10, loc="upper right")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fig_04_accessibility_and_kampung_gradient.png", dpi=300, bbox_inches="tight")
plt.close()

record_log("\n=== 11. ASSET GENERATION COMPLETE ===")
record_log("Tables exported: tab_01 to tab_04 in Results/Tables")
record_log("Figures exported: fig_01 to fig_04 in Results/Figures")
record_log(r"\end{verbatim}")
record_log(r"\end{document}")

log_filepath = RESULTS_DIR / "log.tex"
with open(log_filepath, "w", encoding="utf-8") as f:
    f.write("\n".join(log_buffer))
