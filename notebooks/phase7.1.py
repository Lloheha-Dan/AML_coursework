#%%
# Phase 7: Prediction maps, common vs rare comparison, hotspot map
#
# Inputs
#   data/clean_observations.csv          (lat, lon, taxon_id, name)
#   data/species_list.csv                (taxon_id, name, count, group)
#   phase3/results/all_models_final.csv  from Member 3 (species, fold, model, roc_auc, avg_prc, setting)
#   phase3/results/preds_rf.csv          from Member 3 (species, fold, model, lat, lon, y_true, score)
# Outputs
#   figures/07_species_probability_maps.png
#   figures/08_common_vs_rare.png
#   figures/09_hotspot_map.png
#   figures/10_rf_error_maps.png
#   results/grid_predictions.csv         (lat, lon, one column per species)
#   results/model_summary_by_species.csv
#   results/rf_pooled_scores.csv
#
#   phase2_3/spatial folds/spatial_folds_1:1.csv  from Member 2 (lat, lon, taxon_id, name,
#                                                  label, x, y, z, ..., fold_id)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import BallTree

SEED = 42
RATIO = 1                 # pseudo-absences per presence (main setting: 1:1)
GRID_STEP = 1.0           # degrees; 1.0 gives a 360 x 180 grid
MAX_DIST_KM = 500         # only map cells within this distance of any observation

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA, RESULTS, FIGS = ROOT / "data", ROOT / "results", ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)


def to_features(lat, lon):
    """Grid features in the same order as FEATURES (x, y, z on a unit sphere; lat/lon if listed)."""
    la, lo = np.radians(lat), np.radians(lon)
    cols = {"x": np.cos(la) * np.cos(lo), "y": np.cos(la) * np.sin(lo),
            "z": np.sin(la), "lat": lat, "lon": lon}
    return np.column_stack([cols[f] for f in FEATURES])


#%%
# 1. Load data
obs = pd.read_csv(DATA / "clean_observations.csv")
species = pd.read_csv(DATA / "species_list.csv")
print(f"{len(obs)} observations, {len(species)} species")

# Member 2's training table (presences + 1:1 pseudo-absences, with x, y, z and folds)
# Update this path if Member 2 renames the folder/file (e.g. to remove ":" and spaces).
train_table = pd.read_csv(ROOT / "phase2_3" / "spatial folds" / "spatial_folds_1:1.csv")
FEATURES = ["x", "y", "z"]   # same inputs as Member 3's Random Forest

# Random Forest settings: currently Member 3's untuned defaults.
# After tuning (Phase 6), put the final values here and rerun.
RF_PARAMS = dict(n_estimators=100, random_state=SEED, n_jobs=-1)
print("Training table:", train_table.shape)


def build_training_table(tid):
    """All rows of one species from Member 2's table (every fold: the map model uses all data)."""
    t = train_table[train_table["taxon_id"] == tid]
    return t[FEATURES].values, t["label"].values

#%%
# 2. World grid, restricted to land near the data
lats = np.arange(-90 + GRID_STEP / 2, 90, GRID_STEP)
lons = np.arange(-180 + GRID_STEP / 2, 180, GRID_STEP)
glon, glat = np.meshgrid(lons, lats)
grid = pd.DataFrame({"lat": glat.ravel(), "lon": glon.ravel()})

# Land mask if the package is allowed/installed, otherwise "near any observation"
try:
    from global_land_mask import globe
    grid = grid[globe.is_land(grid["lat"].values, grid["lon"].values)]
    print("Land mask: global_land_mask")
except ImportError:
    print("Land mask: global_land_mask not installed, using distance to observations only")

tree = BallTree(np.radians(obs[["lat", "lon"]].drop_duplicates().values), metric="haversine")
dist_km = tree.query(np.radians(grid[["lat", "lon"]].values), k=1)[0][:, 0] * 6371
grid = grid[dist_km <= MAX_DIST_KM].reset_index(drop=True)
print(f"Grid cells mapped: {len(grid)}")
X_grid = to_features(grid["lat"].values, grid["lon"].values)

#%%
# 3. Fit one model per species on ALL its data and predict the grid
# (Cross-validation was for evaluation; the final map uses every point.)
for _, row in species.iterrows():
    X, y = build_training_table(row["taxon_id"])
    if len(y) == 0:
        print(f"  {row['name']}: not in Member 2's table, skipped")
        continue
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X, y)
    grid[row["name"]] = model.predict_proba(X_grid)[:, 1]
    print(f"  {row['name']}: trained on {int(y.sum())} presences")

grid.to_csv(RESULTS / "grid_predictions.csv", index=False)


def plot_grid(ax, values, title, cmap="viridis", vmax=None):
    sc = ax.scatter(grid["lon"], grid["lat"], c=values, s=1.2, marker="s",
                    cmap=cmap, vmin=0, vmax=vmax, linewidths=0)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 80)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return sc


#%%
# 4. Probability map per species, with real presences on top
n = len(species)
ncols = 3
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.3 * nrows))
for ax, (_, row) in zip(axes.flat, species.iterrows()):
    sc = plot_grid(ax, grid[row["name"]], f"{row['name']} ({row['group']}, n={row['count']})", vmax=1)
    pres = obs[obs["taxon_id"] == row["taxon_id"]]
    ax.scatter(pres["lon"], pres["lat"], s=1, c="red", alpha=0.5)
for ax in axes.flat[n:]:
    ax.axis("off")
fig.colorbar(sc, ax=axes, shrink=0.5, label="Predicted probability of presence")
plt.savefig(FIGS / "07_species_probability_maps.png", dpi=200, bbox_inches="tight")
plt.show()

#%%
# 5. Common vs rare, from Member 3's per-fold results
# all_models_final.csv columns: species, fold, model, roc_auc, avg_prc, setting
M3 = ROOT / "phase3" / "results"
folds_res = pd.read_csv(M3 / "all_models_final.csv")
print("Settings:", folds_res["setting"].unique())
print("Models:", folds_res["model"].unique())

main = folds_res[folds_res["setting"] == "main"]
res = (main.groupby(["species", "model"])
           .agg(auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
                prauc_mean=("avg_prc", "mean"), folds_used=("fold", "nunique"))
           .reset_index()
           .merge(species[["name", "group", "count"]],
                  left_on="species", right_on="name", how="left"))
res.round(3).to_csv(RESULTS / "model_summary_by_species.csv", index=False)

print("\nMean AUC-ROC by model and group:")
print(res.pivot_table(index="model", columns="group", values="auc_mean").round(3))
print("\nFolds used per species:")
print(res.groupby("species")["folds_used"].max().sort_values())

fig, ax = plt.subplots(figsize=(8, 5))
for model_name, g in res.groupby("model"):
    ax.scatter(g["count"], g["auc_mean"], label=model_name, alpha=0.8)
ax.set_xscale("log")
ax.axhline(0.5, color="grey", ls="--", lw=1)
ax.set_xlabel("Presence records (log scale)")
ax.set_ylabel("Spatial-CV AUC-ROC (mean over folds)")
ax.set_title("Model performance vs amount of data per species")
ax.legend()
plt.savefig(FIGS / "08_common_vs_rare.png", dpi=200, bbox_inches="tight")
plt.show()

#%%
# 5b. Error analysis from Random Forest out-of-fold predictions
# preds_rf.csv columns: species, fold, model, lat, lon, y_true, score
from sklearn.metrics import average_precision_score, roc_auc_score

preds = pd.read_csv(M3 / "preds_rf.csv")

# Pooled AUC: one score per species from all folds together. Works even for
# species whose presences fall in only one or two folds.
pooled = (preds.groupby("species")
               .apply(lambda g: pd.Series({
                   "pooled_auc": roc_auc_score(g["y_true"], g["score"]),
                   "pooled_prauc": average_precision_score(g["y_true"], g["score"]),
                   "n_presences": int(g["y_true"].sum())}),
                      include_groups=False)
               .sort_values("pooled_auc"))
print("\nRandom Forest, pooled out-of-fold scores:")
print(pooled.round(3))
pooled.round(3).to_csv(RESULTS / "rf_pooled_scores.csv")

# Where does it go wrong? Missed presences and confident false alarms.
preds["error"] = np.select(
    [(preds["y_true"] == 1) & (preds["score"] < 0.5),
     (preds["y_true"] == 0) & (preds["score"] >= 0.5)],
    ["missed presence", "false alarm"], default="correct")

sp_names = preds["species"].unique()
ncols = 3
nrows = int(np.ceil(len(sp_names) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.3 * nrows))
colors = {"correct": "lightgrey", "false alarm": "orange", "missed presence": "crimson"}
for ax, sp in zip(np.atleast_1d(axes).flat, sp_names):
    g = preds[preds["species"] == sp]
    for label in ["correct", "false alarm", "missed presence"]:
        h = g[g["error"] == label]
        ax.scatter(h["lon"], h["lat"], s=3, c=colors[label], label=label)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 80)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(sp, fontsize=10)
for ax in np.atleast_1d(axes).flat[len(sp_names):]:
    ax.axis("off")
np.atleast_1d(axes).flat[0].legend(fontsize=8, markerscale=3)
plt.savefig(FIGS / "10_rf_error_maps.png", dpi=200, bbox_inches="tight")
plt.show()


#%%
# 5c. Error map for one species and one fold (the weakest folds, for the report)
def error_map(species_name, fold, fname):
    g = preds[(preds["species"] == species_name) & (preds["fold"] == fold)]
    if g.empty:
        print(f"No predictions for {species_name}, fold {fold}")
        return
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.scatter(obs["lon"], obs["lat"], s=0.1, c="lightgrey", alpha=0.3)   # all data as context
    style = {"correct": ("tab:blue", 4), "false alarm": ("orange", 10),
             "missed presence": ("crimson", 10)}
    for label, (c, s) in style.items():
        h = g[g["error"] == label]
        ax.scatter(h["lon"], h["lat"], s=s, c=c, label=f"{label} ({len(h)})")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 80)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower left", fontsize=9, markerscale=2)
    plt.savefig(FIGS / fname, dpi=300, bbox_inches="tight")
    plt.show()


error_map("Aviceda subcristata", 1, "12_error_aviceda_fold1.png")
error_map("Carpodacus erythrinus", 0, "12_error_carpodacus_fold0.png")

#%%
# 6. Biodiversity hotspot map
# Each species map is rescaled to 0-1 before summing, so a species whose model
# predicts high values everywhere does not dominate the total.
cols = [c for c in species["name"] if c in grid.columns]
scaled = grid[cols] / grid[cols].max()
grid["richness_scaled"] = scaled.sum(axis=1)
grid["richness_threshold"] = (grid[cols] >= 0.5).sum(axis=1)   # count of likely species

fig, axes = plt.subplots(1, 2, figsize=(18, 5))
sc1 = plot_grid(axes[0], grid["richness_scaled"], "Sum of rescaled probabilities", cmap="magma")
fig.colorbar(sc1, ax=axes[0], shrink=0.7)
sc2 = plot_grid(axes[1], grid["richness_threshold"], "Number of species with p >= 0.5", cmap="magma")
fig.colorbar(sc2, ax=axes[1], shrink=0.7)
plt.savefig(FIGS / "09_hotspot_map.png", dpi=200, bbox_inches="tight")
plt.show()

# Single-panel version for the report (sum of rescaled probabilities only)
# Single-panel version for the report, drawn as a raster (no gaps between cells)
Z = np.full((len(lats), len(lons)), np.nan)
i = np.round((grid["lat"].values - lats[0]) / GRID_STEP).astype(int)
j = np.round((grid["lon"].values - lons[0]) / GRID_STEP).astype(int)
Z[i, j] = grid["richness_scaled"].values

lat_edges = np.arange(-90, 90 + GRID_STEP, GRID_STEP)
lon_edges = np.arange(-180, 180 + GRID_STEP, GRID_STEP)

fig, ax = plt.subplots(figsize=(10, 4.2))
mesh = ax.pcolormesh(lon_edges, lat_edges, np.ma.masked_invalid(Z),
                     cmap="magma", vmin=0, shading="flat")
fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.01, label="Sum of rescaled probabilities")
ax.set_xlim(-180, 180)
ax.set_ylim(-60, 80)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
plt.savefig(FIGS / "09_hotspot_sum.png", dpi=300, bbox_inches="tight")
plt.show()