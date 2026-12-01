# Phase 1: Understand the data (EDA)
# Outputs:
#   data/clean_observations.csv   (lat, lon, taxon_id, name)
#   data/species_list_candidates.csv
#   figures/*.png

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

SEED = 42
DATA_PATH = "species_train.npz"   # change to "data/species_train.npz" if it lives there
FIG_DIR = "figures"
OUT_DIR = "data"

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)


def save_fig(name):
    """Save the current figure to figures/ and close it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=200, bbox_inches="tight")
    plt.close()


def world_axes(ax):
    """Common settings for lon/lat world plots."""
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.3)

# 1. Load data and build tables.
data = np.load(DATA_PATH, allow_pickle=True)
print("Arrays in file:", data.files)

observations = pd.DataFrame({
    "lat": data["train_locs"][:, 0],
    "lon": data["train_locs"][:, 1],
    "taxon_id": data["train_ids"],
})

species = pd.DataFrame({
    "taxon_id": data["taxon_ids"],
    "name": data["taxon_names"].astype(str),   # handles names stored as bytes
})

# Sanity check: species table must have one row per ID, otherwise the merge duplicates rows
assert species["taxon_id"].is_unique, "taxon_ids contains duplicates"

df = observations.merge(species, on="taxon_id", how="left")
assert len(df) == len(observations), "Merge changed the number of rows"

print(df.head())
print("Number of observations:", len(df))
print("Number of species:", df["taxon_id"].nunique())
print("Observations with no species name:", df["name"].isna().sum())
print("Latitude range:", df["lat"].min(), "to", df["lat"].max())
print("Longitude range:", df["lon"].min(), "to", df["lon"].max())


# 2. Data quality checks
invalid_coords = df[
    (df["lat"] < -90) | (df["lat"] > 90) |
    (df["lon"] < -180) | (df["lon"] > 180)
]
zero_coords = df[(df["lat"] == 0) & (df["lon"] == 0)]
missing = df[["lat", "lon", "taxon_id"]].isna().any(axis=1)
duplicates = df.duplicated(subset=["lat", "lon", "taxon_id"])

print("Invalid coordinates:", len(invalid_coords))
print("Coordinates at (0, 0):", len(zero_coords))
print("Missing values:", missing.sum())
print(f"Duplicate observations: {duplicates.sum()} "
      f"({100 * duplicates.mean():.1f}% of rows)")

# Swapped lat/lon: a range check only catches swaps where |lon| > 90.
# The rest must be spotted on the per-species maps (section 5).


# 3. Observations per species (long tail)
species_counts = (
    df.groupby(["taxon_id", "name"])
      .size()
      .reset_index(name="count")
      .sort_values("count", ascending=False)
      .reset_index(drop=True)
)
counts = species_counts["count"]

print(species_counts.head(10))
print(species_counts.tail(10))
print(counts.describe())
for t in [10, 50, 100, 1000]:
    print(f"Species with < {t} observations: {(counts < t).sum()}")

fig, ax = plt.subplots(figsize=(8, 5))
bins = np.logspace(0, np.log10(counts.max()), 40)
ax.hist(counts, bins=bins)
ax.set_xscale("log")
ax.set_xlabel("Observations per species (log scale)")
ax.set_ylabel("Number of species")
ax.set_title("Long-tailed distribution of observations per species")
save_fig("01_observations_per_species.png")


# 4. All observations on a world map, as density (shows sampling bias)
fig, ax = plt.subplots(figsize=(12, 6))
h = ax.hist2d(
    df["lon"], df["lat"],
    bins=[180, 90], range=[[-180, 180], [-90, 90]],
    norm=LogNorm(), cmap="viridis",
)
fig.colorbar(h[3], ax=ax, label="Observations per 2° cell (log scale)", shrink=0.8)
world_axes(ax)
ax.set_title("Density of all species observations")
save_fig("02_observation_density_map.png")


# 5. Example species maps: common, middle, rare
example_ids = [
    species_counts["taxon_id"].iloc[0],                        # most observed
    species_counts["taxon_id"].iloc[len(species_counts) // 2], # median
    species_counts["taxon_id"].iloc[-1],                       # least observed
]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, tid in zip(axes, example_ids):
    sub = df[df["taxon_id"] == tid]
    ax.scatter(df["lon"], df["lat"], s=0.2, c="lightgrey", alpha=0.3)  # all data as background
    ax.scatter(sub["lon"], sub["lat"], s=6, c="crimson")
    world_axes(ax)
    ax.set_title(f"{sub['name'].iloc[0]}\n(taxon {tid}, n={len(sub)})")
save_fig("03_example_species_maps.png")


# 6. Sampling bias by latitude and longitude band
lat_band = np.floor(df["lat"] / 10) * 10
lon_band = np.floor(df["lon"] / 20) * 20

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
lat_band.value_counts().sort_index().plot(kind="bar", ax=axes[0])
axes[0].set_xlabel("Latitude band (10°, lower edge)")
axes[0].set_ylabel("Number of observations")
axes[0].set_title("Observations by latitude band")

lon_band.value_counts().sort_index().plot(kind="bar", ax=axes[1])
axes[1].set_xlabel("Longitude band (20°, lower edge)")
axes[1].set_ylabel("Number of observations")
axes[1].set_title("Observations by longitude band")
save_fig("04_observations_by_band.png")

# One number for the report: share of data in the busiest 10% of 2° cells
cell = (np.floor(df["lat"] / 2).astype(int).astype(str) + "_" +
        np.floor(df["lon"] / 2).astype(int).astype(str))
cell_counts = cell.value_counts()
top = cell_counts.iloc[: max(1, len(cell_counts) // 10)].sum()
print(f"Occupied 2° cells: {len(cell_counts)}")
print(f"Share of observations in the busiest 10% of occupied cells: "
      f"{100 * top / len(df):.1f}%")


# 7. Clean and save
# Duplicates (same species at the exact same location) are dropped so that a
# heavily recorded spot does not count many times. Document this in the report.
clean = (
    df.loc[~duplicates & ~missing, ["lat", "lon", "taxon_id", "name"]]
      .reset_index(drop=True)
)
clean = clean[(clean["lat"].between(-90, 90)) & (clean["lon"].between(-180, 180))]
clean = clean[~((clean["lat"] == 0) & (clean["lon"] == 0))]

clean.to_csv(os.path.join(OUT_DIR, "clean_observations.csv"), index=False)
print(f"Saved clean_observations.csv: {len(clean)} rows "
      f"({len(df) - len(clean)} removed)")


# 8. Candidate species list (to agree with Members 2 and 3)
# Mix of common, medium and rare species. Minimum of 30 observations so that
# spatial cross-validation folds still contain some presences.
clean_counts = (
    clean.groupby(["taxon_id", "name"]).size()
         .reset_index(name="count")
         .sort_values("count", ascending=False)
)
eligible = clean_counts[clean_counts["count"] >= 30].reset_index(drop=True)
q = eligible["count"].quantile([1 / 3, 2 / 3])

groups = {
    "common": eligible[eligible["count"] > q.iloc[1]],
    "medium": eligible[eligible["count"].between(q.iloc[0], q.iloc[1])],
    "rare":   eligible[eligible["count"] < q.iloc[0]],
}
picked = []
for label, g in groups.items():
    s = g.sample(n=min(5, len(g)), random_state=SEED).copy()
    s["group"] = label
    picked.append(s)
species_list = pd.concat(picked).sort_values("count", ascending=False)

print(species_list)
species_list.to_csv(os.path.join(OUT_DIR, "species_list_candidates.csv"), index=False)


# 9. Final species list (agreed with Members 2 and 3)
final_ids = {
    9639: "common", 367693: "common", 26916: "common", 10506: "common", 26745: "common",
    5261: "medium", 65373: "medium", 13820: "medium", 43848: "medium", 19055: "medium",
    14172: "rare", 1289480: "rare", 32861: "rare", 17050: "rare", 13092: "rare",
}
final = clean_counts[clean_counts["taxon_id"].isin(final_ids)].copy()
final["group"] = final["taxon_id"].map(final_ids)
final = final.sort_values("count", ascending=False)
print(final)
final.to_csv(os.path.join(OUT_DIR, "species_list.csv"), index=False)

# Map every chosen species to check for odd points
fig, axes = plt.subplots(5, 3, figsize=(18, 22))
for ax, (_, row) in zip(axes.flat, final.iterrows()):
    sub = clean[clean["taxon_id"] == row["taxon_id"]]
    ax.scatter(clean["lon"], clean["lat"], s=0.1, c="lightgrey", alpha=0.2)
    ax.scatter(sub["lon"], sub["lat"], s=5, c="crimson")
    world_axes(ax)
    ax.set_title(f"{row['name']} ({row['group']}, n={row['count']})", fontsize=10)
save_fig("05_final_species_maps.png")

