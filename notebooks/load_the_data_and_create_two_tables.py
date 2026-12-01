#%%
import numpy as np
import pandas as pd

# Load training data
data = np.load("/Users/lloheha/Downloads/species/data/species_train.npz")
# Create observations table
observations = pd.DataFrame({
    "lat": data["train_locs"][:, 0],
    "lon": data["train_locs"][:, 1],
    "taxon_id": data["train_ids"]
})

# Create species table
species = pd.DataFrame({
    "taxon_id": data["taxon_ids"],
    "name": data["taxon_names"]
})

# Merge the two tables
df = observations.merge(
    species,
    on="taxon_id",
    how="left"
)

print(df.head())

print("Number of observations:", len(df))

print("Number of species:", df["taxon_id"].nunique())
#%%
# Count observations for each species
species_counts = (
    df.groupby(["taxon_id", "name"])
      .size()
      .reset_index(name="count")
      .sort_values("count", ascending=False)
)

print(species_counts)

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

plt.scatter(
    df["lon"],
    df["lat"],
    s=1,
    alpha=0.3
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Geographical Distribution of All Species Observations")

plt.xlim(-180, 180)
plt.ylim(-90, 90)
plt.grid()

plt.show()

#%%
# Check invalid coordinate ranges
invalid_coords = df[
    (df["lat"] < -90) |
    (df["lat"] > 90) |
    (df["lon"] < -180) |
    (df["lon"] > 180)
]

# Check coordinates at (0, 0)
zero_coords = df[
    (df["lat"] == 0) &
    (df["lon"] == 0)
]

# Check duplicate records
duplicates = df.duplicated(
    subset=["lat", "lon", "taxon_id"]
)

print("Invalid coordinates:", len(invalid_coords))
print("Coordinates at (0, 0):", len(zero_coords))
print("Duplicate observations:", duplicates.sum())
# %%
# Divide the world into 10-degree latitude bands
df["lat_band"] = (
    np.floor(df["lat"] / 10) * 10
)

latitude_counts = df["lat_band"].value_counts().sort_index()

latitude_counts.plot(
    kind="bar",
    figsize=(10, 5)
)

plt.xlabel("Latitude band")
plt.ylabel("Number of observations")
plt.title("Observations by Latitude Band")

plt.show()