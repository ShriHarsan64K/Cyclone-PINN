import xarray as xr
import numpy as np
import pandas as pd
import os

os.makedirs("data/processed", exist_ok=True)

# ── 1. Load ERA5 ──────────────────────────────────────────
ds = xr.open_dataset("data/raw/ida_850hpa.nc")

# Select peak intensity timestamp: Aug 29 12:00
t_idx = 6  # index 6 = 2021-08-29T12:00
u_full = ds.u.isel(valid_time=t_idx, pressure_level=0).values   # (41, 41)
v_full = ds.v.isel(valid_time=t_idx, pressure_level=0).values   # (41, 41)
lats   = ds.latitude.values    # (41,)
lons   = ds.longitude.values   # (41,)

print(f"✅ Loaded timestamp: {ds.valid_time.values[t_idx]}")
print(f"   Grid: {u_full.shape}, Lat: {lats[0]:.1f}~{lats[-1]:.1f}, Lon: {lons[0]:.1f}~{lons[-1]:.1f}")

# ── 2. Coordinate Transform (Lat/Lon → Local Cartesian km) ─
lat0 = np.mean(lats)   # reference latitude
lon0 = np.mean(lons)   # reference longitude

R = 6371.0             # Earth radius in km
lon_grid, lat_grid = np.meshgrid(lons, lats)

# Convert to km from domain center
x_km = R * np.radians(lon_grid - lon0) * np.cos(np.radians(lat0))
y_km = R * np.radians(lat_grid - lat0)

print(f"\n✅ Coordinate transform done")
print(f"   X range: {x_km.min():.1f} to {x_km.max():.1f} km")
print(f"   Y range: {y_km.min():.1f} to {y_km.max():.1f} km")

# ── 3. Normalize coordinates to [-1, 1] ───────────────────
x_norm = x_km / np.abs(x_km).max()
y_norm = y_km / np.abs(y_km).max()

# ── 4. Flatten to point cloud ─────────────────────────────
x_flat = x_norm.flatten()
y_flat = y_norm.flatten()
u_flat = u_full.flatten()
v_flat = v_full.flatten()

# ── 5. Sparsify — keep only 20% of points ─────────────────
np.random.seed(42)
n_total = len(x_flat)
n_keep  = int(0.20 * n_total)
idx     = np.random.choice(n_total, n_keep, replace=False)

x_sparse = x_flat[idx]
y_sparse = y_flat[idx]
u_sparse = u_flat[idx]
v_sparse = v_flat[idx]

print(f"\n✅ Sparsification done")
print(f"   Total points : {n_total}")
print(f"   Sparse points: {n_keep} (20%)")

# ── 6. Add Gaussian noise to simulate sensor error ────────
noise_std = 0.5   # m/s
u_sparse += np.random.normal(0, noise_std, size=u_sparse.shape)
v_sparse += np.random.normal(0, noise_std, size=v_sparse.shape)
print(f"   Noise added  : std={noise_std} m/s")

# ── 7. Save processed data ────────────────────────────────
# Sparse (training data)
sparse_df = pd.DataFrame({
    "x": x_sparse, "y": y_sparse,
    "u": u_sparse, "v": v_sparse
})
sparse_df.to_csv("data/processed/sparse_obs.csv", index=False)

# Full grid (for evaluation)
full_df = pd.DataFrame({
    "x": x_flat, "y": y_flat,
    "u": u_flat, "v": v_flat
})
full_df.to_csv("data/processed/full_grid.csv", index=False)

print(f"\n✅ Saved: data/processed/sparse_obs.csv  ({n_keep} points)")
print(f"✅ Saved: data/processed/full_grid.csv   ({n_total} points)")
print("\n🎯 Data pipeline complete! Ready for PINN training.")

ds.close()