import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter, gaussian_filter
import os
import sys
sys.path.append(os.path.dirname(__file__))
from model import CyclonePINN

os.makedirs("results/plots", exist_ok=True)
os.makedirs("results/metrics", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load Model ────────────────────────────────────────────
model = CyclonePINN(hidden_size=128, hidden_layers=6, fourier_features=64).to(device)
model.load_state_dict(torch.load("models/pinn_cyclone_lbfgs.pt", map_location=device))
model.eval()
print("✅ Loaded trained PINN model")

# ── Load Full Grid for Evaluation ─────────────────────────
full = pd.read_csv("data/processed/full_grid.csv")
sparse = pd.read_csv("data/processed/sparse_obs.csv")
print(f"✅ Loaded full grid: {len(full)} points")

# ── Predict on Dense Grid ─────────────────────────────────
N = 200
x_lin = np.linspace(-1, 1, N)
y_lin = np.linspace(-1, 1, N)
xx, yy = np.meshgrid(x_lin, y_lin)

x_flat = torch.FloatTensor(xx.flatten()).reshape(-1,1).to(device)
y_flat = torch.FloatTensor(yy.flatten()).reshape(-1,1).to(device)

# Compute vorticity with autograd
x_flat.requires_grad_(True)
y_flat.requires_grad_(True)
xy = torch.cat([x_flat, y_flat], dim=1)

with torch.enable_grad():
    uv   = model(xy)
    u    = uv[:, 0:1]
    v    = uv[:, 1:2]

    du_dy = torch.autograd.grad(u, y_flat,
                                 grad_outputs=torch.ones_like(u),
                                 retain_graph=True)[0]
    dv_dx = torch.autograd.grad(v, x_flat,
                                 grad_outputs=torch.ones_like(v))[0]
    vorticity = dv_dx - du_dy

u_grid  = u.detach().cpu().numpy().reshape(N, N)
v_grid  = v.detach().cpu().numpy().reshape(N, N)
vor_grid = vorticity.detach().cpu().numpy().reshape(N, N)

print("✅ Predicted velocity and vorticity on 200×200 dense grid")

# ── Okubo-Weiss Parameter ─────────────────────────────────
# W = Sn² + Ss² - w²
# W < 0 indicates vortex-dominated regions
x_t = torch.FloatTensor(xx.flatten()).reshape(-1,1).requires_grad_(True).to(device)
y_t = torch.FloatTensor(yy.flatten()).reshape(-1,1).requires_grad_(True).to(device)
xy_t = torch.cat([x_t, y_t], dim=1)

with torch.enable_grad():
    uv2   = model(xy_t)
    u2    = uv2[:, 0:1]
    v2    = uv2[:, 1:2]

    du_dx = torch.autograd.grad(u2, x_t, grad_outputs=torch.ones_like(u2), retain_graph=True)[0]
    du_dy = torch.autograd.grad(u2, y_t, grad_outputs=torch.ones_like(u2), retain_graph=True)[0]
    dv_dx = torch.autograd.grad(v2, x_t, grad_outputs=torch.ones_like(v2), retain_graph=True)[0]
    dv_dy = torch.autograd.grad(v2, y_t, grad_outputs=torch.ones_like(v2))[0]

    Sn = (du_dx - dv_dy)
    Ss = (du_dy + dv_dx)
    w  = (dv_dx - du_dy)
    W  = Sn**2 + Ss**2 - w**2

W_grid = W.detach().cpu().numpy().reshape(N, N)
print("✅ Okubo-Weiss parameter computed")

# ── Vortex Center Detection ───────────────────────────────
# Smooth vorticity and find peak
vor_smooth = gaussian_filter(vor_grid, sigma=3)
local_max   = maximum_filter(np.abs(vor_smooth), size=20)
is_peak     = (np.abs(vor_smooth) == local_max)
threshold   = 0.3 * np.max(np.abs(vor_smooth))
is_peak     = is_peak & (np.abs(vor_smooth) > threshold)

# Also confirm peak is in vortex-dominated region (W < 0)
W_smooth = gaussian_filter(W_grid, sigma=3)
is_peak  = is_peak & (W_smooth < 0)

peak_idx = np.where(is_peak)

# Convert normalized coords back to lat/lon
# x_norm = x_km / 486.3, y_norm = y_km / 556.0
# x_km = R * rad(lon - lon0) * cos(lat0)
# y_km = R * rad(lat - lat0)
R     = 6371.0
lat0  = 29.0
lon0  = -90.0

detected_centers = []
for i, j in zip(peak_idx[0], peak_idx[1]):
    x_n = xx[i, j]
    y_n = yy[i, j]
    x_km = x_n * 486.3
    y_km = y_n * 556.0
    lat_c = lat0 + np.degrees(y_km / R)
    lon_c = lon0 + np.degrees(x_km / (R * np.cos(np.radians(lat0))))
    detected_centers.append((lat_c, lon_c, x_n, y_n))

print(f"\n🎯 Detected {len(detected_centers)} vortex center(s):")
for i, (lat, lon, xn, yn) in enumerate(detected_centers, 1):
    print(f"   Center {i}: Lat={lat:.3f}°N, Lon={lon:.3f}°E")

# IBTrACS best-track for Aug 29 12:00 UTC
# Hurricane Ida official position
TRUE_LAT = 28.1
TRUE_LON = -89.2
print(f"\n📍 IBTrACS Official Position: Lat={TRUE_LAT}°N, Lon={TRUE_LON}°E")

if detected_centers:
    best = detected_centers[0]
    dlat = best[0] - TRUE_LAT
    dlon = best[1] - TRUE_LON
    dist = np.sqrt((dlat * 111)**2 + (dlon * 111 * np.cos(np.radians(TRUE_LAT)))**2)
    print(f"📏 Distance from official center: {dist:.1f} km")

    # Save metrics
    pd.DataFrame([{
        "detected_lat": best[0], "detected_lon": best[1],
        "true_lat": TRUE_LAT,    "true_lon": TRUE_LON,
        "error_km": dist
    }]).to_csv("results/metrics/detection_result.csv", index=False)
    print("✅ Saved: results/metrics/detection_result.csv")

# ── Plots ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("PINN Cyclone Vortex Recovery — Hurricane Ida (Aug 29 2021 12:00 UTC)",
             fontsize=13, fontweight="bold")

# 1. Streamlines
ax = axes[0]
speed = np.sqrt(u_grid**2 + v_grid**2)
st = ax.streamplot(xx, yy, u_grid, v_grid, color=speed,
                   cmap="plasma", density=2, linewidth=1)
plt.colorbar(st.lines, ax=ax, label="Wind Speed (m/s)")
ax.scatter(sparse["x"], sparse["y"], s=8, c="white",
           alpha=0.5, label="Sparse obs")
ax.set_title("Reconstructed Wind Field")
ax.set_xlabel("x (normalized)")
ax.set_ylabel("y (normalized)")
ax.legend(fontsize=8)

# 2. Vorticity
ax = axes[1]
vm = np.percentile(np.abs(vor_grid), 99)
cf = ax.contourf(xx, yy, vor_smooth, levels=30,
                 cmap="RdBu_r", vmin=-vm, vmax=vm)
plt.colorbar(cf, ax=ax, label="Vorticity (s⁻¹)")
ax.set_title("Vorticity Field ω = ∂v/∂x − ∂u/∂y")
ax.set_xlabel("x (normalized)")

# 3. Vortex center detection
ax = axes[2]
cf2 = ax.contourf(xx, yy, W_smooth, levels=30, cmap="coolwarm")
plt.colorbar(cf2, ax=ax, label="Okubo-Weiss W")
for lat, lon, xn, yn in detected_centers:
    ax.plot(xn, yn, "r*", markersize=18, label="PINN Detected")
# True center in normalized coords
true_x = (TRUE_LON - lon0) * np.cos(np.radians(lat0)) * R / 486.3 / (180/np.pi) * (np.pi/180) * (180/np.pi)
true_y = (TRUE_LAT - lat0) * R / 556.0 * (np.pi / 180) * (180 / np.pi)
true_xn = np.radians(TRUE_LON - lon0) * np.cos(np.radians(lat0)) * R / 486.3
true_yn = np.radians(TRUE_LAT - lat0) * R / 556.0
ax.plot(true_xn, true_yn, "g^", markersize=14, label="IBTrACS Official")
ax.set_title("Vortex Center Detection")
ax.set_xlabel("x (normalized)")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("results/plots/cyclone_detection.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n✅ Saved: results/plots/cyclone_detection.png")
print("\n🎉 Vortex detection complete!")