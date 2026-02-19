import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, sys
sys.path.append(os.path.dirname(__file__))
from model import CyclonePINN

os.makedirs("results/plots", exist_ok=True)
os.makedirs("results/metrics", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load Model & Data ─────────────────────────────────────
model = CyclonePINN(hidden_size=128, hidden_layers=6, fourier_features=64).to(device)
model.load_state_dict(torch.load("models/pinn_cyclone_lbfgs.pt", map_location=device))
model.eval()

full   = pd.read_csv("data/processed/full_grid.csv")
sparse = pd.read_csv("data/processed/sparse_obs.csv")

x_full = torch.FloatTensor(full["x"].values).reshape(-1,1).to(device)
y_full = torch.FloatTensor(full["y"].values).reshape(-1,1).to(device)
xy_full = torch.cat([x_full, y_full], dim=1)

u_true = full["u"].values
v_true = full["v"].values

# ── PINN Predictions ──────────────────────────────────────
with torch.no_grad():
    uv_pred = model(xy_full).cpu().numpy()

u_pred = uv_pred[:, 0]
v_pred = uv_pred[:, 1]

# ── Metrics ───────────────────────────────────────────────
def rmse(a, b): return np.sqrt(np.mean((a - b)**2))
def mae(a, b):  return np.mean(np.abs(a - b))
def r2(a, b):
    ss_res = np.sum((a - b)**2)
    ss_tot = np.sum((a - np.mean(a))**2)
    return 1 - ss_res / ss_tot

u_rmse = rmse(u_true, u_pred)
v_rmse = rmse(v_true, v_pred)
u_mae  = mae(u_true, u_pred)
v_mae  = mae(v_true, v_pred)
u_r2   = r2(u_true, u_pred)
v_r2   = r2(v_true, v_pred)

speed_true = np.sqrt(u_true**2 + v_true**2)
speed_pred = np.sqrt(u_pred**2 + v_pred**2)
speed_rmse = rmse(speed_true, speed_pred)

detection = pd.read_csv("results/metrics/detection_result.csv")
error_km   = detection["error_km"].values[0]

print("="*55)
print("CYCLONE PINN — FINAL EVALUATION REPORT")
print("="*55)
print(f"\n📊 Velocity Reconstruction (on full 41×41 ERA5 grid):")
print(f"   U-wind  RMSE : {u_rmse:.3f} m/s")
print(f"   V-wind  RMSE : {v_rmse:.3f} m/s")
print(f"   U-wind  MAE  : {u_mae:.3f} m/s")
print(f"   V-wind  MAE  : {v_mae:.3f} m/s")
print(f"   U-wind  R²   : {u_r2:.4f}")
print(f"   V-wind  R²   : {v_r2:.4f}")
print(f"   Speed   RMSE : {speed_rmse:.3f} m/s")
print(f"\n🎯 Vortex Center Detection:")
print(f"   Error from IBTrACS: {error_km:.1f} km")
print(f"   (ERA5 native resolution: ~31 km)")
print(f"\n📋 Training Data Used: {len(sparse)} points (20% of ERA5 grid)")
print(f"   vs Full grid size  : {len(full)} points")
print("="*55)

# Save metrics
metrics = {
    "u_rmse": u_rmse, "v_rmse": v_rmse,
    "u_mae":  u_mae,  "v_mae":  v_mae,
    "u_r2":   u_r2,   "v_r2":   v_r2,
    "speed_rmse": speed_rmse,
    "center_error_km": error_km,
    "sparse_points": len(sparse),
    "total_points": len(full)
}
pd.DataFrame([metrics]).to_csv("results/metrics/final_metrics.csv", index=False)
print("✅ Saved: results/metrics/final_metrics.csv")

# ── Plot 1: Training Loss Curve ───────────────────────────
history = pd.read_csv("results/metrics/training_history.csv")
plt.figure(figsize=(10, 5))
plt.plot(history["epoch"], history["loss_total"],
         label="Total Loss", linewidth=2)
plt.plot(history["epoch"], history["loss_data"],
         label="Data Loss", linewidth=2)
plt.plot(history["epoch"], history["loss_continuity"],
         label="Continuity Loss", linewidth=2)
plt.plot(history["epoch"], history["loss_vorticity"],
         label="Vorticity Loss", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PINN Training Loss Curves — Hurricane Ida")
plt.legend()
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/plots/training_loss.png", dpi=150)
plt.close()
print("✅ Saved: results/plots/training_loss.png")

# ── Plot 2: Predicted vs True Wind ────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("PINN Reconstruction vs ERA5 Ground Truth", fontsize=13, fontweight="bold")

vmin_u, vmax_u = u_true.min(), u_true.max()
vmin_v, vmax_v = v_true.min(), v_true.max()
grid_shape = (41, 41)

def plot_field(ax, data, title, vmin, vmax, cmap="RdBu_r"):
    im = ax.imshow(data.reshape(grid_shape), origin="lower",
                   extent=[-1,1,-1,1], vmin=vmin, vmax=vmax, cmap=cmap)
    plt.colorbar(im, ax=ax, label="m/s")
    ax.set_title(title)
    ax.set_xlabel("x (normalized)")
    ax.set_ylabel("y (normalized)")

plot_field(axes[0,0], u_true, "ERA5 U-wind (Ground Truth)", vmin_u, vmax_u)
plot_field(axes[0,1], u_pred, "PINN U-wind (Reconstructed)", vmin_u, vmax_u)
plot_field(axes[1,0], v_true, "ERA5 V-wind (Ground Truth)", vmin_v, vmax_v)
plot_field(axes[1,1], v_pred, "PINN V-wind (Reconstructed)", vmin_v, vmax_v)

plt.tight_layout()
plt.savefig("results/plots/reconstruction_comparison.png", dpi=150)
plt.close()
print("✅ Saved: results/plots/reconstruction_comparison.png")

# ── Plot 3: Scatter — Predicted vs True ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Predicted vs True Wind Components", fontsize=12, fontweight="bold")

for ax, true, pred, label in zip(
    axes, [u_true, v_true], [u_pred, v_pred], ["U-wind", "V-wind"]
):
    ax.scatter(true, pred, alpha=0.4, s=15, c="steelblue")
    lim = [min(true.min(), pred.min()), max(true.max(), pred.max())]
    ax.plot(lim, lim, "r--", linewidth=2, label="Perfect fit")
    ax.set_xlabel(f"ERA5 True {label} (m/s)")
    ax.set_ylabel(f"PINN Predicted {label} (m/s)")
    ax.set_title(f"{label}  |  R²={r2(true,pred):.4f}")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/plots/scatter_comparison.png", dpi=150)
plt.close()
print("✅ Saved: results/plots/scatter_comparison.png")

print("\n🎉 Full evaluation complete!")
print("\n📁 Output files:")
print("   results/metrics/final_metrics.csv")
print("   results/plots/training_loss.png")
print("   results/plots/reconstruction_comparison.png")
print("   results/plots/scatter_comparison.png")