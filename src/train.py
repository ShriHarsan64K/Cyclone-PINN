import torch
import numpy as np
import pandas as pd
import os
from model import CyclonePINN, compute_physics_loss

# ── Setup ─────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("models", exist_ok=True)

print("="*50)
print("CYCLONE PINN - TRAINING")
print("="*50)
print(f"Device: {device}")

# ── Load Data ─────────────────────────────────────────────
sparse = pd.read_csv("data/processed/sparse_obs.csv")

x_data = torch.FloatTensor(sparse["x"].values).reshape(-1,1).to(device)
y_data = torch.FloatTensor(sparse["y"].values).reshape(-1,1).to(device)
u_data = torch.FloatTensor(sparse["u"].values).reshape(-1,1).to(device)
v_data = torch.FloatTensor(sparse["v"].values).reshape(-1,1).to(device)

xy_data = torch.cat([x_data, y_data], dim=1)
uv_data = torch.cat([u_data, v_data], dim=1)

print(f"\n✅ Loaded {len(sparse)} sparse observation points")

# ── Collocation Points (for physics loss) ─────────────────
N_COL = 5000
x_col = torch.FloatTensor(np.random.uniform(-1, 1, (N_COL, 1)))
y_col = torch.FloatTensor(np.random.uniform(-1, 1, (N_COL, 1)))
print(f"✅ Generated {N_COL} collocation points")

# ── Model ─────────────────────────────────────────────────
model = CyclonePINN(
    hidden_size=128,
    hidden_layers=6,
    fourier_features=64
).to(device)

# ── Training Config ───────────────────────────────────────
EPOCHS        = 10000
LR            = 1e-3
LAMBDA_DATA   = 1.0
LAMBDA_PHYSICS = 1.0
LOG_EVERY     = 500

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-5
)

# ── Training History ──────────────────────────────────────
history = {
    "epoch": [], "loss_total": [],
    "loss_data": [], "loss_continuity": [], "loss_vorticity": []
}

print(f"\n🔄 Starting training for {EPOCHS} epochs...\n")

best_loss = float("inf")

# ── Training Loop ─────────────────────────────────────────
for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()

    # Data loss
    uv_pred   = model(xy_data)
    loss_data = torch.mean((uv_pred - uv_data)**2)

    # Physics loss
    loss_cont, loss_vort, _ = compute_physics_loss(
        model, x_col, y_col, device
    )
    loss_physics = loss_cont + loss_vort

    # Total loss
    loss = LAMBDA_DATA * loss_data + LAMBDA_PHYSICS * loss_physics

    loss.backward()
    optimizer.step()
    scheduler.step()

    # Save best model
    if loss.item() < best_loss:
        best_loss = loss.item()
        torch.save(model.state_dict(), "models/pinn_cyclone_best.pt")

    # Logging
    if epoch % LOG_EVERY == 0:
        print(f"Epoch {epoch:>6}/{EPOCHS} | "
              f"Total: {loss.item():.5f} | "
              f"Data: {loss_data.item():.5f} | "
              f"Continuity: {loss_cont.item():.5f} | "
              f"Vorticity: {loss_vort.item():.5f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        history["epoch"].append(epoch)
        history["loss_total"].append(loss.item())
        history["loss_data"].append(loss_data.item())
        history["loss_continuity"].append(loss_cont.item())
        history["loss_vorticity"].append(loss_vort.item())

# ── Save Final Model ──────────────────────────────────────
torch.save(model.state_dict(), "models/pinn_cyclone_final.pt")
pd.DataFrame(history).to_csv("results/metrics/training_history.csv", index=False)

print(f"\n✅ Training complete!")
print(f"   Best loss     : {best_loss:.6f}")
print(f"   Model saved   : models/pinn_cyclone_best.pt")
print(f"   History saved : results/metrics/training_history.csv")

# ── L-BFGS Fine Tuning ────────────────────────────────────
print("\n🔄 Fine-tuning with L-BFGS...")

model.load_state_dict(torch.load("models/pinn_cyclone_best.pt"))
optimizer_lbfgs = torch.optim.LBFGS(
    model.parameters(), lr=0.1,
    max_iter=1000, tolerance_grad=1e-7
)

def closure():
    optimizer_lbfgs.zero_grad()
    uv_pred   = model(xy_data)
    loss_data = torch.mean((uv_pred - uv_data)**2)
    loss_cont, loss_vort, _ = compute_physics_loss(
        model, x_col, y_col, device
    )
    loss = loss_data + loss_cont + loss_vort
    loss.backward()
    return loss

optimizer_lbfgs.step(closure)

torch.save(model.state_dict(), "models/pinn_cyclone_lbfgs.pt")
print("✅ L-BFGS fine-tuning complete!")
print("   Model saved: models/pinn_cyclone_lbfgs.pt")
print("\n🎯 Ready for vortex detection!")