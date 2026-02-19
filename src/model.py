import torch
import torch.nn as nn
import numpy as np

class FourierEmbedding(nn.Module):
    """
    Maps (x, y) to Fourier features to help network
    learn high-frequency spatial patterns.
    """
    def __init__(self, num_features=64, scale=1.0):
        super().__init__()
        B = torch.randn(2, num_features) * scale
        self.register_buffer("B", B)

    def forward(self, x):
        projected = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(projected),
                          torch.cos(projected)], dim=-1)


class CyclonePINN(nn.Module):
    """
    Physics-Informed Neural Network for cyclone
    vortex structure recovery.

    Input  : (x, y) normalized coordinates
    Output : (u, v) wind components in m/s
    """
    def __init__(self, hidden_size=128, hidden_layers=6,
                 fourier_features=64):
        super().__init__()

        self.fourier = FourierEmbedding(fourier_features)
        input_size   = fourier_features * 2  # sin + cos

        # Build MLP layers
        layers = []
        layer_sizes = [input_size] + [hidden_size] * hidden_layers + [2]

        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            if i < len(layer_sizes) - 2:
                layers.append(nn.Tanh())

        self.network = nn.Sequential(*layers)

        # Initialize weights with Xavier
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xy):
        embedded = self.fourier(xy)
        return self.network(embedded)


def compute_physics_loss(model, x_col, y_col, device):
    """
    Computes two physics constraints:
    1. Continuity equation : du/dx + dv/dy = 0
    2. Vorticity smoothness: penalizes unphysical sharp vorticity gradients
    """
    x_col = x_col.to(device).requires_grad_(True)
    y_col = y_col.to(device).requires_grad_(True)

    xy_col = torch.cat([x_col, y_col], dim=1)
    uv     = model(xy_col)
    u      = uv[:, 0:1]
    v      = uv[:, 1:2]

    # Gradients
    du_dx = torch.autograd.grad(u, x_col,
                                 grad_outputs=torch.ones_like(u),
                                 create_graph=True)[0]
    dv_dy = torch.autograd.grad(v, y_col,
                                 grad_outputs=torch.ones_like(v),
                                 create_graph=True)[0]
    du_dy = torch.autograd.grad(u, y_col,
                                 grad_outputs=torch.ones_like(u),
                                 create_graph=True)[0]
    dv_dx = torch.autograd.grad(v, x_col,
                                 grad_outputs=torch.ones_like(v),
                                 create_graph=True)[0]

    # 1. Continuity: du/dx + dv/dy = 0
    continuity = du_dx + dv_dy
    loss_continuity = torch.mean(continuity**2)

    # 2. Vorticity: w = dv/dx - du/dy
    vorticity = dv_dx - du_dy
    loss_vorticity = torch.mean(vorticity**2) * 0.1

    return loss_continuity, loss_vorticity, vorticity


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CyclonePINN().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    print("="*40)
    print("CYCLONE PINN - MODEL SUMMARY")
    print("="*40)
    print(f"Device         : {device}")
    print(f"Fourier features: 64 x 2 = 128 input dims")
    print(f"Hidden layers  : 6 x 128 neurons")
    print(f"Output         : (u, v)")
    print(f"Total params   : {n_params:,}")
    print("="*40)

    # Quick forward pass test
    dummy = torch.randn(10, 2).to(device)
    out   = model(dummy)
    print(f"Input shape  : {dummy.shape}")
    print(f"Output shape : {out.shape}")
    print("✅ Model working!")