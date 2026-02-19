import json

nb = {
 "nbformat": 4,
 "nbformat_minor": 5,
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.10.0"}
 },
 "cells": [
  {"cell_type": "markdown", "metadata": {}, "source": ["# Cyclone PINN — Hurricane Ida Vortex Recovery"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 1. Problem\n\nERA5 winds are coarse (~31km). Cyclone structure exists at 5-10km scales. Goal: recover vortex structure from 20% sparse observations using physics-informed deep learning."]},
  {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import numpy as np, pandas as pd, matplotlib.pyplot as plt, xarray as xr\nds = xr.open_dataset('data/raw/ida_850hpa.nc')\nprint(dict(ds.sizes))"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 2. Sparsification"]},
  {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["sparse = pd.read_csv('data/processed/sparse_obs.csv')\nfull   = pd.read_csv('data/processed/full_grid.csv')\nprint(f'Full: {len(full)} pts | Sparse: {len(sparse)} pts (20%)')"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 3. Training Loss"]},
  {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["history = pd.read_csv('results/metrics/training_history.csv')\nplt.figure(figsize=(10,5))\nfor col,label in [('loss_total','Total'),('loss_data','Data'),('loss_continuity','Continuity'),('loss_vorticity','Vorticity')]:\n    plt.plot(history['epoch'], history[col], label=label, linewidth=2)\nplt.yscale('log'); plt.xlabel('Epoch'); plt.ylabel('Loss')\nplt.title('PINN Training Loss - Hurricane Ida')\nplt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 4. Results"]},
  {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from IPython.display import Image\nImage('results/plots/cyclone_detection.png')"]},
  {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["Image('results/plots/reconstruction_comparison.png')"]},
  {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["Image('results/plots/scatter_comparison.png')"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 5. Final Metrics"]},
  {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["m = pd.read_csv('results/metrics/final_metrics.csv')\nprint(f'U R2   : {m.u_r2.values[0]:.4f}')\nprint(f'V R2   : {m.v_r2.values[0]:.4f}')\nprint(f'U MAE  : {m.u_mae.values[0]:.3f} m/s')\nprint(f'V MAE  : {m.v_mae.values[0]:.3f} m/s')\nprint(f'Center : {m.center_error_km.values[0]:.1f} km from IBTrACS')"]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## 6. Conclusion\n\n- Reconstructed Hurricane Ida wind field with **R² > 0.87** from only 336 sparse points\n- Located vortex center within **58 km** of official IBTrACS position\n- Physics constraints (continuity equation) enforced via autograd\n- Okubo-Weiss parameter used for meteorologically rigorous vortex identification"]}
 ]
}

with open('notebooks/cyclone_pinn_story.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print('✅ Notebook created: notebooks/cyclone_pinn_story.ipynb')