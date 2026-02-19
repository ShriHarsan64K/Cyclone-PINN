# 🌪️ Cyclone PINN — Physics-Informed Neural Network for Tropical Cyclone Vortex Recovery

> Reconstructing Hurricane Ida's wind structure and detecting its center  
> from sparse, noisy observations using deep learning + atmospheric physics.

---

## 🔴 The Problem

ERA5 reanalysis data — the gold standard for atmospheric wind fields — has a  
native resolution of ~31 km. At this scale, a tropical cyclone's most critical  
features (eye, eyewall, spiral rainbands) are spatially blurred and averaged out.

Traditional approaches to recover fine-scale structure require either:
- Reconnaissance aircraft flying into the storm
- Dense dropsonde networks
- Full numerical weather model re-runs (expensive, slow)

**This project asks: can a physics-informed neural network recover the vortex  
structure and locate the storm center accurately — from only 20% of the already  
coarse ERA5 observations, with no numerical solver?**

---

## ✅ Results

| Metric | Value |
|---|---|
| U-wind R² | 0.8818 |
| V-wind R² | 0.8700 |
| U-wind MAE | 1.48 m/s |
| V-wind MAE | 1.35 m/s |
| Center detection error | 58 km |
| ERA5 native resolution | ~31 km |
| Training observations used | 336 points (20% of grid) |

**The PINN localized Hurricane Ida's center to within 58 km of the official  
IBTrACS best-track position — using only 20% of ERA5's coarse wind observations.**

---

## 🏗️ Approach
```
Sparse ERA5 winds (20%)
        │
        ▼
┌─────────────────────┐
│   Fourier Embedding  │  ← Fixes spectral bias
│   6-layer MLP        │  ← 99,330 parameters
│   Tanh activations   │
└─────────────────────┘
        │
   Dual Loss Function
   ┌────────────────────────────────┐
   │ Data Loss    : MSE on sparse   │
   │               observations     │
   │ Physics Loss : Continuity eq.  │
   │               ∂u/∂x + ∂v/∂y=0 │
   │               + Vorticity reg. │
   └────────────────────────────────┘
        │
        ▼
  Dense 200×200 wind field
        │
        ▼
  Okubo-Weiss criterion
        │
        ▼
  Vortex center (lat, lon)
        │
        ▼
  Validate vs IBTrACS
```

---

## 📊 Visualizations

### Reconstructed Wind Field + Vorticity + Detection
![Detection](results/plots/cyclone_detection.png)

### PINN vs ERA5 Ground Truth
![Reconstruction](results/plots/reconstruction_comparison.png)

### Predicted vs True Wind Scatter
![Scatter](results/plots/scatter_comparison.png)

### Training Loss Curves
![Loss](results/plots/training_loss.png)

---

## 📁 Project Structure
```
cyclone_pinn/
├── data/
│   ├── raw/              ← ERA5 NetCDF download
│   ├── processed/        ← Sparse + full grid CSVs
│   └── ibtracs/          ← Best track ground truth
├── models/               ← Saved model weights
├── results/
│   ├── plots/            ← All visualizations
│   └── metrics/          ← Evaluation CSVs
├── src/
│   ├── download_era5.py  ← ERA5 data download
│   ├── data_pipeline.py  ← Processing + sparsification
│   ├── model.py          ← PINN architecture
│   ├── train.py          ← Training loop + L-BFGS
│   ├── detect.py         ← Vortex center detection
│   └── evaluate.py       ← Metrics + plots
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & Setup
```bash
git clone https://github.com/YOUR_USERNAME/cyclone_pinn
cd cyclone_pinn
python -m venv cyclone_pinn_env
cyclone_pinn_env\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas scipy matplotlib scikit-learn xarray netCDF4 cdsapi cartopy pyyaml tqdm
```

### 2. Configure ERA5 API
Register at https://cds.climate.copernicus.eu and create `~/.cdsapirc`:
```
url: https://cds.climate.copernicus.eu/api
key: YOUR-API-KEY
```

### 3. Run Full Pipeline
```bash
python src/download_era5.py   # Download Hurricane Ida ERA5 data
python src/data_pipeline.py   # Process + sparsify
python src/train.py           # Train PINN (GPU recommended)
python src/detect.py          # Detect vortex center
python src/evaluate.py        # Full evaluation + plots
```

---

## 🧠 Key Technical Choices

**Fourier Feature Embedding** — Maps (x,y) coordinates through random  
Fourier features before the network, resolving the spectral bias problem  
that causes vanilla PINNs to struggle with high-frequency spatial patterns.

**Continuity Equation Loss** — Enforces ∂u/∂x + ∂v/∂y = 0 via autograd  
at 5,000 collocation points, ensuring the reconstructed field is physically  
consistent with incompressible flow.

**Okubo-Weiss Parameter** — Uses W = Sn² + Ss² − ω² < 0 to identify  
vortex-dominated regions, a meteorologically rigorous criterion that is  
more robust than simple vorticity peak detection.

**L-BFGS Fine-tuning** — Second-order optimizer applied after Adam  
pre-training for precision convergence, standard in PINN literature.

---

## 📦 Data Sources

| Dataset | Source | Usage |
|---|---|---|
| ERA5 Pressure Level Reanalysis | Copernicus CDS | Wind field input |
| IBTrACS Best Track | NOAA NCEI | Ground truth center |

**Storm:** Hurricane Ida — August 29, 2021 12:00 UTC (peak intensity)  
**Domain:** 24°N–34°N, 95°W–85°W  
**Pressure level:** 850 hPa

---

## 🔭 Future Work

- Multi-timestep tracking of vortex center over storm lifetime
- Extend to 3D (multiple pressure levels)
- Test on other basins: Bay of Bengal, Western Pacific
- Compare against deep learning interpolation baseline (no physics)

---

## 👤 Author

Built as a portfolio project demonstrating physics-informed deep learning  
applied to real atmospheric science data.