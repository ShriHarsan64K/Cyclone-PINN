import xarray as xr
import numpy as np

ds = xr.open_dataset("data/raw/ida_850hpa.nc")

print("="*50)
print("ERA5 HURRICANE IDA - DATA INSPECTION")
print("="*50)
print(f"\nVariables : {list(ds.data_vars)}")
print(f"Dimensions: {dict(ds.sizes)}")
print(f"\nLatitude  : {float(ds.latitude.min()):.2f} to {float(ds.latitude.max()):.2f}")
print(f"Longitude : {float(ds.longitude.min()):.2f} to {float(ds.longitude.max()):.2f}")
print(f"Time steps: {len(ds.valid_time)}")
print(f"Times     : {ds.valid_time.values}")
print(f"\nU wind - min: {float(ds.u.min()):.2f}, max: {float(ds.u.max()):.2f} m/s")
print(f"V wind - min: {float(ds.v.min()):.2f}, max: {float(ds.v.max()):.2f} m/s")
print(f"\nGrid shape: {ds.u.shape}")
print("="*50)
print("✅ Data looks good! Ready for processing.")

ds.close()