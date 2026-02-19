import cdsapi
import os

# Output path
os.makedirs("data/raw", exist_ok=True)

c = cdsapi.Client()

print("📡 Downloading ERA5 Hurricane Ida wind data...")

c.retrieve(
    "reanalysis-era5-pressure-levels",
    {
        "product_type": "reanalysis",
        "variable": [
            "u_component_of_wind",
            "v_component_of_wind",
            "geopotential"
        ],
        "pressure_level": ["850"],
        "year": "2021",
        "month": "08",
        "day": ["28", "29", "30"],
        "time": ["00:00", "06:00", "12:00", "18:00"],
        "area": [34, -95, 24, -85],  # North, West, South, East
        "format": "netcdf"
    },
    "data/raw/ida_850hpa.nc"
)

print("✅ Download complete! Saved to data/raw/ida_850hpa.nc")