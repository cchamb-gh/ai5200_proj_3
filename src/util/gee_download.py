import time
import ee

ee.Authenticate(
    scopes=[
        "https://www.googleapis.com/auth/earthengine",
        "https://www.googleapis.com/auth/cloud-platform",
    ],
    #force=True,
)

ee.Initialize(project="project-f391ca4a-db69-4172-92d")

BUCKET_NAME = "ai5200_proj3_bucket"
FOLDER_PREFIX = "dw_run_01"

# Example ~3M pixel region (~17.3 km x 17.3 km at 10m resolution)
aoi = ee.Geometry.Rectangle([-85.60, 36.08, -85.40, 36.24])
start_date = "2025-07-01"
end_date = "2025-07-31"

# 1. Find matching Dynamic World & Sentinel-2 L2A scenes
dw_col = (
    ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    .filterBounds(aoi)
    .filterDate(start_date, end_date)
)
dw_img = ee.Image(dw_col.first()).clip(aoi)
scene_id = dw_img.get("system:index").getInfo()

s2_img = (
    ee.Image(f"COPERNICUS/S2_SR_HARMONIZED/{scene_id}")
    .select(["B2", "B3", "B4", "B8", "B11", "B12"])
    .toUint16()  # Keeps file size compact (~36 MB instead of float64)
    .clip(aoi)
)

# 2. Define export tasks sharing the exact same CRS and 10m scale
exports = {
    f"s2_{scene_id}": s2_img,
    f"dw_label_{scene_id}": dw_img.select("label").toUint8(),
    f"dw_probs_{scene_id}": dw_img.select([
        "water", "trees", "grass", "flooded_vegetation", "crops",
        "shrub_and_scrub", "built", "bare", "snow_and_ice"
    ]).toFloat(),
}

tasks = []
for name, img in exports.items():
    task = ee.batch.Export.image.toCloudStorage(
        image=img,
        description=name,
        bucket=BUCKET_NAME,
        fileNamePrefix=f"{FOLDER_PREFIX}/{name}",
        region=aoi,
        scale=10,
        crs="EPSG:32616",          # Local UTM zone ensures exact 10m x 10m pixels
        maxPixels=1e9,             # Default is 1e8; safely covers 3M+ pixels
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True},  # Enables fast windowed reads with rasterio
    )
    task.start()
    tasks.append(task)
    print(f"Submitted task: {name} (ID: {task.id})")

# 3. Poll task statuses until completion (useful inside a Slurm batch script)
while True:
    statuses = [t.status()["state"] for t in tasks]
    print(f"Status: {dict(zip([t.config['description'] for t in tasks], statuses))}")
    if all(s in ("COMPLETED", "FAILED", "CANCELLED") for s in statuses):
        break
    time.sleep(30)