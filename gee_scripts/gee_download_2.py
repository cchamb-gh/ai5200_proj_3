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
FOLDER_PREFIX = "dw_run_02_test_area"


# 1. Exact geometry and date window
train_center = ee.Geometry.Point([-88.1689, 36.2486])
test_center = ee.Geometry.Point([-87.9234, 36.0063])
center = test_center
aoi = center.buffer(10000).bounds()  # 20 km x 20 km (~4M pixels at 10m)

start_date = "2026-06-01"
end_date = "2026-10-01"

# All 12 spectral bands in COPERNICUS/S2_SR_HARMONIZED (L2A omits B10 cirrus)
S2_SR_12_BANDS = [
    "B1", "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B9", "B11", "B12"
]

DW_VIS_PARAMS = {
    "min": 0,
    "max": 8,
    "palette": [
        "#419BDF", "#397D49", "#88B053", "#7A87C6", "#E49635",
        "#DFC35A", "#C4281B", "#A59B8F", "#B39FE1"
    ],
}

# 2. Cloud-masking helper using Sentinel-2 L2A Scene Classification Layer (SCL)
def mask_s2_sr_clouds(img):
    scl = img.select("SCL")
    # Keep clear land/water/vegetation pixels; mask out:
    # 1 (saturated/defective), 3 (cloud shadow), 8 (cloud med), 9 (cloud high), 10 (cirrus)
    clear_mask = (
        scl.neq(1)
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
    )
    return img.updateMask(clear_mask).select(S2_SR_12_BANDS)

# 3. Seasonal median composite of Sentinel-2 L2A Surface Reflectance
s2_sr_col = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterDate(start_date, end_date)
    .filterBounds(aoi)
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
    .map(mask_s2_sr_clouds)
)
s2_median = s2_sr_col.median().toUint16().clip(aoi)

# 4. Dynamic World mode composite over the exact same date range
dw = (
    ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    .filterDate(start_date, end_date)
    .filterBounds(aoi)
)
dw_composite = dw.select("label").reduce(ee.Reducer.mode()).toUint8().clip(aoi)
dw_vis_rgb = dw_composite.visualize(**DW_VIS_PARAMS).clip(aoi)

# 5. Submit batch exports to Google Cloud Storage (EPSG:32616 = UTM Zone 16N)
exports = {
    "s2_sr_median_12band_2026": s2_median,
    "dw_label_mode_2026": dw_composite,
    "dw_vis_rgb_2026": dw_vis_rgb,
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
        crs="EPSG:32616",
        maxPixels=1e9,
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True},
    )
    task.start()
    tasks.append(task)
    print(f"Submitted: {name} (Task ID: {task.id})")

# 6. Poll until all exports finish
while True:
    states = {t.config["description"]: t.status()["state"] for t in tasks}
    print(states)
    if all(s in ("COMPLETED", "FAILED", "CANCELLED") for s in states.values()):
        for t in tasks:
            if t.status()["state"] == "FAILED":
                print(f"Error in {t.config['description']}:", t.status().get("error_message"))
        break
    time.sleep(20)