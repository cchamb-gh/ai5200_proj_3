import math
import re
import time
import ee

# Only run ee.Authenticate() manually when setting up credentials on a machine.
ee.Authenticate(
    scopes=[
        "https://www.googleapis.com/auth/earthengine",
        "https://www.googleapis.com/auth/cloud-platform",
    ],
)

ee.Initialize(project="project-f391ca4a-db69-4172-92d")

BUCKET_NAME = "ai5200_proj3_bucket"
FOLDER_PREFIX = "dw_run_03_multi_raw"

DEFAULT_BUFFER_M = 20000  # 20 km radius
START_DATE = "2026-06-01"
END_DATE = "2026-10-01"
YEAR_TAG = START_DATE[:4]

# Queue multiple points here. Each entry needs "name", "lon", and "lat".
# Optional keys per point:
#   - "buffer_m": override DEFAULT_BUFFER_M
#   - "crs": override auto-detected WGS 84 UTM zone (e.g., "EPSG:5070")
POINTS = [
    {"name": "ttu", "lon": -85.5092, "lat": 36.17730},
    {"name": "alpine_ga", "lon": -85.484900, "lat": 34.463156},
    {"name": "russellville_tn", "lon": -83.194215, "lat": 36.259418},
    {"name": "savannah_tn", "lon": -88.172045, "lat": 35.224889},
    {"name": "clemson_sc", "lon": -82.851931, "lat": 34.734376},
    {"name": "dawsonville_ga", "lon": -84.119720, "lat": 34.365980},
    {"name": "mcminnville_tn", "lon": -85.730753, "lat": 35.752694},


    # Example outside TN/KY:
    # {"name": "denver_metro", "lon": -104.9903, "lat": 39.7392},
]

# All 12 spectral bands in COPERNICUS/S2_SR_HARMONIZED (L2A omits B10 cirrus)
S2_SR_12_BANDS = [
    "B1", "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B9", "B11", "B12",
]

DW_VIS_PARAMS = {
    "min": 0,
    "max": 8,
    "palette": [
        "#419BDF", "#397D49", "#88B053", "#7A87C6", "#E49635",
        "#DFC35A", "#C4281B", "#A59B8F", "#B39FE1",
    ],
}


def get_utm_epsg(lon: float, lat: float) -> str:
    """Return WGS 84 UTM EPSG code (EPSG:326xx North / EPSG:327xx South) for lon/lat."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    epsg_code = (32600 + zone) if lat >= 0 else (32700 + zone)
    return f"EPSG:{epsg_code}"


def sanitize_description(text: str) -> str:
    """Keep GEE task descriptions valid (letters, numbers, _, - and <= 100 chars)."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return (cleaned or "export_task")[:100]


def sanitize_path_name(text: str) -> str:
    """Make point names safe for GCS paths and filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid point name: {text!r}")
    return cleaned


def mask_s2_sr_clouds(img):
    """Cloud-masking helper using Sentinel-2 L2A Scene Classification Layer (SCL)."""
    scl = img.select("SCL")
    # Mask out:
    # 1 (saturated/defective), 3 (cloud shadow), 8 (cloud med), 9 (cloud high), 10 (cirrus)
    clear_mask = (
        scl.neq(1)
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
    )
    return img.updateMask(clear_mask).select(S2_SR_12_BANDS)


def build_point_exports(aoi, point_name: str, year_tag: str):
    """Build S2 median and Dynamic World mode/vis products for a given AOI."""
    s2_sr_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(START_DATE, END_DATE)
        .filterBounds(aoi)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        .map(mask_s2_sr_clouds)
    )
    s2_median = s2_sr_col.median().toUint16().clip(aoi)

    dw_col = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterDate(START_DATE, END_DATE)
        .filterBounds(aoi)
    )
    dw_composite = dw_col.select("label").reduce(ee.Reducer.mode()).toUint8().clip(aoi)
    dw_vis_rgb = dw_composite.visualize(**DW_VIS_PARAMS).clip(aoi)

    return [
        (f"s2_sr_median_12band_{point_name}_{year_tag}", s2_median),
        (f"dw_label_mode_{point_name}_{year_tag}", dw_composite),
        (f"dw_vis_rgb_{point_name}_{year_tag}", dw_vis_rgb),
    ]


def main():
    if not POINTS:
        raise ValueError("POINTS list is empty. Add at least one point to export.")

    seen_names = set()
    tasks = []

    for pt in POINTS:
        raw_name = pt["name"]
        point_name = sanitize_path_name(raw_name)
        if point_name in seen_names:
            raise ValueError(f"Duplicate sanitized point name: {point_name!r}")
        seen_names.add(point_name)

        lon = float(pt["lon"])
        lat = float(pt["lat"])
        buffer_m = pt.get("buffer_m", DEFAULT_BUFFER_M)
        crs = pt.get("crs") or get_utm_epsg(lon, lat)

        center = ee.Geometry.Point([lon, lat])
        aoi = center.buffer(buffer_m).bounds()

        point_exports = build_point_exports(aoi, point_name, YEAR_TAG)

        for base_filename, img in point_exports:
            desc = sanitize_description(base_filename)
            file_prefix = f"{FOLDER_PREFIX}/{point_name}/{base_filename}"

            task = ee.batch.Export.image.toCloudStorage(
                image=img,
                description=desc,
                bucket=BUCKET_NAME,
                fileNamePrefix=file_prefix,
                region=aoi,
                scale=10,
                crs=crs,
                maxPixels=1e9,
                fileFormat="GeoTIFF",
                formatOptions={"cloudOptimized": True},
            )
            task.start()
            tasks.append((task, desc, file_prefix))
            print(
                f"Submitted [{point_name} | {crs}]: {desc} -> "
                f"gs://{BUCKET_NAME}/{file_prefix}.tif (ID: {task.id})"
            )

    print(f"\nQueued {len(tasks)} total export tasks. Polling status...\n")

    last_states = {}
    poll_interval = 30 if len(tasks) <= 12 else 60

    while True:
        current_states = {}
        failed_details = []

        for task, desc, _ in tasks:
            status = task.status()
            state = status["state"]
            current_states[desc] = state
            if state == "FAILED":
                failed_details.append((desc, status.get("error_message")))

        if current_states != last_states:
            summary = {
                s: sum(1 for v in current_states.values() if v == s)
                for s in sorted(set(current_states.values()))
            }
            print(f"[{time.strftime('%H:%M:%S')}] Summary: {summary} | Details: {current_states}")
            last_states = current_states

        if all(s in ("COMPLETED", "FAILED", "CANCELLED") for s in current_states.values()):
            for desc, err in failed_details:
                print(f"FAILED task '{desc}': {err}")
            break

        time.sleep(poll_interval)


if __name__ == "__main__":
    main()