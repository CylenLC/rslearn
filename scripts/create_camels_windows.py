#!/usr/bin/env python3
"""Create an isolated CAMELS dataset with S1/S2 configuration and 480 m halo."""
import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path

import fiona
from rasterio.crs import CRS
from shapely.geometry import shape
from upath import UPath

from rslearn.const import WGS84_PROJECTION
from rslearn.dataset import Dataset, Window
from rslearn.utils.geometry import Projection, STGeometry
from rslearn.utils.get_utm_ups_crs import get_utm_ups_projection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shp", type=Path, required=True)
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--expected-count", type=int, default=671)
    args = p.parse_args()
    if (args.root / "config.json").exists() or (args.root / "windows").exists():
        raise SystemExit("Choose a new dataset directory; existing configuration/windows will not be overwritten")
    records = []
    with fiona.open(args.shp) as src:
        if not src.crs_wkt:
            raise ValueError("Missing shapefile CRS")
        proj = Projection(CRS.from_wkt(src.crs_wkt), 1, 1)
        for feature in src:
            records.append((int(feature["properties"]["hru_id"]),
                            STGeometry(proj, shape(feature["geometry"]), None)))
    if len(records) != args.expected_count or len({r[0] for r in records}) != len(records):
        raise ValueError("Unexpected count or duplicate hru_id")
    args.root.mkdir(parents=True, exist_ok=True)
    query = {"space_mode": "MOSAIC", "max_matches": 12, "period_duration": "30d",
             "per_period_mosaic_reverse_time_order": False}
    layers = {}
    for name, cls, bands, dtype, init in [
        ("sentinel1", "Sentinel1", ["vv", "vh"], "float32", {"query": {
            "sar:instrument_mode": {"eq": "IW"}, "sar:polarizations": {"eq": ["VV", "VH"]}}}),
        ("sentinel2_l2a", "Sentinel2", ["B01", "B02", "B03", "B04", "B05", "B06",
         "B07", "B08", "B8A", "B09", "B11", "B12"], "uint16",
         {"harmonize": True, "sort_by": "eo:cloud_cover"}),
    ]:
        bandset = {"bands": bands, "dtype": dtype}
        if name == "sentinel1":
            bandset["nodata_value"] = -32768
        layers[name] = {"type": "raster", "band_sets": [bandset], "data_source": {
            "class_path": "rslearn.data_sources.planetary_computer." + cls,
            "init_args": init, "ingest": False, "query_config": query}}
    (args.root / "config.json").write_text(json.dumps({"layers": layers}, indent=2))
    ds = Dataset(UPath(str(args.root.resolve())))
    names = []
    for hru_id, geometry in records:
        center = geometry.to_projection(WGS84_PROJECTION).shp.centroid
        projection = get_utm_ups_projection(center.x, center.y, 10, -10)
        box = geometry.to_projection(projection).shp.bounds
        core = (math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3]))
        bounds = (core[0]-48, core[1]-48, core[2]+48, core[3]+48)
        name = f"hru_{hru_id}"
        Window(storage=ds.storage, group="default", name=name, projection=projection,
               bounds=bounds, time_range=(datetime(args.year, 1, 1, tzinfo=UTC),
                                          datetime(args.year+1, 1, 1, tzinfo=UTC)),
               options={"hru_id": hru_id, "core_bounds": list(core), "halo_px": 48},
               data_factory=ds.window_data_storage_factory).save()
        names.append(name)
    (args.root / "window_names.txt").write_text("\n".join(names) + "\n")
    print(f"Created {len(names)} basin windows at {args.root}")


if __name__ == "__main__":
    main()
