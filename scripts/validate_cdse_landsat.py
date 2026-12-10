#!/usr/bin/env python3
"""Compare CDSE recovered DN to local M2M TIFFs on an existing basin grid."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import reproject, Resampling

from basin_cdse_batch import Services, STAC, COLLECTION, http, scene_on_grid, atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, required=True, help="tiles/landsat containing scene directories")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", action="append", required=True)
    args = p.parse_args()
    meta = json.loads(args.metadata.read_text())
    proj = meta["projection"]
    x0, y0, x1, y1 = meta["bounds"]
    h, w = y1-y0, x1-x0
    crs = rasterio.crs.CRS.from_string(proj["crs"])
    tr = Affine(proj["x_resolution"], 0, x0*proj["x_resolution"],
                0, proj["y_resolution"], y0*proj["y_resolution"])
    service = Services(args.cache)
    rows = []
    for product in args.scene:
        scene = http("GET", f"{STAC}/collections/{COLLECTION}/items/{product}").json()
        mtl, _ = service.metadata(product)
        actual = scene_on_grid(service, scene, mtl, crs, tr, h, w, 512)
        for b in range(1, 12):
            with rasterio.open(args.raw_root / product / f"B{b}" / "geotiff.tif") as src:
                expected = np.zeros((h, w), dtype="uint16")
                reproject(rasterio.band(src, 1), expected, src_nodata=0, dst_nodata=0,
                          dst_crs=crs, dst_transform=tr, resampling=Resampling.nearest)
            valid = (expected > 0) & (actual[b-1] > 0)
            delta = actual[b-1][valid].astype("float64") - expected[valid]
            row = {"scene": product, "band": b, "valid": int(valid.sum()),
                   "mask_equal": bool(np.array_equal(expected > 0, actual[b-1] > 0)),
                   "equal_fraction": float((delta == 0).mean()) if delta.size else 0,
                   "max_abs_dn": float(np.max(abs(delta))) if delta.size else None}
            print(row, flush=True)
            rows.append(row)
    atomic_json(args.output, rows)
    if not all(x["mask_equal"] and x["equal_fraction"] == 1 for x in rows):
        sys.exit("Mismatch: inspect report before batch use")


if __name__ == "__main__":
    main()
