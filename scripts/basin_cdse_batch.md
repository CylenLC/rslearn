# Basin CDSE Landsat batch

This is an independent replacement for the chat's S1/S2-only `run_windows.sh`.
Copy all three Python/shell scripts together to the ECS rslearn `scripts/` directory.
The local dataset must already contain config.json, window_names.txt and window
metadata created with a 480 m halo. Use a new OSS prefix for combined results.

For a fresh dataset, use the supplied window creator (requires the shapefile and
its .shx/.dbf/.prj sidecars, hru_id field, and exactly 671 features):

```bash
python scripts/create_camels_windows.py \
  --root /home/qupengfei/code/rslearn/data/camels671_2025 \
  --shp /path/to/HCDN_nhru_final_671.shp --year 2025
```

The time range is 2025-01-01 through 2026-01-01. The rslearn 12 x 30-day
period selection covers January 6 through January 1 of the next year, not twelve
calendar months. The first five days are not included in the selected mosaics.
All imagery from a selected period need not be read: cloud-ranked scenes fill
spatial coverage, matching a first-valid mosaic rather than a temporal average.

## Credentials and dependencies

Activate the ECS rslearn environment. Install `requests rasterio numpy filelock`
with `uv pip install --python .venv/bin/python ...` if needed.
Set these environment variables without putting secrets in shell command history:

```bash
read -r -p 'Sentinel Hub client ID: ' SH_CLIENT_ID
read -r -s -p 'Sentinel Hub secret: ' SH_CLIENT_SECRET; printf '\n'
read -r -p 'M2M username: ' M2M_USERNAME
read -r -s -p 'M2M token: ' M2M_TOKEN; printf '\n'
export SH_CLIENT_ID SH_CLIENT_SECRET M2M_USERNAME M2M_TOKEN
```

The token supplied to M2M must be an EROS application token authorized for M2M.
The Sentinel Hub OAuth client is separate from CDSE S3 credentials. Never store
either secret in the dataset or upload manifests.

## Single basin, local-only verification

The S2 items.json must have `group_time_ranges`; their order is preserved. Existing
S1/S2 metadata is retained even if its TIFFs were cleaned up after upload.

```bash
export DATASET=/home/qupengfei/code/rslearn/data/hcdn_s1s2_2025
python scripts/basin_cdse_batch.py --root "$DATASET" --window hru_6614800
```

No OSS operations or cleanup occur without their explicit flags. Check
`windows/default/hru_6614800/landsat_provenance.json`, the TIFF grids and coverage.
MTLs are cached under `cache/landsat_cdse/mtl/<full-product-id>/` and STAC searches
under `cache/landsat_cdse/search/`. No full-scene image cache is created.

## Unified S1/S2 + Landsat + OSS

```bash
export OSS_PREFIX=oss://YOUR_BUCKET/hcdn_all_2025_v1
export PYTHON_BIN=/home/qupengfei/code/rslearn/.venv/bin/python
bash scripts/run_windows.sh --window hru_6614800
```

This first command retains local TIFFs. After checking the upload and provenance, run the
same command with `--cleanup`. The successful upload record allows cleanup
without redoing the download. For all windows:

```bash
mkdir -p "$DATASET/logs"
nohup bash scripts/run_windows.sh --cleanup \
  > "$DATASET/logs/all_sensors.log" 2>&1 &
```

Completion records use `done_all/*.json`, not the previous `done/*.done`; previous
S1/S2-only completion is never mistaken for complete three-sensor output.
Planetary Computer Sentinel-1 and Sentinel-2 resume each prepared period
independently. They read up to two assets simultaneously, with up to eight
workers per asset and 1024×1024 read blocks. A
COG HTTP request has a 20-second connect timeout and a 180-second transfer
timeout. Transfers below 1 KiB/s for 45 seconds are aborted. The worker closes
its raster handles and retries the block once before falling back to the
period-level retry. A
period is skipped only if its `completed` marker exists. TIFFs left by an older
interrupted run without a marker are rebuilt. Retry logs identify the period
and include sanitized GDAL diagnostics and exception details. Keep the prepared
`items.json` and window configuration fixed when resuming.
The script records completion after `ossutil sync` succeeds, without downloading
objects for SHA-256 verification. The manifest lists relative paths and sizes.
Use a local dataset root. The script refuses symlinks to prevent unsafe cleanup.
Copy the updated local `config.json` alongside your future inference dataset; it
is not automatically uploaded.

## Processing and limits

- Query only L8/L9 L1TP (Tier 1 and Tier 2) intersecting each exact S2 period.
  Rank by scene cloud cover and deduplicate reprocessed versions of an acquisition.
- Require an exact full product ID in Process API `preProcessScenes` and verify
  the returned scene metadata. Never invert a multi-scene physical-value mosaic.
- Read native 30 m pixels (B8: 15 m), in at most 512x512 source tiles per request.
  The batch defaults to four concurrent CDSE tile requests per scene and band
  group. Each worker reuses its own HTTP session for tile requests and retries.
  Idle workers take the next queued tile while responses are merged in
  source order. At most twice the worker count of tiles are kept in the queue,
  in flight, or waiting to be merged. Use `--landsat-workers 1` for serial
  requests or lower concurrency if the service throttles sustained traffic.
  Float32 reflectance/temperature is inverted using each scene's MTL, rounded to
  uint16 DN and only then reprojected with nearest neighbor to the S1/S2 window.
  Tiles already in the target CRS are warped into their footprint on the output
  grid. Cross-CRS tiles keep the original full-grid warp because cropping can
  change GDAL's nearest-neighbor choices.
- Skip a tile if all target pixels it could fill already have valid DN in all
  11 bands from earlier scenes. For cross-CRS data, derive that potential
  coverage using the original full-grid warp. Also skip tiles disjoint from
  the convex envelope of the STAC scene footprint expanded by 1 km in the
  source CRS. Keep boundary tiles and avoid using missing or invalid footprints
  to reject requests. The log counts each kind of skipped request.
- Composite the first scene valid in all 11 bands at a location. Scene selection
  uses scene cloud metadata, not a per-pixel cloud mask. Clouds and snow may remain.
- Default maximum 20 candidates per period; adjust `--max-scenes` if needed.
  A zero-coverage period stops the job without cleanup. Partial coverage is recorded
  and retained as DN=0 NoData; inference must handle it explicitly.
- All 11 output bands use the window's 10 m grid, like the original rslearn example;
  this does not add native spatial detail. The model input adapter is responsible
  for the training modality's multiresolution treatment.
- MTL requests have a per-scene file lock and atomic writes. Bounded network retries
  do not bypass quota or authorization errors. Review CDSE PU usage after the pilot.
- CDSE downloads are cached on a fixed native grid anchored at each scene
  asset's origin. Adjacent basins share the same source tiles under
  `cache/landsat_cdse/source_tiles`. Cached tiles are assembled into the same
  native windows the original warp used, preserving its cross-CRS behavior.
  The cache defaults to 16 GiB and evicts least recently used entries. Set
  `--landsat-cache-gib 0` to use the original direct window requests instead.
  Tile logs report cache hits, misses and newly received response bytes.
- Peak memory scales with the entire basin bounding box (several 11-band arrays).
  Very large basins need ample RAM or spatial tiling before running this pipeline.
- Changing the grid, protocol, credentials or source selection on a previously
  completed window requires a fresh dataset/output prefix. Do not edit existing
  completed items in place and assume the completion marker remains valid.

## Optional raw DN comparison

Where M2M TIFFs are available as `<raw-root>/<product-id>/B1/geotiff.tif`, run:

```bash
python scripts/validate_cdse_landsat.py \
 --metadata "$DATASET/windows/default/hru_6614800/metadata.json" \
 --raw-root /path/to/tiles/landsat \
 --cache "$DATASET/cache/landsat_cdse" \
 --output "$DATASET/hru_6614800_dn_comparison.json" \
 --scene LC09_L1TP_034032_20240518_20240518_02_T1
```

This checks all bands against M2M data reprojected to the SAME target grid, including
NoData-mask agreement, and exits nonzero for any integer-DN discrepancy. It does
not assume a successful single scene validates all acquisitions or downstream
embedding quality. An actual OSS round trip must be run in the ECS environment.
