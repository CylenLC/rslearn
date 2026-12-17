# CAMELS S1/S2 and Landsat batch

Run the batch from the rslearn checkout on the server. For an existing run, reuse
the dataset root, prepared windows and OSS prefix so the completion markers
continue to apply. Choose a separate prefix for a fresh run.

## Resume the production M2M batch

After the current process exits or is stopped, run the following on Aliyun.
The batch takes a dataset lock to prevent simultaneous writers.

```bash
cd /home/qupengfei/code/rslearn
set -a
. ./.env
set +a
export PYTHONPATH="$PWD"

dataset="$PWD/data/camels671_all_2025"
mkdir -p "$dataset/logs"
nohup .venv/bin/python -u scripts/basin_cdse_batch.py \
  --root "$dataset" --oss-prefix oss://olmoearth/camels_us_2025_v1 \
  --basin-shp "$PWD/data/hcdn_s1s2_2025/source/HCDN_nhru_final_671.shp" \
  --s1s2 --landsat-m2m --landsat-m2m-window --landsat-cache-gib 24 --cleanup --period-uploads \
  >> "$dataset/logs/batch_landsat_m2m_repository.log" 2>&1 < /dev/null &
echo "$!" > "$dataset/logs/batch.pid"
tail -n 40 -f "$dataset/logs/batch_landsat_m2m_repository.log"
```

M2M mode requires `M2M_USERNAME` and `M2M_TOKEN` in the server's `.env`.
It uses CDSE STAC for scene selection and USGS M2M for original Level-1 DN.
Window mode reads cached full bands locally and requests signed links only for
missing bands, with up to four concurrent reads and B8 first in the queue.
Two additional threads open remote TIFFs after the first four bands in queue
order. Each open dataset is handed to one reader and closed before a retry.
Local bands bypass this prefetch. The per-scene log reports prefetched_headers.
Two independent workers prefetch M2M links. One requests the next scene in
the current period. The other requests the first scene of the next unfinished
period as soon as the current scene list is available. Neither downloads
imagery. A failed prefetch is retried in the foreground if needed. No extra
flag is required. Look for `M2M next period queued` and `M2M period prefetch`
in the log to check scheduling and remaining wait time.
Later scenes on the same CRS read only the bounding rectangle of remaining
gaps. Cross-CRS warps and whole-band fallback retain the full target grid.
The logged target_fraction is the candidate rectangle area, not transfer size.
Landsat window reads use a 256 KiB base HTTP Range size. The M2M product and
band option IDs are cached under `cache/landsat_cdse/m2m_options/`. Each read
still obtains fresh signed links. A rejected cached ID triggers an option refresh.
After a failed window read it requests fresh links and retries once. If that
fails, the full-band path uses up to two concurrent downloads and caches them
under `cache/landsat_cdse/m2m_scenes/`. The cache budget is applied during
full-band processing. Cache and eviction counters are kept in
`cache/landsat_cdse/m2m_cache_stats.json`.

With `--period-uploads --s1s2 --cleanup --oss-prefix ...`, one OSS thread
serves both Sentinel windows and Landsat, with at most two queued jobs.
Use the same command on restart. Keep the dataset root, item groups, prefix
and local `period_uploads/<window>/<layer>.json` receipts intact. Each receipt
is committed atomically after a successful sync and before local TIFF removal.
Missing receipts trigger upload from completed local files. Missing TIFFs
without receipts stop the run. This mode expects the CAMELS single multiband
TIFF per layer and period. No remote TIFF readback is required.

Only consume windows after final metadata sync and a `done_all` marker.
Individual OSS layers can appear earlier. The final manifest includes sizes
of already removed TIFFs. Use the same prefix exclusively for this run, since
retries can overwrite existing objects. Transient upload errors follow the
window retry schedule. The ordinary whole-window path remains available
for datasets without pending period uploads.

Sentinel jobs feed a single Landsat consumer in completion order. Each job
reserves one of two waiting slots when submitted. A finished or failed job
frees its reservation when dequeued, and the next eligible window starts
before the consumer begins Landsat. This bounds running plus ready Sentinel
jobs at two even during slow uploads. The order of scenes within a window
is unchanged. Restarting rebuilds the queue from the window list, completed
periods, upload receipts and persisted retry deadlines. The `wait_s1s2`
timer uses `next_ready` because the next window is unknown until completion.

Finished uploads are skipped using `done_all/`. A matching `done_s1s2/` marker
allows Landsat to be added to the existing OSS window without redoing S1/S2.
Existing local Landsat periods marked `completed` are reused, including any
already completed with the CDSE route. The batch records success after upload
and then deletes local materialized layers when `--cleanup` is supplied.
Lines prefixed with `BATCH_STAGE` record preparation, materialization, waiting,
upload, and cleanup timings. `wait_s1s2` measures the time the main pipeline
actually waits for Sentinel work already scheduled in the background.

## Fresh dataset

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

## Credentials and dependencies for both routes

Activate the ECS rslearn environment. Install `requests rasterio numpy filelock`
with `uv pip install --python .venv/bin/python ...` if needed.
The CDSE Process API route also needs the Sentinel Hub credentials below.
Set credentials without putting secrets in shell command history:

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

## CDSE Process API single-basin verification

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

## CDSE Process API batch example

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
independently. The batch rolls up to two windows concurrently. Each window uses up to
eight block readers. S1 reads two assets with four workers each. S2 reads
eight assets with one worker each. Both retain 1024×1024 read blocks.
Sentinel reads use a 16 KiB base HTTP Range size. During S2 first-valid
compositing, blocks fully covered by valid pixels in every output band are
omitted from later scenes. The destination grid and scene order are preserved.

A COG HTTP request has a 20-second connect timeout and a 180-second transfer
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
  Zero coverage after fallback defers the window. Partial coverage is recorded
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

## Sentinel basin read filtering

Pass `--basin-shp` with the original CAMELS polygons keyed by hru_id.
Each materialization subprocess projects its basin onto the existing 10 m UTM
grid and checks that the 480 m halo fits. Only whole 1024-pixel blocks
(including partial edge blocks) disjoint from this halo are skipped.
Boundary blocks retain the original VRT grid and can include exterior data.
Skipped regions use the CAMELS S1/S2 nodata values (-32768 and 0).
Do not rely on coverage outside the halo. Previously completed periods,
OSS layout and Landsat processing are unchanged. Omit the flag to read full
rectangles on future runs. Filtering needs Fiona, PyProj and Shapely 2.1+.

### Delayed window retries

After local retries, recognized transient network failures in Sentinel, Landsat
or OSS defer the window by 15, 30, then 60 minutes. Other windows continue.
The scheduler checks due times at slot refill and sleeps only when no work is ready.
Restart with the same arguments and dataset root. The scheduler reuses completed
periods and keeps the deadlines in `window_retries.json` under that root.
A null `due` marks exhausted retries. The batch exits nonzero after remaining
work drains. After investigating, remove only the affected key from the JSON
while the batch is stopped to re-enable that window. Unknown failures, invalid
configuration and local storage errors still stop the run. Only successful OSS
uploads permit marking a window done and deleting its local layers.

### M2M HTTP 403

A forbidden authenticated M2M API call clears the session key and retries the
same call once after login. A 403 on login or on the second request defers the
window through the existing 15/30/60 minute schedule. Look for
`M2MForbidden` in `window_retries.json`. This also applies to prefetched
requests. API access failures do not trigger whole-band fallback. Repeated
denials may require account or service investigation. Restarting the process
does not reset persisted retry limits.

### Empty Landsat windows

When the primary selection yields zero valid pixels, M2M mode searches USGS
directly over the same window and UTC acquisition dates (exclusive end).
It tries additional Collection 2 L1TP products before L1GT, up to the configured
scene limit per pass. L1GT Tier 2 can have lower geolocation accuracy.
Check the product IDs, processing level, tier and valid_fraction in provenance.
Existing nonzero periods retain their original selection. Zero coverage after
fallback enters delayed retries without uploading an empty raster.
