"""Regression tests for the Landsat tile read and warp pipeline."""

from collections import defaultdict
from contextlib import closing
from threading import Barrier, Event, get_ident
from unittest.mock import Mock

import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import reproject, transform
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

pytest.importorskip("filelock")

from scripts import basin_cdse_batch as batch  # noqa: E402


@pytest.mark.parametrize("dst_epsg", [32618, 32619])
@pytest.mark.parametrize("source_res", [15, 30])
def test_tile_warp_matches_full_grid_at_boundaries(dst_epsg, source_res):
    src_crs = CRS.from_epsg(32618)
    dst_crs = CRS.from_epsg(dst_epsg)

    # Place the fixture along the zone 18/19 boundary. Shift the output grid
    # relative to the source so the comparison also exercises partial pixels.
    def center(crs):
        return [coords[0] for coords in transform("EPSG:4326", crs, [-72], [43])]

    sx, sy = center(src_crs)
    dx, dy = center(dst_crs)
    src_transform = Affine(
        source_res, 0, sx - 64 * source_res, 0, -source_res, sy + 64 * source_res
    )
    dst_transform = Affine(10, 0, dx - 733, 0, -10, dy + 807)
    height, width = 183, 195
    expected = np.zeros((height, width), dtype="uint16")
    actual = np.zeros_like(expected)
    source = np.arange(1, 129**2 + 1, dtype="uint16").reshape(129, 129)
    source[31:36, :] = 0
    source[:, 62:67] = 0
    saw_smaller_window = False
    for y in range(0, 129, 32):
        for x in range(0, 129, 32):
            tile = Window(x, y, min(32, 129 - x), min(32, 129 - y))
            dn = source[y : y + int(tile.height), x : x + int(tile.width)]
            kwargs = dict(
                src_transform=window_transform(tile, src_transform),
                src_crs=src_crs,
                dst_crs=dst_crs,
                src_nodata=0,
                dst_nodata=0,
                resampling=batch.Resampling.nearest,
            )
            full = np.zeros_like(expected)
            reproject(dn, full, dst_transform=dst_transform, **kwargs)
            valid = full > 0
            expected[valid] = full[valid]

            destination = batch.tile_destination(
                tile, src_transform, src_crs, dst_transform, dst_crs, height, width
            )
            if destination is None:
                assert not valid.any()
                continue
            (rows, cols), sub_transform = destination
            view = actual[rows, cols]
            saw_smaller_window |= view.size < actual.size
            sub = np.zeros_like(view)
            reproject(dn, sub, dst_transform=sub_transform, **kwargs)
            # Compare the entire per-tile result, including outside the crop.
            expanded = np.zeros_like(full)
            expanded[rows, cols] = sub
            np.testing.assert_array_equal(expanded, full)
            good = sub > 0
            view[good] = sub[good]

    assert expected.any() and (expected == 0).any()
    assert saw_smaller_window == (dst_crs == src_crs)
    np.testing.assert_array_equal(actual, expected)


def test_tile_queue_replenishes_before_slow_tile_and_preserves_order():
    started = []
    original_started = Event()
    next_started = Event()
    workers = 4

    def tiles():
        for index in range(20):
            started.append(index)
            yield index

    def fetch(index, session):
        if index == 0:
            original_started.set()
            # Request 4 must start while 0 is still in flight. The original
            # four-at-a-time batch would wait for 0 before submitting 4.
            assert next_started.wait(5)
        elif index == workers:
            assert original_started.wait(5)
            assert len(started) <= 2 * workers
            next_started.set()
        return index * 10

    responses = batch.iter_tile_responses(fetch, tiles(), workers)
    assert next(responses) == (0, 0)
    assert len(started) == 2 * workers
    assert list(responses) == [(i, i * 10) for i in range(1, 20)]


def test_tile_workers_reuse_separate_sessions_and_close_them(monkeypatch):
    workers = 4
    first_wave = Barrier(workers, timeout=5)
    per_worker = defaultdict(list)
    sessions = []

    class Session:
        def __enter__(self):
            sessions.append(self)
            self.closed = False
            return self

        def __exit__(self, *exc):
            self.closed = True

    def fetch(index, session):
        if index < workers:
            first_wave.wait()
        assert not session.closed
        per_worker[get_ident()].append(session)
        return index

    monkeypatch.setattr(batch.requests, "Session", Session)
    with closing(batch.iter_tile_responses(fetch, range(20), workers)) as responses:
        assert next(responses) == (0, 0)
        assert next(responses) == (1, 1)
        # Observe more requests than workers before cancelling queued work.
        for index in range(2, workers + 1):
            assert next(responses) == (index, index)
        # Exit early to exercise generator cleanup with work queued.

    assert len(per_worker) == len(sessions) == workers
    assert all(len(set(used)) == 1 for used in per_worker.values())
    assert {used[0] for used in per_worker.values()} == set(sessions)
    assert any(len(used) > 1 for used in per_worker.values())
    assert all(session.closed for session in sessions)


def test_cached_window_reuses_source_tiles_and_restores_original_bounds(tmp_path):
    service = batch.Services(tmp_path)
    directory = tmp_path / "source_tiles"
    service.tile_cache = batch.ProcessTileCache(directory, 100_000)
    scene = {
        "id": "one-scene",
        "properties": {"datetime": "2025-01-06T12:00:00Z"},
        "assets": {"B1": {"proj:shape": [67, 58]}},
    }
    crs = CRS.from_epsg(32618)
    grid = Affine(30, 0, 500000, 0, -30, 4500000)
    values = np.arange(67 * 58, dtype="float32").reshape(67, 58)
    values[32:64, :32] = 0
    source = np.stack([values, values != 0])
    calls = []

    def process(scene, bands, crs, grid, tile, *, session):
        x, y, w, h = map(int, tile.flatten())
        assert x % 32 == y % 32 == 0
        assert w <= 32 and h <= 32
        calls.append(tile)
        pixels = source[:, y : y + h, x : x + w]
        return (pixels if pixels[1].any() else None), 200

    service.process = process
    pixels, received, hits, misses = service.cached_window(
        scene, [1], crs, grid, Window(7, 9, 51, 58), 32, session=None
    )
    np.testing.assert_array_equal(pixels, source[:, 9:, 7:])
    assert (hits, misses, received) == (0, 6, 1200)
    assert len(calls) == 6

    # Reload from disk and read a different basin's window into the same scene.
    service.tile_cache = batch.ProcessTileCache(directory, 100_000)
    pixels, received, hits, misses = service.cached_window(
        scene, [1], crs, grid, Window(24, 21, 26, 38), 32, session=None
    )
    np.testing.assert_array_equal(pixels, source[:, 21:59, 24:50])
    assert (hits, misses, received) == (4, 0, 0)
    assert len(calls) == 6


def test_cdse_session_preserved_through_retry_and_oauth_refresh(monkeypatch, tmp_path):
    service = batch.Services(tmp_path)
    service.oauth = "old"
    service.oauth_until = batch.time.time() + 300
    authenticate = Mock(
        return_value=Mock(
            ok=True, json=lambda: {"access_token": "new", "expires_in": 300}
        )
    )
    monkeypatch.setattr(batch.requests, "request", authenticate)
    monkeypatch.setattr(batch.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("SH_CLIENT_ID", "test-client")
    monkeypatch.setenv("SH_CLIENT_SECRET", "test-secret")
    session = Mock()
    success = Mock(ok=True)
    session.request.side_effect = [
        batch.requests.ReadTimeout("redacted"),
        Mock(ok=False, status_code=401),
        Mock(ok=False, status_code=503),
        success,
    ]

    assert service.process_request({"tile": "test"}, session=session) is success
    authenticate.assert_called_once()
    assert [
        call.kwargs["headers"]["Authorization"]
        for call in session.request.call_args_list
    ] == [
        "Bearer old",
        "Bearer old",
        "Bearer new",
        "Bearer new",
    ]

    session.request.reset_mock(side_effect=True)
    session.request.return_value = Mock(ok=False, status_code=401)
    with pytest.raises(batch.HTTPStatusError, match="CDSE Process API: HTTP 401"):
        service.process_request({"tile": "test"}, session=session)
    assert session.request.call_count == 2


@pytest.mark.parametrize("dst_epsg", [32618, 32619])
def test_discarded_tiles_do_not_change_first_valid_mosaic(monkeypatch, dst_epsg):
    src_crs = CRS.from_epsg(32618)
    dst_crs = CRS.from_epsg(dst_epsg)
    sx, sy = [p[0] for p in transform("EPSG:4326", src_crs, [-72], [43])]
    dx, dy = [p[0] for p in transform("EPSG:4326", dst_crs, [-72], [43])]
    src_transform = Affine(30, 0, sx - 5760, 0, -30, sy + 5760)
    dst_transform = Affine(10, 0, dx - 4173, 0, -10, dy + 3617)
    height, width = 900, 920
    assets = {
        f"B{band}": {
            "proj:code": "EPSG:32618",
            "proj:shape": [384, 384],
            "proj:transform": tuple(src_transform),
        }
        for band in range(1, 12)
    }
    # Valid scene footprint ends before the easternmost tiles. Its STAC
    # polygon is expressed in lon/lat.
    footprint = [
        src_transform * pt for pt in ((0, 0), (225, 0), (225, 384), (0, 384), (0, 0))
    ]
    scene = {
        "id": "fixture",
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                list(
                    zip(*transform(src_crs, "EPSG:4326", *zip(*footprint)), strict=True)
                )
            ],
        },
        "assets": assets,
    }
    calls = []

    class Service:
        def process(self, scene, bands, crs, transform, tile, *, session=None):
            calls.append(tile)
            x, y = int(tile.col_off), int(tile.row_off)
            mask = np.broadcast_to(
                (np.arange(int(tile.width)) + x < 225),
                (int(tile.height), int(tile.width)),
            )
            grid = np.arange(mask.size).reshape(mask.shape)
            return np.stack([grid + band + x + y + 1 for band in bands] + [mask]), 1

    # Existing coverage has varying DN and a gap across the middle of the image.
    existing = np.ones((11, height, width), dtype="uint16")
    existing[:, 324:478, :690] = 0
    # One missing band must prevent the pixel being counted as fully covered.
    existing[-1, 263:327, 391:489] = 0
    real_support = batch.scene_support
    monkeypatch.setattr(batch, "scene_support", lambda *args: None)
    monkeypatch.setattr(batch, "inverse_dn", lambda value, band, mtl: value)
    args = (Service(), scene, {}, dst_crs, dst_transform, height, width, 64, 4)
    baseline = batch.scene_on_grid(*args)
    request_count = len(calls)
    calls.clear()
    monkeypatch.setattr(batch, "scene_support", real_support)
    optimized = batch.scene_on_grid(*args, covered=(existing > 0).all(axis=0))

    assert 0 < len(calls) < request_count
    assert any(int(tile.col_off) < 225 < tile.col_off + tile.width for tile in calls)
    assert all(int(tile.col_off) < 270 for tile in calls)
    expected = existing.copy()
    actual = existing.copy()
    assert batch.first_valid_mosaic(expected, baseline) > 0
    assert batch.first_valid_mosaic(actual, optimized) > 0
    np.testing.assert_array_equal(actual, expected)


def test_batch_overlaps_s1s2_with_serial_landsat_and_upload(tmp_path, monkeypatch):
    names = ["hru_1", "hru_2", "hru_3", "hru_4"]
    prefix = "oss://test/basins"
    (tmp_path / "config.json").write_text('{"layers": {}}')
    (tmp_path / "window_names.txt").write_text("\n".join(names))
    (tmp_path / "done_all").mkdir()
    batch.atomic_json(
        tmp_path / "done_all/hru_2.json", {"oss_prefix": prefix, "s1s2": True}
    )
    release_first = Event()
    first_uploaded = Event()
    refill_started = Event()
    ready = set()
    landsat = []
    uploads = []

    def s1s2(root, name):
        if name == "hru_1":
            assert release_first.wait(timeout=5)
        if name == "hru_4":
            refill_started.set()
            assert first_uploaded.wait(timeout=5)
        ready.add(name)

    def process_landsat(service, root, name, tile_size, max_scenes, workers):
        assert name in ready
        assert workers == 4
        if name == "hru_3":
            assert refill_started.wait(timeout=5)
            release_first.set()
        landsat.append(name)

    def upload(root, name, prefix):
        assert landsat[-1] == name
        if name == "hru_3":
            assert "hru_4" not in ready
            first_uploaded.set()
        uploads.append(name)
        return prefix

    monkeypatch.setattr(batch, "materialize_s1s2", s1s2)
    monkeypatch.setattr(batch, "materialize_landsat", process_landsat)
    monkeypatch.setattr(batch, "upload_window", upload)
    monkeypatch.setattr(
        batch.sys, "argv",
        ["batch", "--root", str(tmp_path), "--s1s2", "--oss-prefix", prefix,
         "--landsat-cache-gib", "0"],
    )
    batch.main()

    assert ready == {"hru_1", "hru_3", "hru_4"}
    assert landsat == uploads
    assert landsat[0] == "hru_3"
    assert sorted(landsat) == ["hru_1", "hru_3", "hru_4"]
    assert len(list((tmp_path / "done_all").glob("*.json"))) == 4


def test_native_m2m_bands_preserve_dn_and_align_to_target_window(tmp_path):
    import rasterio

    crs = CRS.from_epsg(32613)
    source_transform = Affine(30, 0, 500000, 0, -30, 4400000)
    target_transform = source_transform * Affine.translation(1, 1) * Affine.scale(1 / 3)
    paths = {}
    expected = []
    for i, band in enumerate(batch.BANDS, start=1):
        path = tmp_path / f"{band}.tif"
        paths[band] = path
        values = (np.arange(9, dtype="uint16").reshape(3, 3) + 100 * i)
        with rasterio.open(path, "w", driver="GTiff", width=3, height=3, count=1,
                           dtype="uint16", crs=crs, transform=source_transform) as dst:
            dst.write(values, 1)
        expected.append(np.full((3, 3), values[1, 1], dtype="uint16"))

    result = batch.native_scene_on_grid(paths, crs, target_transform, 3, 3)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("failures", [1, 2])
def test_m2m_window_refresh_and_fallback(monkeypatch, failures):
    import rasterio

    service = Mock(native_cache_bytes=42, cached_native_bands=Mock(return_value={}))
    service.native_links.side_effect = [
        {band: f"{attempt}/{band}" for band in batch.BANDS}
        for attempt in range(2)
    ]

    def warp(path, dest, crs, transform):
        attempt, band = path.split("/")
        if int(attempt) < failures:
            raise rasterio.errors.RasterioIOError("read failed")
        dest[:] = int(band[1:])

    monkeypatch.setattr(batch, "warp_native_band", warp)
    fallback = Mock(return_value=np.full((11, 2, 3), 99, dtype="uint16"))
    monkeypatch.setattr(batch, "native_scene_on_grid", fallback)
    grid = (CRS.from_epsg(32613), Affine.identity(), 2, 3)
    data = batch.native_window_on_grid(service, "scene", *grid)
    assert service.native_links.call_count == 2
    if failures == 2:
        service.native_bands.assert_called_once_with("scene", 42)
        fallback.assert_called_once_with(service.native_bands.return_value, *grid)
        assert (data == 99).all()
    else:
        service.native_bands.assert_not_called()
        np.testing.assert_array_equal(data[:, 0, 0], np.arange(1, 12))


def test_landsat_prefetch_only_starts_next_scene(monkeypatch):
    service = Mock(native_window=True, cached_native_bands=Mock(return_value={}))
    prefetch = Mock()
    monkeypatch.setattr(batch, "Services", Mock(return_value=prefetch))
    scenes = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    with closing(batch.landsat_scene_inputs(service, scenes)) as inputs:
        scene, future, start = next(inputs)
        assert scene == scenes[0] and future is None
        start()
        scene, future, _ = next(inputs)
        assert scene == scenes[1]
        assert future.result() is prefetch.native_links.return_value
    prefetch.native_links.assert_called_once_with("b", set(batch.BANDS))


def test_expired_prefetched_links_are_refreshed(monkeypatch):
    from concurrent.futures import Future
    import rasterio

    future = Future()
    future.set_result({band: "expired" for band in batch.BANDS})
    service = Mock(cached_native_bands=Mock(return_value={}))
    service.native_links.return_value = dict.fromkeys(batch.BANDS, "renewed")

    def warp(path, dest, crs, transform):
        if path == "expired":
            raise rasterio.errors.RasterioIOError("HTTP 403")
        dest[:] = 3

    monkeypatch.setattr(batch, "warp_native_band", warp)
    result = batch.native_window_on_grid(
        service, "b", CRS.from_epsg(32613), Affine.identity(), 2, 3, prefetched=future
    )
    service.native_links.assert_called_once_with("b", set(batch.BANDS))
    service.native_bands.assert_not_called()
    assert (result == 3).all()


@pytest.mark.parametrize("cached_names", [["B8"], batch.BANDS])
def test_window_requests_only_uncached_bands(tmp_path, monkeypatch, cached_names):
    cache = tmp_path / "m2m_scenes" / "scene"
    cache.mkdir(parents=True)
    for band in cached_names:
        (cache / f"{band}.tif").touch()

    service = batch.Services(tmp_path)
    missing = set(batch.BANDS) - set(cached_names)
    request = Mock(return_value={band: f"remote/{band}" for band in missing})
    monkeypatch.setattr(service, "native_links", request)

    def warp(path, dest, crs, transform):
        band = str(path).rsplit("/", 1)[-1].removesuffix(".tif")
        assert isinstance(path, batch.Path) == (band in cached_names)
        dest[:] = int(band[1:])

    monkeypatch.setattr(batch, "warp_native_band", warp)
    data = batch.native_window_on_grid(
        service, "scene", CRS.from_epsg(32613), Affine.identity(), 2, 3
    )
    np.testing.assert_array_equal(data[:, 0, 0], np.arange(1, 12))
    if missing:
        request.assert_called_once_with("scene", missing)
    else:
        request.assert_not_called()


def test_native_options_reused_and_refreshed(tmp_path, monkeypatch):
    service = batch.Services(tmp_path)
    monkeypatch.setattr(service, "search_product", Mock(return_value={"entityId": "scene"}))
    ids = iter(["stale", "fresh"])

    def api(endpoint, payload):
        if endpoint == "download-options":
            return [{"secondaryDownloads": [
                {"displayId": "PRODUCT_B8.TIF", "entityId": "band", "id": next(ids)}
            ]}]
        if api.reject and payload["downloads"][0]["productId"] == "stale":
            raise batch.M2MError(endpoint, "INVALID_PRODUCT", "invalid product")
        return {"availableDownloads": [{"entityId": "band", "url": api.url}]}

    api.reject = False
    api.url = "signed-first"
    monkeypatch.setattr(service, "api", api)
    assert service.native_links("PRODUCT", {"B8"}) == {"B8": "signed-first"}
    api.url = "signed-second"
    assert service.native_links("PRODUCT", {"B8"}) == {"B8": "signed-second"}
    assert service.search_product.call_count == 1
    api.reject = True
    assert service.native_links("PRODUCT", {"B8"}) == {"B8": "signed-second"}
    assert service.search_product.call_count == 2
    cached = next(tmp_path.rglob("PRODUCT.json")).read_text()
    assert "fresh" in cached and "signed-" not in cached


@pytest.mark.parametrize("zone", [32618, 32619])
@pytest.mark.parametrize("edge", [False, True])
def test_native_gap_matches_full_mosaic(tmp_path, zone, edge):
    import rasterio

    src = CRS.from_epsg(32618)
    dst = CRS.from_epsg(zone)
    sx, sy = (v[0] for v in transform("EPSG:4326", src, [-72], [43]))
    dx, dy = (v[0] for v in transform("EPSG:4326", dst, [-72], [43]))
    grid = Affine(10, 0, int(dx) - 600, 0, -10, int(dy) + 500)
    paths = {}
    for band in batch.BANDS:
        res = 15 if band == "B8" else 30
        paths[band] = tmp_path / f"{band}.tif"
        tr = Affine(res, 0, int(sx) - res * 64, 0, -res, int(sy) + res * 64)
        with rasterio.open(paths[band], "w", driver="GTiff", count=1, width=128,
                           height=128, dtype="uint16", crs=src, transform=tr) as f:
            f.write(np.arange(128**2, dtype="uint16").reshape(128, 128), 1)
    svc = Mock(cached_native_bands=Mock(return_value=paths))
    args = (svc, "scene", dst, grid, 101, 123)
    full = batch.native_window_on_grid(*args)
    covered = np.ones((101, 123), dtype=bool)
    if edge:
        covered[-1, -1] = False
    else:
        covered[9:64, 21:31] = False
        covered[60:63, 30:99] = False
    cropped = batch.native_window_on_grid(*args, covered=covered)
    if zone == 32618:
        assert not cropped[:, 0, :].any()
    else:
        np.testing.assert_array_equal(cropped, full)
    expected = np.broadcast_to(covered, full.shape).astype("uint16")
    actual = expected.copy()
    assert batch.first_valid_mosaic(expected, full) == (~covered).sum()
    batch.first_valid_mosaic(actual, cropped)
    np.testing.assert_array_equal(actual, expected)
    svc.native_bands.assert_not_called()
    svc.native_links.assert_not_called()


def test_gap_empty_and_full_extent():
    covered = np.ones((5, 7), dtype=bool)
    assert batch.gap_slices(covered) is None
    covered[0, 0] = covered[-1, -1] = False
    assert batch.gap_slices(covered) == (slice(0, 5), slice(0, 7))


@pytest.mark.parametrize("case", ["normal", "failure", "early", "cached"])
def test_cross_period_links(tmp_path, monkeypatch, case):
    directory = tmp_path / "windows/default/test"
    done = directory / "layers/landsat.1"
    done.mkdir(parents=True)
    periods = [[str(i), str(i+1)] for i in range(3)]
    batch.atomic_json(directory / "metadata.json", {
        "bounds": [50000, -450000, 50003, -449997],
        "projection": {"crs": "EPSG:32618", "x_resolution": 10, "y_resolution": -10}})
    batch.atomic_json(directory / "items.json", [
        {"layer_name": "sentinel2_l2a", "group_time_ranges": periods}])
    batch.atomic_json(done / "provenance.json", {
        "protocol": batch.PROTOCOL, "period": periods[1], "scenes": []})
    (done / "completed").touch()
    svc = Mock(native_window=True, native_cache_bytes=1, cache=tmp_path)
    bg = Mock()
    monkeypatch.setattr(batch, "Services", lambda cache: bg)
    svc.cached_native_bands.return_value = {}
    bg.cached_native_bands.return_value = {"B8": "local"} if case == "cached" else {}
    svc.scenes.side_effect = lambda bbox, period: (
        [{"id": "0"}, {"id": "unused"}] if case == "early" and period == periods[0]
        else [{"id": period[0]}])
    bg.scenes.side_effect = svc.scenes.side_effect
    ready = Event()
    both_running = Barrier(2, timeout=3)
    scene_ready = Event()

    def links(product, missing):
        if case == "early":
            both_running.wait()
            if product == "unused":
                scene_ready.set()
        if product == "2":
            ready.set()
            if case == "failure":
                raise RuntimeError("temporary")
        return dict.fromkeys(missing, product)

    bg.native_links.side_effect = links
    seen = []

    def read(service, product, crs, tr, h, w, *, prefetched, start_prefetch, covered):
        seen.append(product)
        if start_prefetch is not None:
            start_prefetch()
        if product == "0":
            assert ready.wait(5)
            if case == "early":
                assert scene_ready.wait(5)
        if product == "2":
            if case == "failure":
                assert prefetched is None
            else:
                assert prefetched.result() == dict.fromkeys(
                    set(batch.BANDS) - bg.cached_native_bands.return_value.keys(), "2")
        return np.ones((11, h, w), dtype="uint16")

    monkeypatch.setattr(batch, "native_window_on_grid", read)
    batch.materialize_landsat(svc, tmp_path, "test", 512, 10, 4)
    assert seen == ["0", "2"]
    assert bg.scenes.call_count == 1
    assert bg.scenes.call_args.args[1] == periods[2]
    assert svc.scenes.call_count == (2 if case == "failure" else 1)


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_header_prefetch_reuse_refresh_and_cleanup(tmp_path, monkeypatch, failures):
    import rasterio

    grid = CRS.from_epsg(32613), Affine(10, 0, 400000, 0, -10, 4100000)
    tif = tmp_path / "sample.tif"
    with rasterio.open(tif, "w", driver="GTiff", width=3, height=2, count=1,
                       dtype="uint16", crs=grid[0], transform=grid[1]) as ds:
        ds.write(np.full((2, 3), 13, dtype="uint16"), 1)
    real_open = rasterio.open
    handles = []
    calls = []
    opened = []
    svc = Mock(native_cache_bytes=42, cached_native_bands=Mock(return_value={"B11": tif}))

    def links(product, missing):
        assert all(ds.closed for ds in handles)
        calls.append(product)
        return {b: f"https://example.invalid/{len(calls)}/{b}" for b in missing}

    def fake_open(path):
        opened.append(path)
        if str(path).endswith("/B7") and len(calls) <= failures:
            raise rasterio.errors.RasterioIOError("expired")
        ds = real_open(tif)
        handles.append(ds)
        return ds

    monkeypatch.setattr(rasterio, "open", fake_open)
    svc.native_links.side_effect = links
    svc.native_bands.return_value = dict.fromkeys(batch.BANDS, tif)
    header = Mock(wraps=batch.open_native_header)
    monkeypatch.setattr(batch, "open_native_header", header)
    data = batch.native_window_on_grid(svc, "scene", *grid, 2, 3)
    assert (data == 13).all()
    assert len(calls) == min(failures + 1, 2)
    assert header.call_count == 6 * len(calls)
    assert len(opened) == 11 * (failures + 1)
    assert all(ds.closed for ds in handles)
    assert svc.native_bands.call_count == int(failures == 2)


def test_basin_halo_thread_isolation_and_asset_offsets(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import json

    fiona = pytest.importorskip("fiona")
    pytest.importorskip("pyproj")
    shp = tmp_path / "basin.shp"
    schema = {"geometry": "Polygon", "properties": {"hru_id": "int"}}
    with fiona.open(shp, "w", driver="ESRI Shapefile", schema=schema, crs="EPSG:32618") as f:
        f.write({"geometry": batch.box(500000, 4100000, 500100, 4100100).__geo_interface__,
                 "properties": {"hru_id": 42}})
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps({"projection": {"crs": "EPSG:32618"},
                                "bounds": [47000, -410100, 50100, -409900],
                                "options": {"hru_id": 42, "halo_px": 48}}))
    keep = batch.basin_block_filter(shp, meta)
    proj = SimpleNamespace(crs=CRS.from_epsg(32618), x_resolution=10, y_resolution=-10)
    blocks = [Window(0, 0, 1024, 100), Window(1024, 0, 10, 100)]

    def check(i):
        # The narrow block's right edge touches the halo exactly at offset zero.
        x = 50000 - 48 - 1034 - i
        return keep(proj, (x, -410050, x+1034, -409950), blocks)

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(check, range(100))) == [blocks[1:]] + [[]] * 99


def test_sentinel_materialize_launcher(monkeypatch):
    import os
    import sys
    from types import SimpleNamespace

    s1 = type("Sentinel1", (), {})
    s2 = type("Sentinel2", (), {})
    cli = Mock()
    monkeypatch.setitem(sys.modules, "rslearn.data_sources.planetary_computer",
                        SimpleNamespace(Sentinel1=s1, Sentinel2=s2))
    monkeypatch.setitem(sys.modules, "rslearn.main", SimpleNamespace(main=cli))
    keep = Mock()
    monkeypatch.setitem(sys.modules, "basin_cdse_batch",
                        SimpleNamespace(basin_block_filter=Mock(return_value=keep)))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["-c", "--halo-input", "scripts", "shp", "meta",
                                      "dataset", "materialize"])
    monkeypatch.setenv("CPL_VSIL_CURL_CHUNK_SIZE", "262144")
    exec(batch.S1S2_MATERIALIZE, {"__name__": "__main__"})
    cli.assert_called_once_with()
    assert sys.argv == ["-c", "dataset", "materialize"]
    assert os.environ["CPL_VSIL_CURL_CHUNK_SIZE"] == "16384"
    for sensor, assets, workers in ((s1, 2, 4), (s2, 8, 1)):
        assert sensor.raster_asset_workers == assets
        assert sensor.READ_WORKERS == workers
        assert sensor.READ_BLOCK_SIZE == 1024
        assert sensor.block_filter is keep


def test_delayed_retry_resume_and_refill(tmp_path, monkeypatch):
    clock = Mock(return_value=100)
    monkeypatch.setattr(batch.time, "time", clock)
    monkeypatch.setattr(batch.time, "sleep", lambda n: setattr(clock, "return_value", clock() + n))
    def read(root, name, shp=None):
        if name == "a" and clock() == 100:
            raise batch.TemporaryFailure("secret")
    monkeypatch.setattr(batch, "materialize_s1s2", read)
    q = batch.WindowRetries(tmp_path, "abc")
    with closing(batch.windows_ready_for_landsat(tmp_path, q, True)) as ready:
        assert sorted([next(ready), next(ready)]) == ["b", "c"]
    assert "secret" not in q.path.read_text()
    q = batch.WindowRetries(tmp_path, ["a"])
    assert list(batch.windows_ready_for_landsat(tmp_path, q, True)) == ["a"]
    assert clock() == 1000
    q.complete("a")
    assert not batch.WindowRetries(tmp_path, []).records


def test_delayed_retry_exhaustion(tmp_path, monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(batch.time, "time", clock)
    monkeypatch.setattr(batch.time, "sleep", lambda n: setattr(clock, "return_value", clock() + n))
    q = batch.WindowRetries(tmp_path, ["a", "b"])
    seen = []
    with pytest.raises(RuntimeError, match="exhausted"):
        for name in batch.windows_ready_for_landsat(tmp_path, q, False):
            seen.append((name, clock()))
            if name == "a":
                q.defer(name, "landsat", batch.TemporaryFailure())
    assert seen == [("a", 0), ("b", 0), ("a", 900), ("a", 2700), ("a", 6300)]
    assert batch.WindowRetries(tmp_path, ["a"]).failed == {"a"}


@pytest.mark.parametrize("msg,exc", [
    ("Request failed response_code=500", batch.TemporaryFailure),
    ("Read failed: No space left on device", batch.subprocess.CalledProcessError),
    ("Bad config", batch.subprocess.CalledProcessError),
])
def test_subprocess_error_classification(msg, exc):
    with pytest.raises(exc):
        batch.run([batch.sys.executable, "-c", f"raise RuntimeError({msg!r})"])


@pytest.mark.parametrize("cut", ["upload", "receipt", "deleted"])
def test_landsat_interrupt_resume(tmp_path, monkeypatch, cut):
    """Exercise the actual period writer and restart at every commit boundary."""
    import json
    from pathlib import Path

    name = "hru_1"
    prefix = "oss://test/periods"
    directory = tmp_path / "windows/default" / name
    layer = directory / "layers/landsat"
    tif = layer / batch.BAND_DIR / "geotiff.tif"
    batch.atomic_json(directory / "metadata.json", {
        "bounds": [50000, -450000, 50003, -449997],
        "projection": {"crs": "EPSG:32618", "x_resolution": 10, "y_resolution": -10}})
    batch.atomic_json(directory / "items.json", [
        {"layer_name": "sentinel2_l2a", "group_time_ranges": [["a", "b"]]}])
    svc = Mock(native_window=False, native_cache_bytes=1)
    svc.scenes.return_value = [{"id": "scene"}]
    read = Mock(return_value=np.ones((11, 3, 3), dtype="uint16"))
    monkeypatch.setattr(batch, "native_scene_on_grid", read)
    remote = {}
    attempts = []
    def oss(command):
        folder = Path(command[2])
        if folder == layer:
            attempts.append(folder)
            if cut == "upload" and len(attempts) == 1:
                raise batch.TemporaryFailure("HTTP 500")
        for path in folder.rglob("*"):
            if path.is_file():
                remote[str(path.relative_to(directory))] = path.read_bytes()

    monkeypatch.setattr(batch, "run", oss)
    def materialize(u):
        with u.producer(name) as enqueue:
            batch.materialize_landsat(svc, tmp_path, name, 512, 20, 4, enqueue=enqueue)

    with batch.PeriodUploads(tmp_path, prefix) as u:
        receipt = u.receipt(name, "landsat")
        if cut == "receipt":
            original = Path.unlink
            def interrupt(path, *args, **kwargs):
                if path == tif:
                    assert receipt.is_file()
                    raise InterruptedError()
                return original(path, *args, **kwargs)
            with monkeypatch.context() as patch:
                patch.setattr(Path, "unlink", interrupt)
                with pytest.raises(InterruptedError):
                    materialize(u)
        elif cut == "upload":
            with pytest.raises(batch.TemporaryFailure):
                materialize(u)
        else:
            materialize(u)
    assert receipt.exists() == (cut != "upload")
    assert tif.exists() == (cut != "deleted")
    with batch.PeriodUploads(tmp_path, prefix) as u:
        materialize(u)
        u.submit(u.finalize, name).result()
    assert len(attempts) == (2 if cut == "upload" else 1)
    assert read.call_count == 1 and not tif.exists()
    manifest = json.loads(remote["upload_manifest.json"])
    assert manifest == [{"path": p, "bytes": len(remote[p])}
                        for p in sorted(remote, key=Path) if p != "upload_manifest.json"]
    with batch.PeriodUploads(tmp_path, "oss://other") as u:
        with pytest.raises(RuntimeError, match="mismatch"):
            materialize(u)
    receipt.unlink()
    with batch.PeriodUploads(tmp_path, prefix) as u:
        with pytest.raises(RuntimeError, match="Missing raster"):
            materialize(u)


def test_sentinel_periods_resume_and_finalize(tmp_path, monkeypatch):
    from pathlib import Path

    name = "hru_1"
    directory = tmp_path / "windows/default" / name
    layers = ["sentinel1", "sentinel2_l2a"]
    batch.atomic_json(directory / "items.json", [
        {"layer_name": layer, "serialized_item_groups": [[]]} for layer in layers])
    synced = []
    threads = set()

    def run(command, on_output=None):
        if command[0] == "ossutil":
            assert "--force" in command
            threads.add(get_ident())
            synced.append(Path(command[2]).name)
        elif on_output:
            for layer in layers:
                folder = directory / "layers" / layer
                if not (folder / "completed").exists():
                    batch.atomic_json(folder / "bands/metadata.json", {})
                    (folder / "bands/geotiff.tif").write_bytes(b"test")
                    (folder / "completed").touch()
                on_output("Completed " + layer)

    monkeypatch.setattr(batch, "run", run)
    with batch.PeriodUploads(tmp_path, "oss://test") as u:
        assert u.jobs.maxsize == 2
        for _ in range(2):
            with u.producer(name) as enqueue:
                batch.materialize_s1s2(tmp_path, name, enqueue=enqueue)
        u.submit(u.finalize, name).result()
    assert synced == layers + [name]
    assert len(threads) == 1 and get_ident() not in threads
    assert not list(directory.rglob("*.tif"))


def test_failure_refills_before_slow_peer_and_restart(tmp_path, monkeypatch):
    from types import SimpleNamespace

    release = Event()
    now = Mock(return_value=10)
    monkeypatch.setattr(batch.time, "time", now)
    names = ["hru_1", "hru_2", "hru_3"]
    args = SimpleNamespace(oss_prefix="oss://test", s1s2=True, cleanup=True,
                           period_uploads=True)
    reads = []

    def read(root, name):
        marker = root / "windows/default" / name / "layers/sentinel1/completed"
        if marker.exists():
            return
        if name == "hru_1":
            assert release.wait(5)
        if name == "hru_2" and now() == 10:
            raise batch.TemporaryFailure("temporary")
        marker.parent.mkdir(parents=True)
        marker.touch()
        reads.append(name)

    monkeypatch.setattr(batch, "materialize_s1s2", read)
    q = batch.WindowRetries(tmp_path, names)
    with closing(batch.windows_ready_for_landsat(tmp_path, q, True)) as ready:
        try:
            assert next(ready) == "hru_3"
            assert q.waiting == {"hru_2": 910}
            batch.atomic_json(tmp_path / "done_all/hru_3.json",
                              {"oss_prefix": args.oss_prefix, "s1s2": True})
        finally:
            release.set()
    # Restart with one fully uploaded, one Sentinel-complete and one deferred.
    q = batch.WindowRetries(tmp_path, batch.pending_windows(tmp_path, names, args))
    assert q.waiting == {"hru_2": 910}
    with closing(batch.windows_ready_for_landsat(tmp_path, q, True)) as ready:
        assert next(ready) == "hru_1"
        now.return_value = 910
        assert next(ready) == "hru_2"
        q.complete("hru_2")
        assert list(ready) == []
    assert reads == ["hru_3", "hru_1", "hru_2"]
    assert not batch.WindowRetries(tmp_path, []).records


def test_completion_order_reserves_only_two_waiting_slots(tmp_path, monkeypatch):
    started = []
    both = Barrier(3, timeout=5)
    def read(root, name):
        started.append(name)
        if name in ("b", "c"):
            both.wait()

    monkeypatch.setattr(batch, "materialize_s1s2", read)
    q = batch.WindowRetries(tmp_path, "abcde")
    with closing(batch.windows_ready_for_landsat(tmp_path, q, True)) as ready:
        assert next(ready) == "a"
        both.wait()
        assert sorted(started) == ["a", "b", "c"]
        assert list(q.fresh) == ["d", "e"]
        assert sorted(ready) == list("bcde")


@pytest.mark.parametrize("case", ["recovered", "denied", "login", "other"])
def test_m2m_http_forbidden(tmp_path, monkeypatch, capsys, case):
    svc = batch.Services(tmp_path)
    monkeypatch.setenv("M2M_USERNAME", "test-user")
    monkeypatch.setenv("M2M_TOKEN", "private-token")
    calls = []
    payload = {"datasetName": "landsat_ot_c2_l1"}
    def request(method, url, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append(endpoint)
        if endpoint == "login-token":
            if case == "login":
                raise batch.HTTPStatusError("login-token", 403)
            value = "private-key-" + str(len(calls))
        else:
            assert kwargs["json"] == payload
            assert kwargs["headers"]["X-Auth-Token"] == "private-key-" + str(len(calls)-1)
            if case == "other":
                raise batch.HTTPStatusError(endpoint, 400)
            if len(calls) == 2 or case == "denied":
                raise batch.HTTPStatusError(endpoint, 403)
            value = {"results": []}
        response = Mock()
        response.json.return_value = {"data": value}
        return response

    monkeypatch.setattr(batch, "http", request)
    if case == "recovered":
        assert svc.api("scene-search", payload) == {"results": []}
    elif case == "other":
        with pytest.raises(batch.HTTPStatusError):
            svc.api("scene-search", payload)
    else:
        with pytest.raises(batch.TemporaryFailure) as exc:
            svc.api("scene-search", payload)
        assert svc.m2m_auth is None
        q = batch.WindowRetries(tmp_path, [])
        q.defer("hru_1", "landsat", exc.value)
        assert q.records["hru_1"]["reason"] == "M2MForbidden"
        assert "hru_1" in batch.WindowRetries(tmp_path, ["hru_1"]).waiting
    expected = {"login": 1, "other": 2}.get(case, 4)
    assert calls == (["login-token", "scene-search"] * 2)[:expected]
    assert "private-" not in capsys.readouterr().out


@pytest.mark.parametrize("prefetch", [False, True])
def test_m2m_denial_never_downloads_full_bands(prefetch):
    service = Mock()
    service.cached_native_bands.return_value = {}
    denied = batch.M2MForbidden("M2M scene-search: HTTP 403")
    service.native_links.side_effect = denied
    future = batch.Future()
    future.set_exception(denied)
    with pytest.raises(batch.M2MForbidden):
        batch.native_window_on_grid(service, "product", None, None, 2, 2,
                                    prefetched=future if prefetch else None)
    assert service.native_links.call_count == int(not prefetch)
    service.native_bands.assert_not_called()


def test_usgs_fallback_selection(tmp_path, monkeypatch):
    svc = batch.Services(tmp_path)
    period = ["2025-02-05T00:00:00+00:00", "2025-03-07T00:00:00+00:00"]
    gt = "LC08_L1GT_021030_20250211_20250215_02_T2"
    tp = gt.replace("L1GT", "L1TP").replace("T2", "T1")
    products = [gt, tp, gt.replace("20250211", "20250307"), gt.replace("L1GT", "L1GS")]
    api = Mock(return_value={"results": [{"displayId": p} for p in products]})
    monkeypatch.setattr(svc, "api", api)
    assert svc.fallback_products((0, 0, 1, 1), period, set()) == [tp, gt]
    assert svc.fallback_products((0, 0, 1, 1), period, {tp}) == [gt]
    assert api.call_args.args[1]["sceneFilter"]["acquisitionFilter"]["end"] == "2025-03-06"


@pytest.mark.parametrize("primary,valid", [(False, True), (True, True), (False, False)])
def test_zero_coverage_fallback(tmp_path, monkeypatch, primary, valid):
    import json
    w = tmp_path / "windows/default/test"
    batch.atomic_json(w / "metadata.json", {
        "bounds": [50000, -450000, 50003, -449997],
        "projection": {"crs": "EPSG:32618", "x_resolution": 10, "y_resolution": -10}})
    batch.atomic_json(w / "items.json", [
        {"layer_name": "sentinel2_l2a", "group_time_ranges": [["a", "b"]]}])
    svc = Mock(native_window=True, native_cache_bytes=1, cache=tmp_path)
    svc.scenes.return_value = [{"id": "empty"}] if primary else []
    gt = "LC08_L1GT_021030_20250211_20250215_02_T2"
    svc.fallback_products.return_value = [gt]
    def read(service, product, *args, **kwargs):
        return np.full((11, 3, 3), int(valid and product == gt), dtype="uint16")
    monkeypatch.setattr(batch, "native_window_on_grid", read)
    if not valid:
        with pytest.raises(batch.TemporaryFailure):
            batch.materialize_landsat(svc, tmp_path, "test", 512, 20, 4)
        assert not (w / "layers/landsat/completed").exists()
        return
    batch.materialize_landsat(svc, tmp_path, "test", 512, 20, 4)
    report = json.loads((w / "landsat_provenance.json").read_text())[0]
    assert report["valid_fraction"] == 1
    assert report["scenes"][0]["processing_level"] == "L1GT"
