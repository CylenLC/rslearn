from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, get_ident
from typing import cast
from unittest.mock import patch

import affine
import numpy as np
import pytest
import rasterio
from planetary_computer import sas
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.vrt import WarpedVRT

from rslearn.config import BandSetConfig, DType, LayerConfig, LayerType
from rslearn.const import WGS84_PROJECTION
from rslearn.data_sources import DataSourceContext
from rslearn.data_sources.planetary_computer import (
    CopDemGlo30,
    Hls2L30,
    Hls2S30,
    LandsatC2L2,
    PlanetaryComputer,
    Sentinel1,
    Sentinel2,
    Sentinel3SlstrLST,
)
from rslearn.data_sources.stac import SourceItem
from rslearn.utils.geometry import Projection, STGeometry
from rslearn.utils.stac import StacAsset, StacItem


def test_cop_dem_glo_30_uses_context_layer_config_band_name() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[BandSetConfig(dtype=DType.FLOAT32, bands=["elevation"])],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = CopDemGlo30(band_name="DEM", context=context)
    assert data_source.asset_bands[CopDemGlo30.DATA_ASSET] == ["elevation"]


def test_cop_dem_glo_30_rejects_multiple_band_sets_in_context() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[
            BandSetConfig(dtype=DType.FLOAT32, bands=["elevation"]),
            BandSetConfig(dtype=DType.FLOAT32, bands=["slope"]),
        ],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    with pytest.raises(ValueError, match="expected a single band set"):
        CopDemGlo30(context=context)


def test_cop_dem_glo_30_rejects_multiple_bands_in_context_band_set() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[
            BandSetConfig(dtype=DType.FLOAT32, bands=["elevation", "slope"]),
        ],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    with pytest.raises(ValueError, match="expected band set to have a single band"):
        CopDemGlo30(context=context)


def test_landsat_c2_l2_defaults_to_reflectance_common_names() -> None:
    data_source = LandsatC2L2()
    assert set(data_source.asset_bands.keys()) == {
        "coastal",
        "blue",
        "green",
        "red",
        "nir08",
        "swir16",
        "swir22",
        "lwir11",
    }
    assert data_source.asset_bands["coastal"] == ["B1"]
    assert data_source.asset_bands["red"] == ["B4"]
    assert data_source.asset_bands["nir08"] == ["B5"]
    assert data_source.asset_bands["lwir11"] == ["B10"]
    assert data_source.query is not None
    assert data_source.query["platform"]["in"] == ["landsat-8", "landsat-9"]


def test_landsat_c2_l2_normalizes_stac_band_name_aliases_from_context() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[
            BandSetConfig(dtype=DType.UINT16, bands=["OLI_B4", "OLI_B5", "TIRS_B10"])
        ],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = LandsatC2L2(context=context)
    assert set(data_source.asset_bands.keys()) == {"red", "nir08", "lwir11"}
    assert data_source.asset_bands["red"] == ["B4"]
    assert data_source.asset_bands["nir08"] == ["B5"]
    assert data_source.asset_bands["lwir11"] == ["B10"]


def test_landsat_c2_l2_accepts_landsat_band_names_from_context() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[BandSetConfig(dtype=DType.UINT16, bands=["B2", "B3", "B4"])],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = LandsatC2L2(context=context)
    assert set(data_source.asset_bands.keys()) == {"blue", "green", "red"}
    assert data_source.asset_bands["blue"] == ["B2"]
    assert data_source.asset_bands["green"] == ["B3"]
    assert data_source.asset_bands["red"] == ["B4"]


def test_landsat_c2_l2_allows_overriding_platform_query() -> None:
    data_source = LandsatC2L2(query={"platform": {"in": ["landsat-8"]}})
    assert data_source.query is not None
    assert data_source.query["platform"]["in"] == ["landsat-8"]


def test_landsat_c2_l2_uses_user_query_unmodified() -> None:
    query = {"eo:cloud_cover": {"lt": 5}}
    data_source = LandsatC2L2(query=query)
    assert data_source.query == query


def test_sentinel2_context_rgb_without_cloud_ranking_uses_visual_only() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[BandSetConfig(dtype=DType.UINT8, bands=["R", "G", "B"])],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = Sentinel2(context=context)
    assert set(data_source.asset_bands.keys()) == {"visual"}


def test_sentinel2_context_rgb_with_scl_ranking_keeps_visual_only() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[BandSetConfig(dtype=DType.UINT8, bands=["R", "G", "B"])],
        compositing_method={
            "class_path": "rslearn.dataset.sentinel2_scl.Sentinel2SCLFirstValid",
            "init_args": {"scl_band": "SCL"},
        },
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = Sentinel2(context=context)
    assert set(data_source.asset_bands.keys()) == {"visual"}


def test_sentinel2_context_rgb_with_omni_ranking_keeps_visual_only() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[BandSetConfig(dtype=DType.UINT8, bands=["R", "G", "B"])],
        compositing_method={
            "class_path": "rslearn.dataset.omni_cloud_mask.OmniCloudMaskFirstValid",
            "init_args": {"red_band": "B04", "green_band": "B03", "nir_band": "B8A"},
        },
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = Sentinel2(context=context)
    assert set(data_source.asset_bands.keys()) == {"visual"}


def test_sentinel2_context_explicit_scoring_bands_are_included() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[
            BandSetConfig(dtype=DType.UINT8, bands=["R", "G", "B"]),
            BandSetConfig(dtype=DType.UINT8, bands=["SCL"]),
            BandSetConfig(dtype=DType.UINT16, bands=["B04", "B03", "B8A"]),
        ],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = Sentinel2(context=context)
    assert set(data_source.asset_bands.keys()) == {"visual", "SCL", "B04", "B03", "B8A"}


def test_sentinel2_get_read_callback_skips_scl_harmonization() -> None:
    data_source = Sentinel2(harmonize=True)
    item = cast(SourceItem, object())

    with patch.object(
        Sentinel2,
        "_get_product_xml",
        side_effect=AssertionError("SCL should not request product XML"),
    ):
        callback = data_source.get_read_callback(item=item, asset_key="SCL")

    assert callback is None


def test_hls2_s30_defaults_to_reflectance_bands() -> None:
    data_source = Hls2S30()
    assert set(data_source.asset_bands.keys()) == set(Hls2S30.DEFAULT_BANDS)


def test_hls2_s30_rejects_unknown_band() -> None:
    with pytest.raises(ValueError, match="unsupported HLS2 S30 band"):
        Hls2S30(band_names=["B01", "NOT_A_BAND"])


def test_hls2_s30_accepts_common_name_aliases() -> None:
    data_source = Hls2S30(band_names=["coastal", "red", "nir"])
    assert set(data_source.asset_bands.keys()) == {"B01", "B04", "B08"}


def test_hls2_l30_defaults_to_reflectance_bands() -> None:
    data_source = Hls2L30()
    assert set(data_source.asset_bands.keys()) == set(Hls2L30.DEFAULT_BANDS)


def test_hls2_l30_accepts_common_name_aliases() -> None:
    data_source = Hls2L30(band_names=["coastal", "red", "nir"])
    assert set(data_source.asset_bands.keys()) == {"B01", "B04", "B05"}


def test_planetary_computer_get_item_by_name_delegates_to_stac_data_source() -> None:
    """Ensure get_item_by_name works and doesn't raise NotImplementedError."""
    data_source = PlanetaryComputer(
        collection_name="sentinel-2-l2a",
        asset_bands={"visual": ["R", "G", "B"]},
    )

    mock_stac_item = StacItem(
        id="test-item-id",
        properties={"datetime": "2024-01-01T00:00:00Z"},
        collection="sentinel-2-l2a",
        bbox=(-122.0, 37.0, -121.0, 38.0),
        geometry={
            "type": "Polygon",
            "coordinates": [
                [[-122, 37], [-121, 37], [-121, 38], [-122, 38], [-122, 37]]
            ],
        },
        assets={
            "visual": StacAsset(
                href="https://example.com/visual.tif",
                title="Visual",
                type="image/tiff",
                roles=["data"],
            )
        },
        time_range=(datetime(2024, 1, 1), datetime(2024, 1, 1)),
    )

    with patch.object(data_source.client, "search", return_value=[mock_stac_item]):
        item = data_source.get_item_by_name("test-item-id")

    assert item.name == "test-item-id"
    assert "visual" in item.asset_urls


def test_sentinel3_slstr_lst_uses_fixed_band() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[BandSetConfig(dtype=DType.FLOAT32, bands=["LST"])],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    data_source = Sentinel3SlstrLST(context=context)
    assert data_source.asset_bands["lst-in"] == ["LST"]
    assert data_source.band_names == ["LST"]


def test_sentinel3_slstr_lst_rejects_non_lst_band_in_context() -> None:
    layer_cfg = LayerConfig(
        type=LayerType.RASTER,
        band_sets=[BandSetConfig(dtype=DType.FLOAT32, bands=["LST_uncertainty"])],
    )
    context = DataSourceContext(layer_config=layer_cfg)

    with pytest.raises(ValueError, match="only supports the LST band"):
        Sentinel3SlstrLST(context=context)


def test_sentinel3_slstr_lst_estimates_pixel_spacing() -> None:
    # Regular 0.01-degree swath: the estimate must be the adjacent-pixel spacing.
    lons, lats = np.meshgrid(10 + 0.01 * np.arange(200), 59 + 0.01 * np.arange(100))
    data_source = Sentinel3SlstrLST()
    assert data_source._estimate_grid_resolution(lons, lats) == pytest.approx(0.01)


def test_sentinel1_refreshes_near_expiry_sas(monkeypatch: pytest.MonkeyPatch) -> None:
    source = Sentinel1(band_names=["vv"])
    base_url = "https://example.blob.core.windows.net/sentinel1/asset.tiff"
    now = datetime.now(UTC)
    stale = f"{base_url}?se={(now + timedelta(minutes=3)).strftime('%Y-%m-%dT%H:%M:%SZ')}&sig=stale"
    fresh = f"{base_url}?se={(now + timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%SZ')}&sig=fresh"
    item = SourceItem("scene", cast(STGeometry, None), {"vv": stale}, {})
    cache_key = f"{sas.Settings.get().sas_url}/example/sentinel1"
    token_cache = {cache_key: object(), "other-container": object()}
    monkeypatch.setattr(sas, "TOKEN_CACHE", token_cache)

    with patch("planetary_computer.sign", side_effect=[stale, fresh]) as sign:
        assert source.get_asset_url(item, "vv") == fresh
        assert [call.args[0] for call in sign.call_args_list] == [stale, base_url]
    assert set(token_cache) == {"other-container"}


@pytest.mark.parametrize("workers", [1, 2])
def test_sentinel1_chunked_read_recovers_expired_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    path = tmp_path / "rtc.tif"
    transform = affine.Affine(0.01, 0, -120, 0, -0.01, 46)
    bounds = (-12001, -4601, -11991, -4594)
    projection = Projection(WGS84_PROJECTION.crs, 0.01, -0.01)
    pixels = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=1,
        dtype="float32",
        crs=projection.crs,
        transform=transform,
        nodata=-999,
    ) as dst:
        dst.write(pixels, 1)

    source = Sentinel1(band_names=["vv"])
    source.READ_BLOCK_SIZE = 4
    source.READ_WORKERS = workers
    resampling = Resampling.bilinear
    expected, expected_nodata = source._read_raster_from_url(
        str(path), projection, bounds, resampling
    )
    expired = "https://example.invalid/first.tiff?se=2000-01-01T00:00:00Z"
    renewed = "https://example.invalid/second.tiff?se=2099-01-01T00:00:00Z"
    active_url = expired
    opens = []
    blocks = []
    threads = set()
    first_read = Barrier(workers, timeout=5)
    open_raster = rasterio.open

    def open_local_raster(url, **kwargs):
        opens.append(url)
        return open_raster(path)

    class SimulatedVRT:
        def __init__(self, *args, **kwargs):
            self.vrt = WarpedVRT(*args, **kwargs)

        def __enter__(self):
            self.vrt.__enter__()
            return self

        def __exit__(self, *args):
            return self.vrt.__exit__(*args)

        def read(self, *, window):
            nonlocal active_url
            thread = get_ident()
            if thread not in threads:
                threads.add(thread)
                first_read.wait()
            offset = (window.col_off, window.row_off)
            if offset == (4, 0) and offset not in blocks:
                blocks.append(offset)
                active_url = renewed
                raise RasterioIOError("Range read failed")
            blocks.append(offset)
            return self.vrt.read(window=window)

    monkeypatch.setattr(source, "get_asset_url", lambda item, key: active_url)
    monkeypatch.setattr(rasterio, "open", open_local_raster)
    monkeypatch.setattr(
        "rslearn.data_sources.planetary_computer.WarpedVRT", SimulatedVRT
    )
    actual, nodata = source._read_asset(
        SourceItem("scene", cast(STGeometry, None), {}, {}),
        "vv",
        projection,
        bounds,
        resampling,
    )
    np.testing.assert_array_equal(actual, expected)
    assert nodata == expected_nodata
    assert len(threads) == workers
    assert opens.count(expired) == workers
    assert renewed in opens
    assert sorted(blocks) == sorted(
        [(0, 0), (4, 0), (4, 0), (8, 0), (0, 4), (4, 4), (8, 4)]
    )


def test_sentinel2_skips_filled_output_block(tmp_path, monkeypatch):
    path = tmp_path / "band.tif"
    projection = Projection(WGS84_PROJECTION.crs, 0.01, -0.01)
    pixels = np.arange(1, 33, dtype=np.uint16).reshape(4, 8)
    with rasterio.open(
        path, "w", driver="GTiff", width=8, height=4, count=1, dtype="uint16",
        crs=projection.crs, transform=affine.Affine(0.01, 0, 0, 0, -0.01, 0),
        nodata=0,
    ) as dst:
        dst.write(pixels, 1)

    source = Sentinel2(assets=["B02"])
    source.READ_BLOCK_SIZE = 4
    monkeypatch.setattr(source, "get_asset_url", lambda *_: str(path))
    from shapely.geometry import box

    item = SourceItem("scene", STGeometry(projection, box(0, 0, 8, 4), None), {}, {})
    filled = np.zeros((4, 8), dtype=bool)
    filled[:, :4] = True
    actual = source.read_raster_with_filled_mask(
        "sentinel2", item, ["B02"], projection, (0, 0, 8, 4),
        Resampling.nearest, filled,
    )
    np.testing.assert_array_equal(actual.array[0, 0, :, 4:], pixels[:, 4:])
    assert not actual.array[0, 0, :, :4].any()
    unmasked = source.read_raster("sentinel2", item, ["B02"], projection, (0, 0, 8, 4))
    np.testing.assert_array_equal(unmasked.array[0, 0], pixels)


@pytest.mark.parametrize("radar", [True, False])
def test_basin_filter_keeps_original_grid_and_skips_empty_asset(tmp_path, monkeypatch, radar):
    projection = Projection(WGS84_PROJECTION.crs, 0.01, -0.01)
    source = Sentinel1(band_names=["vv"]) if radar else Sentinel2(assets=["B02"])
    source.READ_BLOCK_SIZE = 4
    source.skipped_value = -32768 if radar else 0
    path = tmp_path / "source.tif"
    pixels = np.arange(1, 41, dtype=np.float32 if radar else np.uint16).reshape(4, 10)
    with rasterio.open(
        path, "w", driver="GTiff", width=10, height=4, count=1, dtype=pixels.dtype,
        crs=projection.crs, transform=affine.Affine(0.01, 0, 0, 0, -0.01, 0),
        nodata=source.skipped_value,
    ) as dst:
        dst.write(pixels, 1)
    monkeypatch.setattr(source, "get_asset_url", lambda *_: str(path))
    args = (None, "vv" if radar else "B02", projection, (0, 0, 10, 4), Resampling.nearest)
    source.block_filter = lambda p, b, blocks: blocks[1:]
    actual, _ = source._read_asset(*args)
    np.testing.assert_array_equal(actual[0, :, 4:], pixels[:, 4:])
    assert (actual[0, :, :4] == source.skipped_value).all()
    source.block_filter = lambda *_: []
    monkeypatch.setattr(source, "get_asset_url", lambda *_: pytest.fail("unexpected COG read"))
    empty, _ = source._read_asset(*args)
    assert (empty == source.skipped_value).all()
