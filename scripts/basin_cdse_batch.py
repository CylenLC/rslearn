#!/usr/bin/env python3
"""Pipelined S1/S2 and sequential CDSE Landsat L1 materialization and OSS upload.

Requires the rslearn environment plus requests, rasterio, numpy and filelock.
Secrets are read only from environment variables. See basin_cdse_batch.md.
"""

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timedelta
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from queue import Queue
from threading import Lock, Thread, local
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import rasterio
import requests
from urllib3.exceptions import HTTPError as Urllib3HTTPError
from affine import Affine
from filelock import FileLock
from rasterio.warp import Resampling, reproject, transform as transform_points, transform_bounds
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from shapely.errors import GEOSException
from shapely.geometry import Polygon, box, shape


STAC = "https://stac.dataspace.copernicus.eu/v1"
COLLECTION = "landsat-c2-l1-oli-tirs"
M2M = "https://m2m.cr.usgs.gov/api/api/json/stable/"
BANDS = [f"B{i}" for i in range(1, 12)]
BAND_DIR = "_".join(BANDS)
PROTOCOL = "cdse-l1-native-dn-nearest-v1"
TILE_CACHE_VERSION = "process-float32-native-v1"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class HTTPStatusError(RuntimeError):
    def __init__(self, operation, status_code):
        self.status_code = status_code
        super().__init__(f"{operation}: HTTP {status_code}")


def http(method, url, *, operation=None, session=None, **kwargs):
    """Retry transient failures without printing URLs, bodies or credentials."""
    label = operation or urlsplit(url).hostname
    send = session.request if session is not None else requests.request
    for attempt in range(1, 6):
        started = time.monotonic()
        try:
            response = send(method, url, timeout=(20, 180), **kwargs)
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as exc:
            reason = type(exc).__name__
            # urllib3 may wrap a read timeout as requests.ConnectionError.
            for arg in exc.args:
                wrapped = getattr(arg, "reason", arg)
                if type(wrapped).__name__ != "str":
                    reason += f"/{type(wrapped).__name__}"
        else:
            if response.ok:
                return response
            reason = f"HTTP {response.status_code}"
            if response.status_code not in (429, 500, 502, 503, 504):
                raise HTTPStatusError(label, response.status_code)
        message = f"{label}: {reason} after {time.monotonic()-started:.1f}s (attempt {attempt}/5)"
        if attempt == 5:
            raise TemporaryFailure(message) from None
        print(f"Retrying {message}", flush=True)
        time.sleep(min(30, 2 ** (attempt - 1)))


class M2MError(RuntimeError):
    def __init__(self, endpoint, code, message):
        self.code = code
        self.invalid_filter = bool(re.search(
            r"(?:invalid|unknown|not found|does not exist|unrecognized|not valid)",
            f"{code} {message}", re.I,
        )) and bool(re.search(r"filter|metadata field", f"{code} {message}", re.I))
        detail = f"{code} {message}"
        self.invalid_option = bool(
            re.search(r"invalid|unknown|not found|does not exist|not valid", detail, re.I)
            and re.search(r"product|entity|download option", detail, re.I)
        )
        safe_code = code if re.fullmatch(r"[A-Z0-9_]{1,64}", str(code)) else "UNKNOWN"
        super().__init__(f"M2M {endpoint}: {safe_code}")


class ProcessTileCache:
    """Disk cache for validated CDSE source tiles, with a byte limit."""

    def __init__(self, directory, max_bytes):
        self.directory = directory
        self.max_bytes = max_bytes
        directory.mkdir(parents=True, exist_ok=True)
        # The batch lock gives this process exclusive use of the cache. Remove
        # unfinished writes left by a previous interruption.
        for path in directory.glob("*.part"):
            path.unlink(missing_ok=True)
        self.entries = {}
        self.size = 0
        for path in sorted(directory.glob("*.npy"), key=lambda p: p.stat().st_mtime):
            size = path.stat().st_size
            self.entries[path] = size
            self.size += size
        self.lock = Lock()
        self.key_locks = [Lock() for _ in range(64)]
        self.trim()

    def trim(self):
        while self.size > self.max_bytes:
            path = next(iter(self.entries))
            path.unlink(missing_ok=True)
            self.size -= self.entries.pop(path)

    def read(self, key, fetch):
        with self.key_locks[int(key[:4], 16) % len(self.key_locks)]:
            return self._read(key, fetch)

    def _read(self, key, fetch):
        path = self.directory / f"{key}.npy"
        with self.lock:
            try:
                with path.open("rb") as f:
                    pixels = np.load(f, allow_pickle=False)
            except FileNotFoundError:
                pass
            except (ValueError, EOFError):
                path.unlink(missing_ok=True)
                self.size -= self.entries.pop(path, 0)
            else:
                path.touch()
                size = self.entries.pop(path)
                self.entries[path] = size
                return (pixels if pixels.size else None), 0
        pixels, received = fetch()
        # Cache empty, successful responses too; exceptions never reach this point.
        with NamedTemporaryFile(dir=self.directory, suffix=".part", delete=False) as f:
            tmp = Path(f.name)
            try:
                np.save(f, pixels if pixels is not None else np.empty(0, dtype="float32"),
                        allow_pickle=False)
                f.close()
                with self.lock:
                    size = tmp.stat().st_size
                    tmp.replace(path)
                    self.size += size - self.entries.pop(path, 0)
                    self.entries[path] = size
                    self.trim()
            finally:
                tmp.unlink(missing_ok=True)
        return pixels, received


class Services:
    def __init__(self, cache):
        self.cache = cache
        self.m2m_auth = None
        self.oauth = None
        self.oauth_until = 0
        self.oauth_lock = Lock()
        self.tile_cache = None

    def cached_window(self, scene, bands, crs, transform, window, tile_size, *, session):
        """Assemble the original warp input from shared, source-aligned tiles."""
        asset_shape = scene["assets"][f"B{bands[0]}"]["proj:shape"]
        x0, y0, width, height = map(int, window.flatten())
        x1, y1 = x0 + width, y0 + height
        result = None
        received = hits = misses = 0
        for y in range(y0 // tile_size * tile_size, y1, tile_size):
            for x in range(x0 // tile_size * tile_size, x1, tile_size):
                tile = Window(x, y, min(tile_size, asset_shape[1] - x),
                              min(tile_size, asset_shape[0] - y))
                key = hashlib.sha256(json.dumps([
                    TILE_CACHE_VERSION, COLLECTION, scene["id"], scene["properties"]["datetime"],
                    bands, crs.to_string(), list(transform), list(tile.flatten()),
                ]).encode()).hexdigest()
                pixels, size = self.tile_cache.read(
                    key, lambda: self.process(scene, bands, crs, transform, tile, session=session)
                )
                received += size
                hits += size == 0
                misses += size != 0
                if pixels is None:
                    continue
                if result is None:
                    result = np.zeros((len(bands) + 1, height, width), dtype=pixels.dtype)
                left, top = max(x0, x), max(y0, y)
                right = min(x1, x + int(tile.width))
                bottom = min(y1, y + int(tile.height))
                result[:, top-y0:bottom-y0, left-x0:right-x0] = pixels[
                    :, top-y:bottom-y, left-x:right-x
                ]
        return result, received, hits, misses

    def api(self, endpoint, payload):
        renewed = False
        for attempt in range(2):
            try:
                j = self._api_request(endpoint, payload)
            except HTTPStatusError as exc:
                if exc.status_code != 403:
                    raise
                operation = "login-token" if self.m2m_auth is None else endpoint
                self.m2m_auth = None
                if attempt or operation == "login-token":
                    print(f"M2M {operation}: HTTP 403, deferring window", flush=True)
                    raise M2MForbidden(f"M2M {operation}: HTTP 403") from None
                print(f"M2M {endpoint}: HTTP 403, refreshing session once", flush=True)
                renewed = True
                continue
            code = j.get("errorCode")
            if code in ("AUTH_EXPIRED", "AUTH_INVALID", "AUTH_UNAUTHORIZED") and not attempt:
                print(f"Retrying M2M {endpoint} after renewing authentication ({code})", flush=True)
                self.m2m_auth = None
                continue
            if code:
                raise M2MError(endpoint, code, j.get("errorMessage"))
            if renewed:
                print(f"M2M {endpoint}: recovered after HTTP 403", flush=True)
            return j["data"]

    def _api_request(self, endpoint, payload):
        if self.m2m_auth is None:
            j = http("POST", M2M + "login-token", operation="M2M login-token", json={
                "username": os.environ["M2M_USERNAME"],
                "token": os.environ["M2M_TOKEN"],
            }).json()
            if j.get("errorCode") or not j.get("data"):
                raise RuntimeError("M2M login failed; check token and account authorization")
            self.m2m_auth = j["data"]
        return http("POST", M2M + endpoint, operation=f"M2M {endpoint}", json=payload,
                 headers={"X-Auth-Token": self.m2m_auth}).json()

    def product_filter(self, dataset, *, stale=None):
        path = self.cache / "m2m_filters" / f"{dataset}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if path.exists():
                try:
                    cached = json.loads(path.read_text())
                except (ValueError, UnicodeError):
                    cached = None
                if isinstance(cached, str) and cached and cached != stale:
                    return cached
            filters = self.api("dataset-filters", {"datasetName": dataset})
            field = next((x["id"] for x in filters
                          if x["fieldLabel"] == "Landsat Product Identifier L1"), None)
            if not isinstance(field, str) or not field:
                raise RuntimeError(f"M2M product identifier field missing for {dataset}")
            atomic_json(path, field)
            return field

    def search_product(self, dataset, product):
        def search(field):
            result = self.api("scene-search", {
                "datasetName": dataset, "maxResults": 10,
                "sceneFilter": {"metadataFilter": {
                    "filterType": "value", "filterId": field,
                    "operand": "=", "value": product,
                }},
            })
            return [x for x in result.get("results") or [] if x["displayId"] == product]

        field = self.product_filter(dataset)
        try:
            found = search(field)
        except M2MError as exc:
            if not exc.invalid_filter:
                raise
            found = []
        if not found:
            # Some invalid IDs are returned as an empty search rather than an error.
            updated = self.product_filter(dataset, stale=field)
            if updated != field:
                print(f"Retrying M2M scene-search with refreshed field for {dataset}", flush=True)
                found = search(updated)
        if len(found) != 1:
            raise RuntimeError(f"No unique M2M match for {product}")
        return found[0]

    def native_options(self, product, missing, *, rejected=None):
        dataset = "landsat_ot_c2_l1"
        path = self.cache / "m2m_options" / dataset / f"{product}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            try:
                cached = json.loads(path.read_text())["bands"]
                if (cached != rejected and missing <= cached.keys()
                        and all(isinstance(cached[band], dict)
                                and cached[band].get("entityId")
                                and cached[band].get("productId") for band in missing)):
                    print(f"M2M options cache hit {product}", flush=True)
                    return cached, True
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
            found = self.search_product(dataset, product)
            options = self.api("download-options", {
                "datasetName": dataset, "entityIds": [found["entityId"]],
            })
            names = {f"{product}_{band}.TIF": band for band in BANDS}
            bands = {
                names[name]: {"entityId": entry["entityId"], "productId": entry["id"]}
                for option in options for entry in option.get("secondaryDownloads") or []
                if (name := entry["displayId"].upper()) in names
            }
            if not missing <= bands.keys():
                raise RuntimeError(f"M2M download options missing for {product}: {sorted(missing - bands.keys())}")
            atomic_json(path, {"entityId": found["entityId"], "bands": bands})
            return bands, False

    def native_links(self, product, missing):
        options, hit = self.native_options(product, missing)
        try:
            return self.request_native_links(product, missing, options)
        except M2MError as exc:
            if not hit or not exc.invalid_option:
                raise
            print(f"M2M options cache refresh {product}: {exc}", flush=True)
            options, _ = self.native_options(product, missing, rejected=options)
            return self.request_native_links(product, missing, options)

    def request_native_links(self, product, missing, options):
        downloads = {options[band]["entityId"]: band for band in missing}
        label = uuid4().hex
        request = [options[band] for band in sorted(missing)]
        started = time.monotonic()
        result = self.api("download-request", {"label": label, "downloads": request})
        ready = {}

        def collect(items):
            for item in items:
                if item.get("url") and item.get("entityId") in downloads:
                    ready[downloads[item["entityId"]]] = item["url"]

        collect(result.get("availableDownloads") or [])
        for _ in range(30):
            if len(ready) == len(missing):
                break
            time.sleep(5)
            result = self.api("download-retrieve", {"label": label})
            for key in ("available", "requested"):
                collect(result.get(key) or [])
        if ready.keys() != missing:
            raise RuntimeError(f"M2M links missing for {product}: {sorted(missing - ready.keys())}")
        print(f"M2M links {product}: {len(ready)} bands in {time.monotonic()-started:.1f}s",
              flush=True)

        return ready

    def cached_native_bands(self, product):
        directory = self.cache / "m2m_scenes" / product
        paths = {band: directory / f"{band}.tif" for band in BANDS}
        return {band: path for band, path in paths.items() if path.is_file()}

    def native_bands(self, product, max_bytes):
        """Cache complete USGS band files by immutable product identifier."""
        cache = self.cache / "m2m_scenes"
        directory = cache / product
        directory.mkdir(parents=True, exist_ok=True)
        paths = {band: directory / f"{band}.tif" for band in BANDS}
        missing = {band for band, path in paths.items() if not path.exists()}
        reused_bytes = sum(path.stat().st_size for band, path in paths.items()
                           if band not in missing)
        if missing:
            ready = self.native_links(product, missing)

            def download(band):
                path = paths[band]
                tmp = path.with_suffix(".part")
                print(f"Downloading M2M {product} {band}", flush=True)
                try:
                    for attempt in range(3):
                        try:
                            with http("GET", ready[band], operation="M2M band download",
                                      stream=True) as response, tmp.open("wb") as output:
                                shutil.copyfileobj(response.raw, output, length=1024**2)
                                expected = response.headers.get("Content-Length")
                                if expected is not None and output.tell() != int(expected):
                                    raise OSError("Incomplete M2M band download")
                            break
                        except (requests.RequestException, Urllib3HTTPError, OSError) as exc:
                            if attempt == 2:
                                raise RuntimeError(
                                    f"M2M transfer failed for {product} {band}: {type(exc).__name__}"
                                ) from None
                            print(f"Retrying M2M transfer {product} {band}: {type(exc).__name__}", flush=True)
                    with rasterio.open(tmp) as src:
                        if src.count != 1 or src.dtypes != ("uint16",) or src.crs is None:
                            raise RuntimeError(f"Invalid source raster for {product} {band}")
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
            started = time.monotonic()
            order = ["B8", *(band for band in BANDS if band != "B8")]
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(download, (band for band in order if band in missing)))
            print(f"M2M transfer {product}: {time.monotonic()-started:.1f}s", flush=True)
        os.utime(directory, None)
        scenes = sorted((p for p in cache.iterdir() if p.is_dir()),
                        key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in cache.glob("*/*.tif"))
        stats_path = self.cache / "m2m_cache_stats.json"
        stats = (json.loads(stats_path.read_text()) if stats_path.exists()
                 else dict(scene_requests=0, scene_hits=0, reused_bytes=0, downloaded_bytes=0))
        evicted = set(stats.get("evicted_products", []))
        for key in ("evicted_scenes", "evicted_bytes", "redownloaded_scenes", "redownloaded_bytes"):
            stats.setdefault(key, 0)
        if product in evicted and missing:
            size = sum(paths[band].stat().st_size for band in missing)
            stats["redownloaded_scenes"] += 1
            stats["redownloaded_bytes"] += size
            print(f"M2M cache redownload {product}: {size} bytes after eviction", flush=True)
        evicted.discard(product)
        for old in scenes:
            if total <= max_bytes:
                break
            if old != directory:
                size = sum(p.stat().st_size for p in old.glob("*.tif"))
                shutil.rmtree(old)
                total -= size
                if size:
                    evicted.add(old.name)
                    stats["evicted_scenes"] += 1
                    stats["evicted_bytes"] += size
                    print(f"M2M cache evicted {old.name}: {size} bytes", flush=True)
        stats["evicted_products"] = sorted(evicted)
        stats["scene_requests"] += 1
        stats["scene_hits"] += int(not missing)
        stats["reused_bytes"] += reused_bytes
        stats["downloaded_bytes"] += sum(paths[band].stat().st_size for band in missing)
        atomic_json(stats_path, stats)
        rate = stats["scene_hits"] / stats["scene_requests"]
        print(f"M2M cache {product}: reused {len(paths)-len(missing)}/{len(paths)} bands;"
              f" total scene hits {stats['scene_hits']}/{stats['scene_requests']} ({rate:.1%});"
              f" saved {stats['reused_bytes']} bytes;"
              f" downloaded {stats['downloaded_bytes']} bytes", flush=True)
        return paths

    def metadata(self, product):
        directory = self.cache / "mtl" / product
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{product}_MTL.txt"
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                dataset = "landsat_ot_c2_l1"
                found = self.search_product(dataset, product)
                options = self.api("download-options", {
                    "datasetName": dataset, "entityIds": [found["entityId"]],
                })
                entries = [s for o in options for s in o.get("secondaryDownloads") or []
                           if s.get("displayId", "").upper() == product + "_MTL.TXT"]
                if not entries:
                    raise RuntimeError(f"No individual MTL download option for {product}")
                entry = entries[0]
                label = "mtl_" + hashlib.sha256(product.encode()).hexdigest()[:16]
                result = self.api("download-request", {"label": label, "downloads": [{
                    "entityId": entry["entityId"], "productId": entry["id"],
                }]})
                ready = result.get("availableDownloads") or []
                for _ in range(30):
                    if ready:
                        break
                    time.sleep(5)
                    result = self.api("download-retrieve", {"label": label})
                    ready = [x for x in (result.get("available") or []) +
                             (result.get("requested") or []) if x.get("url")]
                if not ready:
                    raise RuntimeError("MTL download not ready after 150 seconds")
                content = http("GET", ready[0]["url"]).text
                self.parse_mtl(content, product)
                tmp = path.with_suffix(".part")
                tmp.write_text(content)
                tmp.replace(path)
            return self.parse_mtl(path.read_text(), product), path

    @staticmethod
    def parse_mtl(text, product):
        values = {k: v.strip().strip('"') for k, v in re.findall(
            r"^\s*([A-Z0-9_]+)\s*=\s*([^\n]+)", text, re.M)}
        if values.get("LANDSAT_PRODUCT_ID") != product:
            raise RuntimeError("MTL product mismatch or non-MTL response")
        required = ["SUN_ELEVATION"]
        for b in range(1, 12):
            prefixes = ("REFLECTANCE_MULT", "REFLECTANCE_ADD") if b < 10 else (
                "RADIANCE_MULT", "RADIANCE_ADD", "K1_CONSTANT", "K2_CONSTANT")
            required += [f"{p}_BAND_{b}" for p in prefixes]
        for key in required:
            float(values[key])
        return values

    def bearer(self, *, rejected=None):
        with self.oauth_lock:
            if time.time() >= self.oauth_until or self.oauth == rejected:
                j = http("POST", "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
                         "protocol/openid-connect/token", data={
                             "grant_type": "client_credentials",
                             "client_id": os.environ["SH_CLIENT_ID"],
                             "client_secret": os.environ["SH_CLIENT_SECRET"],
                         }).json()
                self.oauth = j["access_token"]
                self.oauth_until = time.time() + int(j.get("expires_in", 300)) - 30
            return self.oauth

    def process_request(self, request, *, session=None):
        token = self.bearer()
        for attempt in range(2):
            try:
                return http(
                    "POST", "https://sh.dataspace.copernicus.eu/process/v1",
                    operation="CDSE Process API", json=request, session=session,
                    headers={"Authorization": "Bearer " + token, "Accept": "application/tar"},
                )
            except HTTPStatusError as exc:
                if exc.status_code != 401 or attempt == 1:
                    raise
                print("Retrying CDSE Process API after HTTP 401 with renewed authentication", flush=True)
                token = self.bearer(rejected=token)

    def scenes(self, bbox, period):
        # Cache metadata by exact search extent/time, not signed response URLs.
        query = {"collections": [COLLECTION], "bbox": list(bbox),
                 "datetime": "/".join(period), "limit": 100}
        key = hashlib.sha256(json.dumps(query, sort_keys=True).encode()).hexdigest()
        path = self.cache / "search" / (key + ".json")
        if path.exists():
            return json.loads(path.read_text())
        features = []
        url, method, body = STAC + "/search", "POST", query
        while url:
            j = http(method, url, **({"json": body} if method == "POST" else {})).json()
            features += j.get("features", [])
            links = [x for x in j.get("links", []) if x.get("rel") == "next"]
            if not links:
                break
            link = links[0]
            url, method, body = link["href"], link.get("method", "GET"), link.get("body", query)
        start, end = map(stamp, period)
        features = [x for x in features if x["id"].startswith(("LC08_L1TP_", "LC09_L1TP_"))
                    and start <= stamp(x["properties"]["datetime"]) < end]
        features.sort(key=lambda x: (x["properties"].get("eo:cloud_cover", 100), x["id"]))
        # Prefer newest processing version per satellite/path/row/acquisition.
        latest = {}
        for x in features:
            p = x["id"].split("_")
            identity = tuple(p[:4])
            if identity not in latest or x["id"] > latest[identity]["id"]:
                latest[identity] = x
        features = sorted(latest.values(), key=lambda x: (
            x["properties"].get("eo:cloud_cover", 100), x["id"]))
        atomic_json(path, features)
        return features

    def fallback_products(self, bbox, period, attempted):
        """Search USGS directly for same-period terrain-corrected products."""
        west, south, east, north = bbox
        start, end = map(stamp, period)
        first = start.date().isoformat()
        last = (end - timedelta(microseconds=1)).date().isoformat()
        query = {
            "datasetName": "landsat_ot_c2_l1", "maxResults": 100,
            "sceneFilter": {
                "acquisitionFilter": {"start": first, "end": last},
                "spatialFilter": {"filterType": "mbr",
                                  "lowerLeft": {"longitude": west, "latitude": south},
                                  "upperRight": {"longitude": east, "latitude": north}},
            },
        }
        target = box(*bbox)
        ranked = {}
        while True:
            page = self.api("scene-search", query)
            for item in page.get("results") or []:
                product = item["displayId"]
                if product in attempted or not re.fullmatch(
                    r"LC0[89]_L1(?:TP|GT)_\d{6}_\d{8}_\d{8}_02_T[12]", product
                ):
                    continue
                day = product.split("_")[3]
                if not first.replace("-", "") <= day <= last.replace("-", ""):
                    continue
                footprint = item.get("spatialCoverage")
                area = shape(footprint).intersection(target).area if footprint else 0
                cloud = item.get("cloudCover")
                ranked[product] = ("_L1GT_" in product, product.endswith("_T2"),
                                   -round(area / target.area, 4),
                                   cloud if cloud is not None and cloud >= 0 else 100, product)
            offset = page.get("nextRecord")
            if not offset or int(offset) <= query.get("startingNumber", 1):
                break
            query["startingNumber"] = int(offset)
        return sorted(ranked, key=ranked.get)

    def process(self, scene, bands, crs, transform, window, *, session=None):
        box = window_bounds(window, transform)
        date = stamp(scene["properties"]["datetime"])
        names = [f"B{b:02d}" for b in bands]
        units = ["REFLECTANCE" if b < 10 else "BRIGHTNESS_TEMPERATURE" for b in bands]
        script = """//VERSION=3
function setup(){return {input:[{bands:BANDS,units:UNITS}],mosaicking:"TILE",
output:{id:"default",bands:COUNT,sampleType:"FLOAT32"}};}
function preProcessScenes(c){c.scenes.tiles=c.scenes.tiles.filter(
function(t){return t.landsatOliTirsProductId===PRODUCT;});return c;}
function evaluatePixel(s){return s.length ? VALUES : Array(COUNT).fill(0);}
function updateOutputMetadata(s,i,o){o.userData={scenes:s.tiles};}
""".replace("BANDS", json.dumps(names + ["dataMask"])).replace(
            "UNITS", json.dumps(units + ["DN"])).replace("COUNT", str(len(names) + 1)).replace(
            "PRODUCT", json.dumps(scene["id"])).replace(
            "VALUES", "[" + ",".join("s[0]." + x for x in names + ["dataMask"]) + "]")
        request = {
            "input": {"bounds": {"bbox": list(box), "properties": {
                "crs": f"http://www.opengis.net/def/crs/EPSG/0/{crs.to_epsg()}"}},
                "data": [{"type": "landsat-ot-l1", "dataFilter": {"timeRange": {
                    "from": (date - timedelta(seconds=1)).isoformat(),
                    "to": (date + timedelta(seconds=1)).isoformat()}},
                    "processing": {"upsampling": "NEAREST", "downsampling": "NEAREST"}}]},
            "output": {"width": int(window.width), "height": int(window.height), "responses": [
                {"identifier": "default", "format": {"type": "image/tiff"}},
                {"identifier": "userdata", "format": {"type": "application/json"}}]},
            "evalscript": script,
        }
        response = self.process_request(request, session=session)
        image, metadata = None, None
        with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:*") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name == "default.tif":
                    image = archive.extractfile(member).read()
                elif name == "userdata.json":
                    metadata = json.load(archive.extractfile(member))
        if image is None or metadata is None:
            raise RuntimeError("Process API response missing TIFF or scene provenance")
        ids = [x.get("landsatOliTirsProductId") for x in metadata.get("scenes", [])]
        if not ids:
            return None, len(response.content)
        if set(ids) != {scene["id"]}:
            raise RuntimeError("Process API returned a different scene")
        with rasterio.io.MemoryFile(image) as mem, mem.open() as src:
            expected = rasterio.windows.transform(window, transform)
            if (src.crs != crs or not src.transform.almost_equals(expected)
                    or (src.width, src.height, src.count) != (window.width, window.height, len(bands) + 1)):
                raise RuntimeError("Process API native pixel grid mismatch")
            return src.read(), len(response.content)


def inverse_dn(physical, band, mtl):
    v = lambda key: float(mtl[f"{key}_BAND_{band}"])
    if band < 10:
        return (physical * math.sin(math.radians(float(mtl["SUN_ELEVATION"]))) -
                v("REFLECTANCE_ADD")) / v("REFLECTANCE_MULT")
    radiance = v("K1_CONSTANT") / np.expm1(v("K2_CONSTANT") / physical)
    return (radiance - v("RADIANCE_ADD")) / v("RADIANCE_MULT")


def iter_tile_responses(fetch, tiles, workers):
    """Fetch tiles with one HTTP session per worker, yielding in tile order."""
    tiles = iter(tiles)
    thread_state = local()
    session_lock = Lock()

    def download(tile):
        if not hasattr(thread_state, "session"):
            with session_lock:
                thread_state.session = sessions.enter_context(requests.Session())
        return fetch(tile, thread_state.session)

    # The executor exits before the stack closes sessions, including if the
    # caller aborts while downloads are still in flight.
    with ExitStack() as sessions, ThreadPoolExecutor(max_workers=workers) as executor:
        # At most two requests per worker are queued, in flight, or held for
        # merging. A free worker starts the next queued request immediately.
        pending = deque((tile, executor.submit(download, tile))
                        for tile in islice(tiles, 2 * workers))
        try:
            while pending:
                tile, response = pending.popleft()
                yield tile, response.result()
                next_tile = next(tiles, None)
                if next_tile is not None:
                    pending.append((next_tile, executor.submit(download, next_tile)))
        finally:
            for _, response in pending:
                response.cancel()


def tile_destination(tile, src_transform, src_crs, dst_transform, dst_crs, height, width):
    """Return the output slice and transform used to warp this tile."""
    if src_crs != dst_crs:
        # GDAL approximates nonlinear transforms in chunks. Changing the
        # destination extent can change nearest-neighbor choices across UTM
        # zones, so keep the original warp grid for those tiles.
        return (slice(0, height), slice(0, width)), dst_transform

    # The Landsat and rslearn grids are north-up. Include a one-pixel margin
    # around the source footprint to allow for rounding at tile boundaries.
    box = window_bounds(tile, src_transform)
    window = from_bounds(*box, transform=dst_transform)
    x0 = max(0, math.floor(window.col_off) - 1)
    y0 = max(0, math.floor(window.row_off) - 1)
    x1 = min(width, math.ceil(window.col_off + window.width) + 1)
    y1 = min(height, math.ceil(window.row_off + window.height) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    return (slice(y0, y1), slice(x0, x1)), dst_transform * Affine.translation(x0, y0)


def scene_support(scene, crs):
    """Build a conservative outer bound for the STAC scene footprint."""
    try:
        geometry = shape(scene["geometry"])
        if geometry.geom_type != "Polygon" or not geometry.is_valid or geometry.is_empty:
            return None
        west, south, east, north = geometry.bounds
        if east - west > 10 or north - south > 10:
            return None
        outline = geometry.segmentize(0.02).exterior
        xs, ys = transform_points("EPSG:4326", crs, *outline.xy)
        if not np.isfinite(xs).all() or not np.isfinite(ys).all():
            return None
        # Use a convex envelope and retain tiles near the approximate STAC
        # perimeter. Test in the source CRS, before any destination warp.
        return Polygon(zip(xs, ys)).convex_hull.buffer(1000)
    except (KeyError, TypeError, ValueError, AttributeError, GEOSException, rasterio.errors.RasterioError):
        return None


def tile_already_covered(covered, rows, cols, tile, warp_options, cross_crs):
    """Check whether every target pixel the tile could reach is covered."""
    region = covered[rows, cols]
    if not cross_crs:
        return bool(region.all())
    if not region.any():
        return False
    # A cropped cross-CRS warp can differ from the original. Use the same
    # full-grid warp of a uint16 tile of ones to bound every nonzero output.
    potential = np.zeros(region.shape, dtype="uint16")
    support = np.ones((int(tile.height), int(tile.width)), dtype="uint16")
    reproject(support, potential, **warp_options)
    return not np.any((potential != 0) & ~region)


def scene_on_grid(service, scene, mtl, dst_crs, dst_transform, height, width, tile_size,
                  workers=1, *, covered=None, use_tile_cache=False):
    """Read source-grid tiles; invert before nearest-neighbor reprojection."""
    result = np.zeros((11, height, width), dtype="uint16")
    for group in ([1, 2, 3, 4, 5, 6, 7, 9, 10, 11], [8]):
        asset = scene["assets"][f"B{group[0]}"]
        crs = rasterio.crs.CRS.from_string(asset.get("proj:code") or scene["properties"]["proj:code"])
        transform = Affine(*asset["proj:transform"][:6])
        shape = asset["proj:shape"]
        for b in group:
            other = scene["assets"][f"B{b}"]
            if other["proj:transform"] != asset["proj:transform"] or other["proj:shape"] != shape:
                raise RuntimeError("Source bands in group use different pixel grids")
        bbox = transform_bounds(dst_crs, crs, *rasterio.transform.array_bounds(
            height, width, dst_transform), densify_pts=21)
        w = from_bounds(*bbox, transform=transform)
        x0, y0 = max(0, math.floor(w.col_off)), max(0, math.floor(w.row_off))
        x1, y1 = min(shape[1], math.ceil(w.col_off + w.width)), min(shape[0], math.ceil(w.row_off + w.height))
        tiles = (
            Window(col, row, min(tile_size, x1-col), min(tile_size, y1-row))
            for row in range(y0, y1, tile_size)
            for col in range(x0, x1, tile_size)
        )

        footprint = scene_support(scene, crs)
        skipped = {"outside_scene": 0, "outside_window": 0, "covered": 0}

        def needed_tiles():
            for tile in tiles:
                if footprint is not None and footprint.disjoint(box(*window_bounds(tile, transform))):
                    skipped["outside_scene"] += 1
                    continue
                destination = tile_destination(tile, transform, crs, dst_transform, dst_crs, height, width)
                if destination is None:
                    skipped["outside_window"] += 1
                    continue
                (rows, cols), tile_dst_transform = destination
                warp_options = dict(
                    src_transform=rasterio.windows.transform(tile, transform),
                    src_crs=crs, dst_transform=tile_dst_transform, dst_crs=dst_crs,
                    src_nodata=0, dst_nodata=0, resampling=Resampling.nearest,
                )
                if covered is not None and tile_already_covered(
                    covered, rows, cols, tile, warp_options, crs != dst_crs
                ):
                    skipped["covered"] += 1
                    continue
                yield tile, rows, cols, warp_options

        def fetch(job, session):
            if use_tile_cache:
                return service.cached_window(scene, group, crs, transform, job[0], tile_size,
                                             session=session)
            values, size = service.process(scene, group, crs, transform, job[0], session=session)
            return values, size, 0, 0

        with closing(iter_tile_responses(fetch, needed_tiles(), workers)) as responses:
            for (tile, rows, cols, warp_options), (values, size, hits, misses) in responses:
                col, row = int(tile.col_off), int(tile.row_off)
                print(f"  {scene['id']} bands={group} tile={col},{row} received={size}"
                      f" cache_hits={hits} cache_misses={misses}", flush=True)
                if values is None:
                    continue
                mask = values[-1] > 0
                for index, b in enumerate(group):
                    valid = mask & np.isfinite(values[index])
                    if b >= 10:
                        valid &= values[index] > 0
                    dn = np.zeros(values[index].shape, dtype="uint16")
                    recovered = inverse_dn(values[index][valid].astype("float64"), b, mtl)
                    rounded = np.rint(recovered)
                    if not np.isfinite(rounded).all() or np.any((rounded < 1) | (rounded > 65535)):
                        raise RuntimeError(f"Invalid recovered DN for {scene['id']} B{b}")
                    dn[valid] = rounded.astype("uint16")
                    view = result[b-1, rows, cols]
                    dest = np.zeros_like(view)
                    reproject(dn, dest, **warp_options)
                    good = dest > 0
                    view[good] = dest[good]
        if any(skipped.values()):
            print(f"  {scene['id']} bands={group} skipped={skipped}", flush=True)
    return result


def write_tif(path, array, crs, transform):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", driver="GTiff", height=array.shape[1], width=array.shape[2],
                       count=array.shape[0], dtype=array.dtype, crs=crs, transform=transform,
                       compress="lzw", tiled=True, BIGTIFF="IF_SAFER", nodata=0) as dst:
        dst.write(array)
    tmp.replace(path)


def first_valid_mosaic(mosaic, array):
    """Use a single source scene for all bands at a pixel; preserve earlier scenes."""
    if mosaic.shape != array.shape or mosaic.shape[0] != 11:
        raise ValueError("Expected matching eleven-band arrays")
    valid = (array > 0).all(axis=0) & ~(mosaic > 0).all(axis=0)
    mosaic[:, valid] = array[:, valid]
    return int(valid.sum())


def native_scene_on_grid(paths, crs, transform, height, width):
    """Warp directly from native DN bands to the exact Sentinel window grid."""
    result = np.zeros((len(BANDS), height, width), dtype="uint16")
    for band, dest in zip(BANDS, result, strict=True):
        warp_native_band(paths[band], dest, crs, transform)
    return result


def gap_slices(covered):
    """Bounding rectangle of pixels still missing a complete eleven-band DN."""
    rows = np.flatnonzero(~covered.all(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(~covered.all(axis=0))
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def warp_native_band(path, dest, crs, transform, *, gap=None):
    with (path.result() if isinstance(path, Future) else rasterio.open(path)) as src:
        if src.count != 1 or src.dtypes != ("uint16",) or src.crs is None:
            raise RuntimeError("Unexpected native Landsat band layout")
        # Keep the original GDAL approximation grid across UTM zones.
        if gap is not None and src.crs == crs:
            rows, cols = gap
            transform = transform * Affine.translation(int(cols.start), int(rows.start))
            dest = dest[rows, cols]
        reproject(rasterio.band(src, 1), dest, src_nodata=0, dst_nodata=0,
                  dst_crs=crs, dst_transform=transform, resampling=Resampling.nearest)


def native_read_env():
    return rasterio.Env(
        CPL_VSIL_CURL_CHUNK_SIZE=str(256 * 1024),
        CPL_VSIL_CURL_CACHE_SIZE=str(32 * 1024**2),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_HTTP_TIMEOUT="45",
        GDAL_HTTP_LOW_SPEED_LIMIT="1024", GDAL_HTTP_LOW_SPEED_TIME="25",
    )


def open_native_header(url):
    """Transfer ownership to one reader after opening the remote TIFF."""
    with native_read_env():
        return rasterio.open(url)


def read_native_bands(paths, read):
    """Overlap later remote opens with four band reads, including B8 first."""
    order = ["B8", *(band for band in BANDS if band != "B8")]
    headers = {}
    try:
        with ThreadPoolExecutor(max_workers=2) as opens, ThreadPoolExecutor(max_workers=4) as reads:
            jobs = [reads.submit(read, band, paths[band]) for band in order[:4]]
            for band in order[4:]:
                path = paths[band]
                if isinstance(path, str) and path.startswith(("https://", "http://")):
                    headers[band] = opens.submit(open_native_header, path)
            jobs.extend(reads.submit(read, band, headers.get(band, paths[band]))
                        for band in order[4:])
            for job in jobs:
                job.result()
    finally:
        # Both pools have joined. Close even handles never claimed after an error.
        for future in headers.values():
            if not future.cancelled() and future.exception() is None:
                src = future.result()
                if not src.closed:
                    src.close()
    return len(headers)


def native_window_on_grid(service, product, crs, transform, height, width, *,
                          prefetched=None, start_prefetch=None, covered=None):
    """Try remote native DN reads, refreshing a rejected batch of URLs once."""
    grid = (crs, transform, height, width)
    started = time.monotonic()
    gap = None
    if covered is not None:
        gap = gap_slices(covered)
        if gap is None:
            return np.zeros((len(BANDS), height, width), dtype="uint16")
        rows, cols = gap
        area = (rows.stop - rows.start) * (cols.stop - cols.start)
        print(f"M2M gap {product} target_fraction={area / (height * width):.6f}", flush=True)
    cached = service.cached_native_bands(product)
    if cached:
        os.utime(next(iter(cached.values())).parent, None)
    for attempt in range(2):
        try:
            paths = dict(cached)
            missing = set(BANDS) - paths.keys()
            if missing and attempt == 0 and prefetched is not None:
                paths.update({band: url for band, url in prefetched.result().items()
                              if band in missing})
            missing = set(BANDS) - paths.keys()
            if missing:
                paths.update(service.native_links(product, missing))
            if start_prefetch is not None:
                start_prefetch()
                start_prefetch = None

            result = np.zeros((len(BANDS), height, width), dtype="uint16")

            def read(band, source):
                with native_read_env():
                    dest = result[BANDS.index(band)]
                    if gap is None:
                        warp_native_band(source, dest, crs, transform)
                    else:
                        warp_native_band(source, dest, crs, transform, gap=gap)

            opened = read_native_bands(paths, read)
            print(f"M2M window {product} elapsed={time.monotonic()-started:.1f}s"
                  f" cached_bands={len(cached)}/{len(BANDS)} prefetched_headers={opened}", flush=True)
            return result
        except M2MForbidden:
            raise
        except (RuntimeError, rasterio.errors.RasterioError, KeyError) as exc:
            if attempt == 0:
                print(f"M2M window refresh {product}: {type(exc).__name__}", flush=True)
    print(f"M2M window fallback {product}: using full bands", flush=True)
    return native_scene_on_grid(service.native_bands(product, service.native_cache_bytes), *grid)


def landsat_scene_inputs(service, scenes):
    """Supply at most the next scene's links while the current scene is read."""
    if not getattr(service, "native_window", False) or len(scenes) < 2:
        for scene in scenes:
            yield scene, None, None
        return
    # Keep M2M authentication state independent of foreground link refreshes.
    prefetch_service = Services(service.cache)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = None
        try:
            for index, scene in enumerate(scenes):
                current, pending = pending, None

                def start_next():
                    nonlocal pending
                    if index + 1 < len(scenes):
                        product = scenes[index + 1]["id"]
                        missing = set(BANDS) - service.cached_native_bands(product).keys()
                        if missing:
                            print(f"M2M window prefetch {product}: {len(missing)} missing bands", flush=True)
                            pending = executor.submit(prefetch_service.native_links, product, missing)

                yield scene, current, start_next
        finally:
            if pending is not None:
                pending.cancel()


def prefetch_period(service, bbox, period):
    """Resolve the next period on a separate M2M session without downloading pixels."""
    scenes = service.scenes(bbox, period)
    if not scenes:
        return scenes, {}
    product = scenes[0]["id"]
    missing = set(BANDS) - service.cached_native_bands(product).keys()
    return scenes, service.native_links(product, missing) if missing else {}


def materialize_landsat(service, root, name, tile_size, max_scenes, workers, enqueue=None):
    with ThreadPoolExecutor(max_workers=1) as pool:
        _materialize_periods(service, root, name, tile_size, max_scenes, workers, pool, enqueue)


def _materialize_periods(service, root, name, tile_size, max_scenes, workers, pool, enqueue=None):
    directory = root / "windows" / "default" / name
    meta = json.loads((directory / "metadata.json").read_text())
    items_path = directory / "items.json"
    items = json.loads(items_path.read_text())
    s2 = next(x for x in items if x["layer_name"] == "sentinel2_l2a")
    periods = s2.get("group_time_ranges")
    if not periods or any(p is None for p in periods):
        raise RuntimeError("S2 items.json must contain explicit group_time_ranges")
    projection = meta["projection"]
    crs = rasterio.crs.CRS.from_string(projection["crs"])
    x0, y0, x1, y1 = meta["bounds"]
    height, width = y1-y0, x1-x0
    transform = Affine(projection["x_resolution"], 0, x0*projection["x_resolution"],
                       0, projection["y_resolution"], y0*projection["y_resolution"])
    bbox = transform_bounds(crs, "EPSG:4326", *rasterio.transform.array_bounds(height, width, transform))
    native_cache_bytes = getattr(service, "native_cache_bytes", None)
    report = []
    background = Services(service.cache) if getattr(service, "native_window", False) else None
    pending = None

    def layer(i):
        return directory / "layers" / ("landsat" if i == 0 else f"landsat.{i}")

    for index, period in enumerate(periods):
        layer_dir = layer(index)
        checkpoint = layer_dir / "provenance.json"
        if (layer_dir / "completed").exists():
            saved = json.loads(checkpoint.read_text())
            if saved.get("protocol") != PROTOCOL or saved["period"] != period:
                raise RuntimeError("Landsat output protocol/time mismatch; use a new dataset")
            if enqueue:
                enqueue(layer_dir.name)
            report.append(saved)
            print(f"Skipping completed {name} landsat period {index+1}/{len(periods)}", flush=True)
            continue
        print(f"Materializing {name} landsat period {index+1}/{len(periods)} {period}", flush=True)
        mosaic = np.zeros((11, height, width), dtype="uint16")
        scenes = None
        first_links = None
        if pending is not None:
            expected, future = pending
            pending = None
            if expected == index:
                started = time.monotonic()
                try:
                    scenes, first_links = future.result()
                    print(f"M2M period prefetch {name} {index+1} wait={time.monotonic()-started:.3f}s",
                          flush=True)
                except M2MForbidden:
                    raise
                except Exception as exc:
                    print(f"M2M period prefetch failed: {type(exc).__name__}; retrying inline",
                          flush=True)
            else:
                future.cancel()
        if scenes is None:
            scenes = service.scenes(bbox, period)

        # Independent of the current period's next-scene executor. Only request
        # links here, leaving the four readers and two TIFF openers unchanged.
        if background is not None:
            for j in range(index + 1, len(periods)):
                if not (layer(j) / "completed").exists():
                    pending = j, pool.submit(prefetch_period, background, bbox, periods[j])
                    print(f"M2M next period queued {name} {index+1}->{j+1}", flush=True)
                    break

        used = []
        covered = None
        with closing(landsat_scene_inputs(service, scenes[:max_scenes])) as inputs:
            for position, (scene, prefetched, start_prefetch) in enumerate(inputs):
                if position == 0 and first_links:
                    prefetched = Future()
                    prefetched.set_result(first_links)
                if native_cache_bytes is not None:
                    if getattr(service, "native_window", False):
                        array = native_window_on_grid(
                            service, scene["id"], crs, transform, height, width,
                            prefetched=prefetched, start_prefetch=start_prefetch, covered=covered,
                        )
                    else:
                        paths = service.native_bands(scene["id"], native_cache_bytes)
                        array = native_scene_on_grid(paths, crs, transform, height, width)
                    provenance = {"source": "usgs_m2m_original_dn"}
                else:
                    mtl, path = service.metadata(scene["id"])
                    array = scene_on_grid(service, scene, mtl, crs, transform, height, width,
                                          tile_size, workers, covered=covered,
                                          use_tile_cache=service.tile_cache is not None)
                    provenance = {"mtl_sha256": sha(path), "source": "cdse_recovered_dn"}
                added = first_valid_mosaic(mosaic, array)
                if added:
                    used.append({"id": scene["id"], "pixels": added, **provenance})
                covered = (mosaic > 0).all(axis=0)
                if covered.all():
                    break
        coverage = float((mosaic > 0).all(axis=0).mean())
        fallback = None
        if coverage == 0 and native_cache_bytes is not None:
            attempted = {x["id"] for x in scenes[:max_scenes]}
            fallback = service.fallback_products(bbox, period, attempted)
            print(f"USGS fallback {name} {period}: primary={len(scenes)} "
                  f"additional={len(fallback)}", flush=True)
            for product in fallback[:max_scenes]:
                if getattr(service, "native_window", False):
                    array = native_window_on_grid(service, product, crs, transform,
                                                  height, width, covered=covered)
                else:
                    paths = service.native_bands(product, native_cache_bytes)
                    array = native_scene_on_grid(paths, crs, transform, height, width)
                added = first_valid_mosaic(mosaic, array)
                if added:
                    used.append({"id": product, "pixels": added, "source": "usgs_m2m_original_dn",
                                 "selection": "usgs_zero_coverage_fallback",
                                 "processing_level": product.split("_")[1],
                                 "tier": product.split("_")[-1]})
                covered = (mosaic > 0).all(axis=0)
                coverage = float(covered.mean())
                print(f"USGS fallback {product}: added={added} coverage={coverage:.6f}", flush=True)
                if covered.all():
                    break
        if coverage == 0:
            raise NoLandsatCoverage(f"No valid Landsat data for {name} period {period}; input retained")
        # Partial coverage is recorded; never claim an all-valid period.
        p = {"protocol": PROTOCOL, "period": period, "scenes": used,
             "valid_fraction": coverage, "candidate_count": len(scenes),
             "max_scenes": max_scenes, "resampling": "nearest", "all_bands_grid_m": 10}
        if fallback is not None:
            p["fallback_candidate_count"] = len(fallback)
        raster_dir = layer_dir / BAND_DIR
        write_tif(raster_dir / "geotiff.tif", mosaic, crs, transform)
        atomic_json(raster_dir / "metadata.json", {
            "num_channels": 11, "num_timesteps": 1, "timestamps": [period]})
        atomic_json(checkpoint, p)
        (layer_dir / "completed").touch()
        if enqueue:
            enqueue(layer_dir.name)
        report.append(p)
    # This descriptor supports later raster loading; provenance is retained separately.
    items = [x for x in items if x["layer_name"] != "landsat"]
    groups = [[{"name": s["id"]} for s in p["scenes"]] for p in report]
    items.append({"layer_name": "landsat", "serialized_item_groups": groups,
                  "group_time_ranges": periods, "materialized": True})
    atomic_json(items_path, items)
    atomic_json(directory / "landsat_provenance.json", report)


class TemporaryFailure(RuntimeError):
    """Retryable window failure with no raw URLs or credentials."""


class NoLandsatCoverage(TemporaryFailure):
    """Retry an empty period without publishing missing pixels as observations."""


class M2MForbidden(TemporaryFailure):
    """M2M refused login or refused an API call after session renewal."""


def run(command, on_output=None):
    # Inspect the final diagnostic, not warnings from previously recovered reads.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"}) as proc:
        callback_error = None
        tail = deque(maxlen=12)
        for line in proc.stdout:
            print(line, end="", flush=True)
            if on_output and not callback_error:
                try:
                    on_output(line)
                except Exception as exc:
                    callback_error = exc
            if line.strip():
                tail.append(line[-8192:])
        status = proc.wait()
        if callback_error:
            raise callback_error
    if status:
        details = "".join(tail)
        if status > 0 and not re.search(
            r"No space left|Permission denied|MemoryError|Read-only file system|Disk quota|AccessDenied",
            details, re.I
        ) and re.search(
            r"(?:response_code=|StatusCode[:=] ?)(?:429|5\d\d)|HTTP(?: Error| status code| response code)?[: =]+(?:429|5\d\d)"
            r"|ConnectionError|TimeoutError|ReadTimeout|timed out|Connection reset|Read failed"
            r"|TIFFFillTile:Read error|Temporary failure in name resolution", details, re.I
        ):
            raise TemporaryFailure("remote read or transport error")
        raise subprocess.CalledProcessError(status, command)


class PeriodUploads:
    """One OSS worker shared by both Sentinel producers and Landsat."""

    def __init__(self, root, prefix):
        self.root = root
        self.prefix = prefix.rstrip("/")
        self.jobs = Queue(maxsize=2)
        self.thread = Thread(target=self._worker, name="oss-upload")

    def __enter__(self):
        self.thread.start()
        print("OSS period uploads enabled: 1 worker, queue depth 2", flush=True)
        return self

    def __exit__(self, *args):
        self.jobs.put(None)
        self.thread.join()

    def _worker(self):
        while (job := self.jobs.get()) is not None:
            future, fn, args = job
            try:
                future.set_result(fn(*args))
            except BaseException as exc:
                future.set_exception(exc)

    def submit(self, fn, *args):
        future = Future()
        self.jobs.put((future, fn, args))
        return future

    def receipt(self, name, folder):
        return self.root / "period_uploads" / name / (folder + ".json")

    def remote(self, name):
        return self.prefix + f"/windows/default/{name}/"

    def period(self, name, folder):
        directory = self.root / "windows/default" / name
        path = directory / "layers" / folder
        receipt = self.receipt(name, folder)
        remote = self.remote(name) + f"layers/{folder}/"
        if not (path / "completed").is_file() or any(f.is_symlink() for f in path.rglob("*")):
            raise RuntimeError(f"Unsafe or incomplete period {name}/{folder}")
        files = sorted(f for f in path.rglob("*") if f.is_file())
        tiffs = [f for f in files if f.suffix.lower() in (".tif", ".tiff")]
        metadata = {str(f.relative_to(directory)): sha(f) for f in files if f not in tiffs}
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if (saved["remote"] != remote or saved["protocol"] != PROTOCOL
                    or saved["metadata"] != metadata or not saved["tiffs"]):
                raise RuntimeError(f"Period upload record mismatch: {name}/{folder}")
            for f in tiffs:
                if saved["tiffs"].get(str(f.relative_to(directory))) != f.stat().st_size:
                    raise RuntimeError("Local raster differs from upload record")
        else:
            if len(tiffs) != 1 or any(f.stat().st_size == 0 or not (f.parent / "metadata.json").is_file()
                                for f in tiffs):
                raise RuntimeError(f"Missing raster or metadata: {name}/{folder}")
            saved = dict(remote=remote, protocol=PROTOCOL, metadata=metadata,
                         tiffs={str(f.relative_to(directory)): f.stat().st_size for f in tiffs})
            with stage_timing(name, "oss_period_" + folder):
                run(["ossutil", "sync", str(path) + "/", remote, "--force", "--job", "1", "--parallel", "1"])
                atomic_json(receipt, saved)
        for f in tiffs:
            f.unlink()
        print("OSS period ready", name, folder, flush=True)

    @contextmanager
    def producer(self, name):
        pending = deque()
        seen = set()

        def enqueue(folder):
            if folder in seen:
                return
            while pending and pending[0].done():
                pending.popleft().result()
            seen.add(folder)
            pending.append(self.submit(self.period, name, folder))

        try:
            yield enqueue
        finally:
            # No outstanding deletes may race a retry, even on a failed download.
            wait(pending)
            for future in pending:
                future.result()

    def finalize(self, name):
        directory = self.root / "windows/default" / name
        layers = directory / "layers"
        sizes = {}
        for folder in layers.iterdir():
            if not folder.is_dir():
                raise RuntimeError(f"Unexpected layer entry: {folder.name}")
            record = json.loads(self.receipt(name, folder.name).read_text())
            if record["remote"] != self.remote(name) + f"layers/{folder.name}/":
                raise RuntimeError("Period destination mismatch")
            sizes.update(record["tiffs"])
        if not sizes or any(layers.rglob("*.tif")):
            raise RuntimeError("Incomplete period uploads")
        return upload_window(self.root, name, self.prefix, sizes)


def upload_window(root, name, prefix, uploaded=None):
    directory = root / "windows" / "default" / name
    sentinel_uploaded = (root / "done_s1s2" / (name + ".json")).exists()
    manifest_name = "landsat_upload_manifest.json" if sentinel_uploaded else "upload_manifest.json"
    files = sorted(p for p in directory.rglob("*") if p.is_file()
                   and p.name not in {"upload_manifest.json", "landsat_upload_manifest.json"})
    if any(p.is_symlink() for p in directory.rglob("*")):
        raise RuntimeError("Refusing cleanup of a window containing symlinks")
    sizes = {str(p.relative_to(directory)): p.stat().st_size for p in files}
    sizes.update(uploaded or {})
    records = [{"path": key, "bytes": sizes[key]} for key in sorted(sizes, key=Path)]
    manifest = directory / manifest_name
    atomic_json(manifest, records)
    remote = prefix.rstrip("/") + f"/windows/default/{name}/"
    # Always sync the updated descriptor, even if the previous Sentinel-only
    # descriptor happened to have the same size.
    options = ["--force", "--job", "1", "--parallel", "1"] if uploaded else []
    run(["ossutil", "sync", str(directory) + "/", remote, *options])
    if sentinel_uploaded:
        run(["ossutil", "cp", "--force", str(directory / "items.json"), remote + "items.json"])
    return remote


# Each window has its own GDAL process with eight block readers per sensor.
S1S2_MATERIALIZE = """\
import os
import sys

os.environ["CPL_VSIL_CURL_CHUNK_SIZE"] = "16384"
from rslearn.data_sources.planetary_computer import Sentinel1, Sentinel2
from rslearn.main import main

if sys.argv[1] == "--halo-input":
    _, module_dir, shp, metadata = sys.argv[1:5]
    del sys.argv[1:5]
    sys.path.insert(0, module_dir)
    from basin_cdse_batch import basin_block_filter
    keep = basin_block_filter(shp, metadata)
    Sentinel1.block_filter = Sentinel2.block_filter = staticmethod(keep)
    Sentinel1.skipped_value = -32768
    print("Enabled 480 m basin halo block filtering", flush=True)

for source, assets, readers in ((Sentinel1, 2, 4), (Sentinel2, 8, 1)):
    source.READ_BLOCK_SIZE = 1024
    source.READ_WORKERS = readers
    source.raster_asset_workers = assets
    print(f"{source.__name__}: {assets} assets x {readers} readers, 1024 px blocks, 16 KiB Range", flush=True)

if __name__ == "__main__":
    main()
"""


@contextmanager
def stage_timing(name, stage):
    started = time.time()
    tick = time.monotonic()
    status = "ok"
    print("BATCH_STAGE " + json.dumps({
        "pid": os.getpid(), "window": name, "stage": stage,
        "event": "start", "unix_time": started,
    }), flush=True)
    try:
        yield
    except BaseException:
        status = "failed"
        raise
    finally:
        print("BATCH_STAGE " + json.dumps({
            "pid": os.getpid(), "window": name, "stage": stage,
            "event": "end", "unix_time": time.time(),
            "seconds": round(time.monotonic() - tick, 3), "status": status,
        }), flush=True)


def basin_block_filter(shp, metadata):
    """Project one basin before starting asset threads. Never share GEOS objects."""
    import fiona
    import pyproj
    import shapely
    from functools import lru_cache

    meta = json.loads(Path(metadata).read_text())
    options = meta["options"]
    crs = pyproj.CRS(meta["projection"]["crs"])
    if options["halo_px"] != 48 or not crs.utm_zone:
        raise ValueError("Expected CAMELS UTM window with 48 pixel halo")
    with fiona.open(shp) as src:
        project = pyproj.Transformer.from_crs(src.crs_wkt, crs, always_xy=True)
        feature = next(f for f in src if int(f.properties["hru_id"]) == int(options["hru_id"]))
        geom = shapely.transform(shape(feature.geometry), project.transform, interleaved=False)
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("Expected a nonempty polygonal basin")
    left, top, right, bottom = meta["bounds"]
    x, y, X, Y = geom.bounds
    if min(x-left*10, -top*10-Y, right*10-X, y+bottom*10) < 479.999:
        raise ValueError("Window does not contain the basin and its 480 m halo")
    wkb = geom.wkb
    epsg = crs.to_epsg()

    @lru_cache(maxsize=64)
    def intersects(x0, y0, blocks):
        # Concurrent cache misses each own their geometry and prepared index.
        local_geom = shapely.from_wkb(wkb)
        shapely.prepare(local_geom)
        return tuple(shapely.dwithin(local_geom, shapely.box(
            (x0+x)*10, -(y0+y+h)*10, (x0+x+w)*10, -(y0+y)*10,
        ), 480.001) for x, y, w, h in blocks)

    def keep(projection, bounds, blocks):
        if (projection.crs.to_epsg() != epsg or projection.x_resolution != 10
                or projection.y_resolution != -10):
            raise ValueError("Asset projection differs from the 10 m basin grid")
        key = tuple((b.col_off, b.row_off, b.width, b.height) for b in blocks)
        flags = intersects(bounds[0], bounds[1], key)
        return [b for b, use in zip(blocks, flags, strict=True) if use]

    return keep


def materialize_s1s2(root, name, basin_shp=None, enqueue=None):
    uploaded = root / "done_s1s2" / (name + ".json")
    if uploaded.exists():
        print("S1/S2 already uploaded:", name, flush=True)
        return
    print("Preparing S1/S2:", name, flush=True)
    directory = root / "windows/default" / name
    def scan(line):
        if enqueue and ("Completed " in line or "Skipping completed " in line):
            for marker in (directory / "layers").glob("sentinel*/completed"):
                enqueue(marker.parent.name)

    for stage in ("prepare", "materialize"):
        launcher = [sys.executable, "-m", "rslearn.main"]
        if stage == "materialize":
            launcher = [sys.executable, "-c", S1S2_MATERIALIZE]
            if basin_shp:
                launcher.extend(["--halo-input", str(Path(__file__).resolve().parent),
                                 str(basin_shp), str(directory / "metadata.json")])
        with stage_timing(name, f"s1s2_{stage}"):
            run([*launcher, "dataset", stage, "--root", str(root), "--window", name,
                 "--group", "default", "--enabled-layers", "sentinel1,sentinel2_l2a",
                 "--workers", "0", "--no-ignore-errors", "--retry-max-attempts", "5",
                 "--retry-backoff-seconds", "5"], on_output=scan if enqueue else None)
    layers = {
        layer["layer_name"]: layer["serialized_item_groups"]
        for layer in json.loads((directory / "items.json").read_text())
    }
    for layer in ("sentinel1", "sentinel2_l2a"):
        groups = layers.get(layer)
        if not groups:
            raise RuntimeError(f"{name} S1/S2 stage has no item groups: {layer}")
        for index in range(len(groups)):
            folder = layer if index == 0 else f"{layer}.{index}"
            if not (directory / "layers" / folder / "completed").exists():
                raise RuntimeError(f"{name} S1/S2 stage incomplete: {folder}")
            if enqueue:
                enqueue(folder)
    print("Completed S1/S2:", name, flush=True)


def pending_windows(root, names, args):
    for name in dict.fromkeys(names):
        if not name:
            continue
        if not re.fullmatch(r"(?:hru|basin)_[0-9]+", name):
            raise RuntimeError("Unexpected window name")
        directory = root / "windows/default" / name
        if directory.is_symlink() or any(p.is_symlink() for p in directory.rglob("*")):
            raise RuntimeError("Input contains symlinks; use independent local metadata and files")
        done = root / "done_all" / (name + ".json")
        if done.exists():
            record = json.loads(done.read_text())
            if record["oss_prefix"] != args.oss_prefix:
                raise RuntimeError("Completed marker belongs to a different OSS destination")
            if args.s1s2 and not record.get("s1s2"):
                raise RuntimeError("Existing marker covers Landsat only; use a separate combined output dataset")
            if args.cleanup and (directory / "layers").exists():
                shutil.rmtree(directory / "layers")
            print("Already uploaded:", name, flush=True)
            continue
        s1s2_marker = root / "done_s1s2" / (name + ".json")
        if args.s1s2 and s1s2_marker.exists():
            record = json.loads(s1s2_marker.read_text())
            if record["oss_prefix"] != args.oss_prefix:
                raise RuntimeError("S1/S2 upload marker belongs to a different OSS destination")
        receipts = root / "period_uploads" / name
        if receipts.exists():
            if not args.period_uploads:
                raise RuntimeError("Partial period uploads exist; resume with --period-uploads")
            for record in receipts.glob("*.json"):
                folder = directory / "layers" / record.stem
                if not (folder / "completed").is_file():
                    raise RuntimeError(f"Missing period checkpoint for {record}")
                expected = args.oss_prefix.rstrip("/") + f"/windows/default/{name}/layers/{record.stem}/"
                if json.loads(record.read_text())["remote"] != expected:
                    raise RuntimeError("Period destination mismatch")
        yield name


RETRY_DELAYS = (900, 1800, 3600)
TRANSIENT = (TemporaryFailure, requests.Timeout, requests.ConnectionError,
             requests.exceptions.ChunkedEncodingError)


class WindowRetries:
    """Keep due times through restarts, including while a retry is in flight."""

    def __init__(self, root, pending):
        self.path = root / "window_retries.json"
        self.records = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.fresh = deque()
        self.waiting = {}
        self.failed = set()
        for name in pending:
            record = self.records.get(name)
            if record is None:
                self.fresh.append(name)
            elif record["due"] is None:
                self.failed.add(name)
            else:
                self.waiting[name] = record["due"]

    def defer(self, name, stage, exc):
        attempt = self.records.get(name, {}).get("failures", 0) + 1
        due = None
        if attempt <= len(RETRY_DELAYS):
            due = time.time() + RETRY_DELAYS[attempt - 1]
            self.waiting[name] = due
        else:
            self.failed.add(name)
        self.records[name] = dict(failures=attempt, due=due, stage=stage, reason=type(exc).__name__)
        atomic_json(self.path, self.records)
        print("WINDOW_RETRY", name, self.records[name], flush=True)

    def complete(self, name):
        if self.records.pop(name, None) is not None:
            atomic_json(self.path, self.records)

    def take(self):
        due = min(self.waiting, key=self.waiting.get, default=None)
        if due and self.waiting[due] <= time.time():
            del self.waiting[due]
            return due
        if self.fresh:
            return self.fresh.popleft()
        return None


def windows_ready_for_landsat(root, queue, include_s1s2, basin_shp=None, uploads=None):
    def materialize(name):
        if include_s1s2:
            if uploads:
                with uploads.producer(name) as enqueue:
                    return materialize_s1s2(root, name, basin_shp, enqueue)
            if basin_shp:
                return materialize_s1s2(root, name, basin_shp)
            return materialize_s1s2(root, name)

    # Reserve a queue entry at submission, so both running jobs can finish
    # while Landsat is busy without blocking a callback (including on close).
    capacity = 2 if include_s1s2 else 1
    completed = Queue(maxsize=capacity)
    outstanding = 0
    if include_s1s2:
        print("Sentinel completion-order scheduling enabled, capacity 2", flush=True)

    with ThreadPoolExecutor(max_workers=capacity) as executor:
        def fill():
            nonlocal outstanding
            while outstanding < capacity and (name := queue.take()) is not None:
                outstanding += 1
                future = executor.submit(materialize, name)
                future.add_done_callback(
                    lambda job, window=name: completed.put_nowait((window, job))
                )

        while True:
            fill()
            if not outstanding:
                if not queue.waiting:
                    break
                time.sleep(max(0, min(queue.waiting.values()) - time.time()))
                continue
            # The next window is unknown until a worker finishes.
            with stage_timing("next_ready", "wait_s1s2"):
                name, job = completed.get()
            outstanding -= 1
            try:
                job.result()
            except TRANSIENT as exc:
                queue.defer(name, "s1s2", exc)
                continue
            # Start the replacement before serial Landsat processing.
            fill()
            yield name
    if queue.failed:
        raise RuntimeError(f"Retries exhausted for {sorted(queue.failed)}. See {queue.path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--oss-prefix", help="New isolated oss:// prefix; omit for local validation")
    parser.add_argument("--window", help="One window; otherwise read window_names.txt")
    parser.add_argument("--basin-shp", type=Path, help="Skip Sentinel blocks outside the 480 m basin halo")
    parser.add_argument("--s1s2", action="store_true", help="Run existing rslearn prepare/materialize first")
    parser.add_argument("--landsat-m2m", action="store_true", help="Download native Level-1 bands via USGS M2M")
    parser.add_argument("--cleanup", action="store_true", help="Remove local layers only after successful upload")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--max-scenes", type=int, default=20)
    parser.add_argument("--landsat-workers", type=int, default=4, help="Concurrent CDSE tile requests")
    parser.add_argument("--landsat-cache-gib", type=float, default=16,
                        help="Shared Landsat cache size in GiB (0 disables reuse across uploads with --cleanup)")
    parser.add_argument("--landsat-m2m-window", action="store_true")
    parser.add_argument("--period-uploads", action="store_true",
                        help="Upload each completed period and reclaim its local TIFF")
    args = parser.parse_args()
    if args.period_uploads and not (args.cleanup and args.oss_prefix and args.s1s2):
        parser.error("--period-uploads requires --cleanup --oss-prefix --s1s2")
    if args.landsat_m2m_window and not args.landsat_m2m:
        parser.error("--landsat-m2m-window requires --landsat-m2m")
    if args.landsat_workers < 1:
        parser.error("--landsat-workers must be positive")
    if not math.isfinite(args.landsat_cache_gib) or args.landsat_cache_gib < 0:
        parser.error("--landsat-cache-gib must be finite and nonnegative")
    if args.cleanup and not args.oss_prefix:
        parser.error("--cleanup requires --oss-prefix")
    if args.tile_size < 16 or args.tile_size > 2500:
        parser.error("tile-size must be between 16 and 2500")
    root = args.root.resolve()
    if root.is_relative_to(Path("/mnt")):
        raise RuntimeError("Use a local dataset root, not an OSS mount")
    for sub in ("done_all", "cache/landsat_cdse"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    names = [args.window] if args.window else (root / "window_names.txt").read_text().splitlines()
    service = Services(root / "cache/landsat_cdse")
    with FileLock(str(root / "batch_all.lock"), timeout=0):
        config = json.loads((root / "config.json").read_text())
        wanted = {"type": "raster", "band_sets": [{"bands": BANDS, "dtype": "uint16", "nodata_value": 0}]}
        old = config["layers"].get("landsat")
        if old and old != wanted:
            raise RuntimeError("Existing landsat config differs. Use an isolated dataset and remove its old landsat layer config first.")
        config["layers"]["landsat"] = wanted
        atomic_json(root / "config.json", config)
        if args.landsat_m2m:
            service.native_cache_bytes = int(args.landsat_cache_gib * 2**30)
            service.native_window = args.landsat_m2m_window
        elif args.landsat_cache_gib:
            service.tile_cache = ProcessTileCache(
                service.cache / "source_tiles", int(args.landsat_cache_gib * 2**30)
            )
        pending = WindowRetries(root, pending_windows(root, names, args))
        with ExitStack() as stack:
            uploads = stack.enter_context(PeriodUploads(root, args.oss_prefix)) if args.period_uploads else None
            ready = stack.enter_context(closing(windows_ready_for_landsat(
                root, pending, args.s1s2, args.basin_shp, uploads)))
            for name in ready:
                directory = root / "windows/default" / name
                done = root / "done_all" / (name + ".json")
                print("Processing:", name, flush=True)
                stage = "landsat"
                try:
                    with stage_timing(name, stage):
                        params = (service, root, name, args.tile_size, args.max_scenes, args.landsat_workers)
                        if uploads:
                            with uploads.producer(name) as enqueue:
                                materialize_landsat(*params, enqueue=enqueue)
                        else:
                            materialize_landsat(*params)
                    if args.oss_prefix:
                        stage = "oss_upload"
                        with stage_timing(name, stage):
                            if uploads:
                                remote = uploads.submit(uploads.finalize, name).result()
                            else:
                                remote = upload_window(root, name, args.oss_prefix)
                except TRANSIENT as exc:
                    pending.defer(name, stage, exc)
                    continue
                if args.oss_prefix:
                    atomic_json(done, {"protocol": PROTOCOL, "oss_prefix": args.oss_prefix,
                                       "remote": remote, "s1s2": args.s1s2,
                                       "upload_check": "ossutil_sync_exit_status"})
                    if args.cleanup:
                        with stage_timing(name, "cleanup"):
                            shutil.rmtree(directory / "layers")
                            if args.landsat_m2m and not args.landsat_cache_gib:
                                cache = service.cache / "m2m_scenes"
                                if cache.exists():
                                    shutil.rmtree(cache)
                pending.complete(name)
                print("Completed:", name, flush=True)


if __name__ == "__main__":
    main()
