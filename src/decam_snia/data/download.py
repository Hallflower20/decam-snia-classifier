"""Download DES-SN5YR raw products from GitHub (``main`` + tag ``1.3``) and Zenodo ``12720778``.

Engineering rules (``docs/ARCHITECTURE.md`` §2.1):

* Idempotent atomic downloads: stream into ``<path>.tmp``, verify (non-empty, gzip
  integrity, optional expected size, ZIP CRC32), then ``os.replace`` into place.
* Every file's ``url``, ``bytes`` and ``sha256`` is recorded in
  ``data/raw/download_manifest.json``; re-runs re-hash existing files and compare against the
  manifest SHA-256 (a mismatch triggers a re-download).
* Zenodo requests MUST send ``User-Agent: generic-client`` (browser UAs get HTTP 403).
* Zenodo members are read through :class:`HttpRangeFile`, a seekable ``io.RawIOBase`` backed by
  HTTP ``Range`` requests, so ``zipfile`` only pulls the central directory plus the requested
  members instead of the full 1.53 GB archive.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
import re
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import requests

log = logging.getLogger(__name__)

USER_AGENT = "generic-client"
HEADERS = {"User-Agent": USER_AGENT}

GITHUB_RAW = "https://raw.githubusercontent.com/des-science/DES-SN5YR"
GITHUB_MAIN = f"{GITHUB_RAW}/main"
GITHUB_TAG = f"{GITHUB_RAW}/1.3"
ZENODO_RECORD = "12720778"
ZENODO_ZIP_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/DES-SN5YR-1.2.zip/content"

SIM_SHARD_IA = "PIP_D5YR_SIM_V2_DATADESSIM_4D_P21-0001"
SIM_SHARD_NONIA = "PIP_D5YR_SIM_V2_DATADESSIM_CC-0001"

MANIFEST_NAME = "download_manifest.json"
CHUNK = 1 << 20


@dataclass(frozen=True)
class RawFile:
    """One raw product: local path (relative to ``raw_dir``), primary URL, optional Zenodo fallback."""

    rel_path: str
    url: str
    zip_suffix: str | None = None  # path suffix of the matching member inside DES-SN5YR-1.2.zip
    expected_bytes: int | None = None  # documented size (soft check: warn on mismatch)
    expected_rows: int | None = None  # documented data-row count (informational)
    description: str = ""


MAIN_FILES: tuple[RawFile, ...] = (
    RawFile(
        "main/DES-SN5YR_DES_HEAD.FITS.gz",
        f"{GITHUB_MAIN}/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz",
        expected_bytes=3_249_096,
        expected_rows=19_706,
        description="SNANA HEAD table (19,706 objects)",
    ),
    RawFile(
        "main/DES-SN5YR_DES_PHOT.FITS.gz",
        f"{GITHUB_MAIN}/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_PHOT.FITS.gz",
        expected_bytes=66_106_516,
        expected_rows=1_798_736,
        description="SNANA PHOT table (SMP photometry)",
    ),
    RawFile(
        "main/DES-SN5YR_DES.README",
        f"{GITHUB_MAIN}/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES.README",
        expected_bytes=2_881,
        description="Upstream README with SNTYPE table",
    ),
    RawFile(
        "main/DES_classification.csv",
        f"{GITHUB_MAIN}/3_CLASSIFICATION/DES_classification.csv",
        expected_bytes=266_032,
        expected_rows=17_733,
        description="Full-survey PROB_SNNTRAINV19_z_TRAINDES_V19",
    ),
    RawFile(
        "main/DES-Dovekie_Metadata.csv",
        f"{GITHUB_MAIN}/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv",
        expected_bytes=1_269_831,
        expected_rows=1_820,
        description="DES-Dovekie HD metadata (SNANA VARNAMES:/SN: format)",
    ),
)

TAG_FILES: tuple[RawFile, ...] = (
    RawFile(
        "tag_1_3/DES_classification.csv",
        f"{GITHUB_TAG}/3_CLASSIFICATION/DES_classification.csv",
        zip_suffix="3_CLASSIFICATION/DES_classification.csv",
        expected_bytes=83_459,
        expected_rows=1_635,
        description="5 cosmology classifiers for the 1,635 HD SNe",
    ),
    RawFile(
        "tag_1_3/DES_noredshift_classification_Moller2024.csv",
        f"{GITHUB_TAG}/3_CLASSIFICATION/DES_noredshift_classification_Moller2024.csv",
        zip_suffix="3_CLASSIFICATION/DES_noredshift_classification_Moller2024.csv",
        expected_bytes=117_819,
        expected_rows=3_547,
        description="Moller+2024 redshift-free SuperNNova probabilities",
    ),
    RawFile(
        "tag_1_3/DES-SN5YR_HD+MetaData.csv",
        f"{GITHUB_TAG}/4_DISTANCES_COVMAT/DES-SN5YR_HD+MetaData.csv",
        zip_suffix="4_DISTANCES_COVMAT/DES-SN5YR_HD+MetaData.csv",
        expected_bytes=662_006,
        expected_rows=1_829,
        description="Vincenzi+2024 Hubble diagram + metadata",
    ),
)


# --------------------------------------------------------------------------------------------
# Hashing / verification helpers
# --------------------------------------------------------------------------------------------
def sha256_file(path: str | os.PathLike, chunk: int = CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_gzip(path: str | os.PathLike) -> None:
    """Fully decompress a gzip file (validates the gzip CRC32 + ISIZE trailer)."""
    with gzip.open(path, "rb") as fh:
        while fh.read(CHUNK * 8):
            pass


def _verify_local(path: Path, spec: RawFile | None = None) -> None:
    size = path.stat().st_size
    if size == 0:
        raise IOError(f"{path} is empty")
    if path.name.endswith(".gz"):
        verify_gzip(path)
    if spec is not None and spec.expected_bytes is not None and size != spec.expected_bytes:
        log.warning(
            "%s: size %d differs from documented %d bytes (upstream may have been updated)",
            path.name,
            size,
            spec.expected_bytes,
        )


def load_manifest(raw_dir: str | os.PathLike) -> dict:
    p = Path(raw_dir) / MANIFEST_NAME
    if p.exists():
        return json.loads(p.read_text())
    return {}


def save_manifest(raw_dir: str | os.PathLike, manifest: dict) -> None:
    p = Path(raw_dir) / MANIFEST_NAME
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    os.replace(tmp, p)


def _is_cached(path: Path, entry: dict | None) -> bool:
    """Existing file is trusted only if its SHA-256 matches the manifest entry."""
    if not path.exists() or entry is None:
        return False
    digest = sha256_file(path)
    if digest != entry.get("sha256"):
        log.warning("%s: SHA-256 mismatch vs manifest (%s != %s); re-fetching", path, digest, entry.get("sha256"))
        return False
    return True


# --------------------------------------------------------------------------------------------
# Plain HTTP download with retries
# --------------------------------------------------------------------------------------------
def download_url(
    url: str,
    dest: str | os.PathLike,
    *,
    retries: int = 4,
    backoff: float = 2.0,
    timeout: float = 60.0,
    session: requests.Session | None = None,
    spec: RawFile | None = None,
) -> dict:
    """Stream ``url`` into ``dest`` atomically; return ``{url, bytes, sha256}``."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    sess = session or requests.Session()
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            h = hashlib.sha256()
            n = 0
            with sess.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for block in r.iter_content(CHUNK):
                        fh.write(block)
                        h.update(block)
                        n += len(block)
            _verify_local(tmp, spec)
            os.replace(tmp, dest)
            log.info("downloaded %s (%d bytes)", dest, n)
            return {"url": url, "bytes": n, "sha256": h.hexdigest(), "source": "http"}
        except Exception as err:  # noqa: BLE001 - retry on any transport/verification error
            last_err = err
            if tmp.exists():
                tmp.unlink()
            if isinstance(err, requests.HTTPError) and err.response is not None and err.response.status_code == 404:
                break
            wait = backoff ** (attempt - 1)
            log.warning("download %s failed (attempt %d/%d): %s; retrying in %.1fs", url, attempt, retries, err, wait)
            time.sleep(wait)
    raise IOError(f"failed to download {url}: {last_err}")


# --------------------------------------------------------------------------------------------
# Seekable HTTP Range file for Zenodo zip extraction
# --------------------------------------------------------------------------------------------
class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file object over HTTP ``Range`` requests.

    An initial ``HEAD`` (following redirects) resolves the final URL and ``Content-Length``.
    Wrap in ``io.BufferedReader(..., buffer_size=1 << 20)`` and pass to ``zipfile.ZipFile``.
    """

    def __init__(
        self,
        url: str,
        *,
        session: requests.Session | None = None,
        timeout: float = 60.0,
        retries: int = 4,
        backoff: float = 2.0,
    ) -> None:
        super().__init__()
        self.session = session or requests.Session()
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.bytes_fetched = 0
        self.n_requests = 0
        r = self._request("HEAD", url, allow_redirects=True)
        self.url = r.url
        length = r.headers.get("Content-Length")
        if length is None:
            raise IOError(f"server did not report Content-Length for {url}")
        self.length = int(length)
        self.pos = 0

    def _request(self, method: str, url: str, **kw) -> requests.Response:
        last_err: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                headers = dict(HEADERS)
                headers.update(kw.pop("headers", {}) or {})
                r = self.session.request(method, url, headers=headers, timeout=self.timeout, **kw)
                r.raise_for_status()
                self.n_requests += 1
                return r
            except Exception as err:  # noqa: BLE001
                last_err = err
                wait = self.backoff ** (attempt - 1)
                log.warning("%s %s failed (attempt %d/%d): %s", method, url, attempt, self.retries, err)
                time.sleep(wait)
        raise IOError(f"{method} {url} failed: {last_err}")

    # io.RawIOBase API -------------------------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        else:  # pragma: no cover
            raise ValueError(f"bad whence {whence}")
        self.pos = max(0, self.pos)
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.length:
            return 0
        n = min(len(b), self.length - self.pos)
        if n <= 0:
            return 0
        end = self.pos + n - 1
        r = self._request("GET", self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        if r.status_code != 206:
            raise IOError(f"expected HTTP 206 Partial Content, got {r.status_code}")
        data = r.content
        if len(data) != n:
            raise IOError(f"short range read: wanted {n} bytes, got {len(data)}")
        b[:n] = data
        self.pos += n
        self.bytes_fetched += n
        return n


def open_remote_zip(url: str = ZENODO_ZIP_URL, buffer_size: int = 1 << 20) -> tuple[zipfile.ZipFile, HttpRangeFile]:
    raw = HttpRangeFile(url)
    buf = io.BufferedReader(raw, buffer_size=buffer_size)
    return zipfile.ZipFile(buf), raw


def extract_zip_member(zf: zipfile.ZipFile, member: str, dest: str | os.PathLike, *, url: str) -> dict:
    """Extract one member atomically, verifying the ZIP CRC32 and recording SHA-256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    info = zf.getinfo(member)
    h = hashlib.sha256()
    crc = 0
    n = 0
    try:
        # zipfile itself raises BadZipFile on CRC mismatch at EOF; we double-check explicitly.
        with zf.open(info) as src, open(tmp, "wb") as fh:
            for block in iter(lambda: src.read(CHUNK), b""):
                fh.write(block)
                h.update(block)
                crc = zlib.crc32(block, crc)
                n += len(block)
        if (crc & 0xFFFFFFFF) != info.CRC:
            raise IOError(f"CRC32 mismatch for {member}: {crc:#010x} != {info.CRC:#010x}")
        if n != info.file_size:
            raise IOError(f"size mismatch for {member}: {n} != {info.file_size}")
        _verify_local(tmp)
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    log.info("extracted %s -> %s (%d bytes)", member, dest, n)
    return {
        "url": url,
        "zip_member": member,
        "bytes": n,
        "sha256": h.hexdigest(),
        "crc32": f"{info.CRC:08x}",
        "source": "zenodo-range",
    }


def find_members(names: Iterable[str], pattern: str) -> list[str]:
    rx = re.compile(pattern)
    return sorted(n for n in names if rx.search(n))


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------
@dataclass
class DownloadReport:
    manifest: dict = field(default_factory=dict)
    fetched: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    sim_members: dict = field(default_factory=dict)


class _LazyZip:
    """Opens the Zenodo zip only on first use (central directory costs ~200 KB)."""

    def __init__(self, url: str = ZENODO_ZIP_URL):
        self.url = url
        self._zf: zipfile.ZipFile | None = None
        self.raw: HttpRangeFile | None = None

    @property
    def zf(self) -> zipfile.ZipFile:
        if self._zf is None:
            self._zf, self.raw = open_remote_zip(self.url)
            log.info("opened Zenodo zip: %d members (%d bytes total)", len(self._zf.namelist()), self.raw.length)
        return self._zf

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()


def _fetch_file(spec: RawFile, raw_dir: Path, manifest: dict, lazy_zip: _LazyZip, report: DownloadReport,
                force: bool) -> None:
    dest = raw_dir / spec.rel_path
    if not force and _is_cached(dest, manifest.get(spec.rel_path)):
        report.cached.append(spec.rel_path)
        return
    try:
        entry = download_url(spec.url, dest, spec=spec)
    except IOError as err:
        if spec.zip_suffix is None:
            raise
        log.warning("GitHub fetch failed (%s); falling back to Zenodo %s", err, ZENODO_RECORD)
        members = [n for n in lazy_zip.zf.namelist() if n.endswith(spec.zip_suffix)]
        if not members:
            raise IOError(f"no Zenodo member ends with {spec.zip_suffix}") from err
        entry = extract_zip_member(lazy_zip.zf, members[0], dest, url=ZENODO_ZIP_URL)
    entry["description"] = spec.description
    manifest[spec.rel_path] = entry
    report.fetched.append(spec.rel_path)


def discover_sim_members(names: Iterable[str], shard: str) -> dict[str, list[str]]:
    """Locate all ``*_HEAD.FITS.gz`` / ``*_PHOT.FITS.gz`` pairs (+ README) of a simulation shard.

    Shards live in ``<root>/1_SIMULATIONS/{SNIa,SNnonIa}_SIMULATIONS/<shard>/`` and the FITS
    member names do *not* repeat the shard name (e.g. ``..._SNIaMODEL0-0001_HEAD.FITS.gz``; the
    CC shard holds one HEAD/PHOT pair per ``NONIaMODEL{0..3}``), so membership is decided by the
    parent directory name. Raises ``FileNotFoundError`` listing available shards if not found.
    """
    names = list(names)
    sims = [n for n in names if "1_SIMULATIONS/" in n and not n.endswith("/")]
    in_shard = [n for n in sims if Path(n).parent.name == shard]
    heads = sorted(n for n in in_shard if re.search(r"_HEAD\.FITS(\.gz)?$", n, re.IGNORECASE))
    phots = sorted(n for n in in_shard if re.search(r"_PHOT\.FITS(\.gz)?$", n, re.IGNORECASE))
    readme = sorted(n for n in in_shard if n.endswith(".README"))
    pairs_ok = len(heads) > 0 and [h[: -len("HEAD.FITS.gz")] for h in heads] == [p[: -len("PHOT.FITS.gz")] for p in phots]
    if not pairs_ok:
        shards = sorted({Path(n).parent.name for n in sims})
        raise FileNotFoundError(
            f"could not locate matching HEAD/PHOT members for shard {shard!r} in 1_SIMULATIONS/ "
            f"(heads={heads}, phots={phots}). Available shards: {shards[:60]}"
        )
    return {"HEAD": heads, "PHOT": phots, "README": readme, "dir": str(Path(heads[0]).parent)}


SIM_PROVENANCE = {SIM_SHARD_IA: "SNIa_SIMULATIONS", SIM_SHARD_NONIA: "SNnonIa_SIMULATIONS"}


def _fetch_sim_sample(raw_dir: Path, manifest: dict, lazy_zip: _LazyZip, report: DownloadReport, force: bool) -> None:
    sim_keys = {k: v for k, v in manifest.items() if k.startswith("simulations/") and isinstance(v, dict)}
    complete = manifest.get("_sim_sample_complete")
    if not force and complete and sim_keys and all(_is_cached(raw_dir / k, v) for k, v in sim_keys.items()):
        report.cached.extend(sorted(sim_keys))
        report.sim_members = {k: v["zip_member"] for k, v in sim_keys.items()}
        return
    names = lazy_zip.zf.namelist()
    want: dict[str, str] = {}
    for shard, provenance in SIM_PROVENANCE.items():
        found = discover_sim_members(names, shard)
        if provenance not in found["dir"]:
            raise FileNotFoundError(f"shard {shard} found under {found['dir']}, expected {provenance}/")
        for member in found["HEAD"] + found["PHOT"] + found["README"]:
            want[f"simulations/{provenance}/{shard}/{Path(member).name}"] = member
    for rel, member in want.items():
        dest = raw_dir / rel
        if not force and _is_cached(dest, manifest.get(rel)):
            report.cached.append(rel)
            continue
        entry = extract_zip_member(lazy_zip.zf, member, dest, url=ZENODO_ZIP_URL)
        manifest[rel] = entry
        report.fetched.append(rel)
    manifest["_sim_sample_complete"] = True
    report.sim_members = want


def cross_check_tag_files(raw_dir: Path, manifest: dict, lazy_zip: _LazyZip) -> None:
    """Verify GitHub tag-1.3 files byte-for-byte against Zenodo v1.2 members via ZIP CRC32 + size."""
    names = lazy_zip.zf.namelist()
    for spec in TAG_FILES:
        entry = manifest.get(spec.rel_path)
        if not isinstance(entry, dict) or spec.zip_suffix is None:
            continue
        members = [n for n in names if n.endswith(spec.zip_suffix)]
        if not members:
            entry["zenodo_crc32_match"] = None
            continue
        info = lazy_zip.zf.getinfo(members[0])
        crc = 0
        with open(raw_dir / spec.rel_path, "rb") as fh:
            for block in iter(lambda: fh.read(CHUNK), b""):
                crc = zlib.crc32(block, crc)
        match = (crc & 0xFFFFFFFF) == info.CRC and entry["bytes"] == info.file_size
        entry["zenodo_member"] = members[0]
        entry["zenodo_crc32"] = f"{info.CRC:08x}"
        entry["zenodo_crc32_match"] = bool(match)
        if not match:
            log.warning("%s differs from Zenodo member %s", spec.rel_path, members[0])


def download_all(
    raw_dir: str | os.PathLike = "data/raw",
    *,
    include_sim_sample: bool = False,
    force: bool = False,
    zenodo_url: str = ZENODO_ZIP_URL,
    verify_tag_against_zenodo: bool = False,
) -> DownloadReport:
    """Fetch every required raw product into ``raw_dir`` and update the download manifest."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(raw_dir)
    report = DownloadReport(manifest=manifest)
    lazy_zip = _LazyZip(zenodo_url)
    try:
        for spec in MAIN_FILES + TAG_FILES:
            _fetch_file(spec, raw_dir, manifest, lazy_zip, report, force)
            save_manifest(raw_dir, manifest)
        if include_sim_sample:
            _fetch_sim_sample(raw_dir, manifest, lazy_zip, report, force)
            save_manifest(raw_dir, manifest)
        if include_sim_sample or verify_tag_against_zenodo:
            cross_check_tag_files(raw_dir, manifest, lazy_zip)
            save_manifest(raw_dir, manifest)
    finally:
        if lazy_zip.raw is not None:
            log.info("Zenodo range traffic: %d bytes in %d requests", lazy_zip.raw.bytes_fetched, lazy_zip.raw.n_requests)
        lazy_zip.close()
    return report
