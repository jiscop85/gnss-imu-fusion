"""PPC-Dataset (github.com/taroz/PPC-Dataset, MIT): download and loading."""
import hashlib
import urllib.request
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path

import numpy as np

from .geodesy import ecef_to_ned, llh_to_ecef
from .positioning import solve_run
from .rinex import read_nav, read_obs

URL = ("https://chibakoudai-my.sharepoint.com/:u:/g/personal/66lsm6_chibatech_ac_jp/"
       "ETmyNr1VrcpFjqxgjXJdgkQBkfTwnykhSPOVKClOUBNOMQ?download=1")
SHA256 = "460b21747a78c8cca60190895b32615b9943cf4f75a20864280bb86a01b76658"
RUNS = [f"{city}/run{i}" for city in ("tokyo", "nagoya") for i in (1, 2, 3)]
BASE_LLH = {
    "tokyo": (35.66633426, 139.79220181, 59.82),
    "nagoya": (35.13470947, 136.97757427, 104.718),
}
# GNSS antenna seen from the IMU (forward, right, down), metres. The dataset's
# two READMEs disagree for Tokyo; the Tokyo-specific value of the top-level
# README is used (the city README repeats the Nagoya numbers).
LEVER_ARM = {
    "tokyo": np.array([0.31, 0.0, -0.55]),
    "nagoya": np.array([0.593, -0.670, -1.216]),
}


def download(data_dir):
    """Fetch and unpack the dataset once, verifying its checksum."""
    root = Path(data_dir) / "PPC-Dataset"
    if (root / "tokyo").is_dir():
        return root
    archive = Path(data_dir) / "PPC-Dataset.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading PPC-Dataset (162 MB)...")
        opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(CookieJar()))
        opener.addheaders = [("User-Agent", "Mozilla/5.0")]
        partial = archive.with_suffix(".part")
        with opener.open(URL) as response, open(partial, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        partial.replace(archive)
    digest = hashlib.sha256()
    with open(archive, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise RuntimeError(f"checksum mismatch for {archive}; delete it and retry")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_dir, [n for n in zf.namelist() if "/.git" not in n])
    return root


def load_imu(path):
    """Time (GPS s), specific force (m/s^2) and angular rate (rad/s), FRD."""
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    t = d[:, 1] * 604800 + d[:, 0]
    # The files are forward-left-up, although the dataset README says
    # forward-right-down (see docs/dataset-notes.md).
    flip = np.array([1.0, -1.0, -1.0])
    return t, d[:, 2:5] * flip, np.radians(d[:, 5:8]) * flip


def load_reference(path, origin_llh):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    pos = ecef_to_ned(d[:, 5:8], origin_llh)
    vel = np.column_stack([d[:, 12], d[:, 11], -d[:, 13]])
    return d[:, 1] * 604800 + d[:, 0], pos, vel, np.radians(d[:, 8:11])


def load_gnss(root, run, cache_dir):
    """Differential GNSS solution of a run, cached as .npz."""
    cache = Path(cache_dir) / (run.replace("/", "_") + ".npz")
    if cache.exists():
        with np.load(cache) as f:
            return dict(f)
    folder = Path(root) / run
    origin = BASE_LLH[run.split("/")[0]]
    solution = solve_run(
        read_obs(folder / "rover.obs"), read_obs(folder / "base.obs"),
        read_nav(folder / "base.nav"), llh_to_ecef(origin), origin)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **solution)
    return solution
