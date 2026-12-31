"""WGS-84 conversions between geodetic, ECEF and local north-east-down (NED)."""
import numpy as np

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


def llh_to_ecef(llh):
    """[lat_deg, lon_deg, height_m] (..., 3) -> ECEF metres."""
    llh = np.asarray(llh, dtype=float)
    lat, lon, h = np.radians(llh[..., 0]), np.radians(llh[..., 1]), llh[..., 2]
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.stack(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1 - E2) + h) * np.sin(lat),
        ],
        axis=-1,
    )


def ned_rotation(origin_llh):
    """Rotation matrix taking ECEF vectors to NED at the origin."""
    lat, lon = np.radians(origin_llh[0]), np.radians(origin_llh[1])
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array(
        [[-sl * co, -sl * so, cl], [-so, co, 0.0], [-cl * co, -cl * so, -sl]]
    )


def ecef_to_ned(ecef, origin_llh):
    diff = np.asarray(ecef, dtype=float) - llh_to_ecef(origin_llh)
    return diff @ ned_rotation(origin_llh).T
