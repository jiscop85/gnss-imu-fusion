"""GNSS-only reference methods."""
import numpy as np


def gnss_only(gnss, withheld=None, extrapolate=True):
    """Last available fix, optionally moved on with its Doppler velocity."""
    n = len(gnss["t"])
    out = np.full((n, 3), np.nan)
    last = None
    for k in range(n):
        hidden = withheld is not None and withheld[k]
        if not hidden and np.isfinite(gnss["pos"][k, 0]):
            velocity = np.nan_to_num(gnss["vel"][k])
            last = (gnss["t"][k], gnss["pos"][k], velocity)
        if last is not None:
            out[k] = last[1]
            if extrapolate:
                out[k] = last[1] + last[2] * (gnss["t"][k] - last[0])
    return out
