"""Simulated GNSS outages."""
import numpy as np


def periodic_outages(times, duration, period, warmup):
    """Boolean mask, True where GNSS is withheld.

    The first outage starts `warmup` seconds after the first sample and repeats
    every `period` seconds. Only windows that end before the data does are used.
    """
    if not 0 < duration < period:
        raise ValueError("need 0 < duration < period")
    elapsed = np.asarray(times, dtype=float) - times[0]
    mask = np.zeros(elapsed.shape, dtype=bool)
    start = warmup
    while start + duration <= elapsed[-1]:
        mask |= (elapsed >= start) & (elapsed < start + duration)
        start += period
    return mask
