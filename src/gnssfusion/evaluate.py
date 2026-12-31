"""Evaluate every method on every run and scenario."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .baseline import gnss_only
from .dataset import BASE_LLH, LEVER_ARM, RUNS, load_gnss, load_imu, load_reference
from .fusion import Config, run_fusion
from .metrics import horizontal_errors, summarize
from .outage import periodic_outages

# Runs used while choosing filter settings; the rest were only evaluated.
TUNING_RUNS = ("tokyo/run1", "nagoya/run1")
OUTAGES = (0, 10, 30, 60)  # seconds; 0 means no simulated outage
PERIOD, WARMUP = 120.0, 60.0
METHODS = ("GNSS hold", "GNSS const. velocity", "ESKF", "ESKF + constraints",
           "Smoother (offline)")


def evaluate_run(args, outages=OUTAGES):
    """Rows of metrics, and tracks of the 30 s scenario for plotting."""
    root, cache, run = args
    city = run.split("/")[0]
    gnss = load_gnss(root, run, cache)
    imu = load_imu(f"{root}/{run}/imu.csv")
    ref_t, ref_pos, _, _ = load_reference(
        f"{root}/{run}/reference.csv", BASE_LLH[city])
    index = np.searchsorted(ref_t, gnss["t"] - 0.01)
    has_ref = (index < len(ref_t))
    has_ref[has_ref] = np.abs(ref_t[index[has_ref]] - gnss["t"][has_ref]) < 0.02
    truth = np.full((len(index), 3), np.nan)
    truth[has_ref] = ref_pos[index[has_ref]]
    lever = LEVER_ARM[city]

    # All scenarios and methods are scored from the same first epoch.
    start = run_fusion(imu, gnss, lever, cfg=Config(constraints=False)).start
    rows, tracks = [], {}
    for duration in outages:
        withheld = np.zeros(len(index), bool)
        if duration:
            withheld[start:] = periodic_outages(
                gnss["t"][start:], duration, PERIOD, WARMUP)
        plain = run_fusion(imu, gnss, lever, withheld, Config(constraints=False))
        full = run_fusion(imu, gnss, lever, withheld)
        estimates = (gnss_only(gnss, withheld, extrapolate=False),
                     gnss_only(gnss, withheld),
                     plain.position, full.position, full.smoothed)
        scored = has_ref.copy()
        scored[:max(start, plain.start, full.start)] = False
        for method, estimate in zip(METHODS, estimates):
            for scope, mask in (("all", scored), ("outage", scored & withheld)):
                if not mask.any():
                    continue
                errors = horizontal_errors(estimate[mask], truth[mask])
                rows.append({"run": run, "outage_s": duration, "scope": scope,
                             "method": method, "epochs": int(mask.sum()),
                             **summarize(errors)})
        if duration == 30:
            tracks = {"t": gnss["t"], "truth": truth, "withheld": withheld,
                      "scored": scored, "gnss": estimates[1],
                      "fused": full.position, "smoothed": full.smoothed}
    return run, rows, tracks


def evaluate_all(root, cache, runs=RUNS, workers=None):
    jobs = [(str(root), str(cache), run) for run in runs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(evaluate_run, jobs))
