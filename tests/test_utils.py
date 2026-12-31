import numpy as np
import pytest

from gnssfusion.geodesy import ecef_to_ned, llh_to_ecef
from gnssfusion.metrics import horizontal_errors, summarize
from gnssfusion.outage import periodic_outages


def test_equator_ecef():
    assert np.allclose(llh_to_ecef([0, 0, 0]), [6378137.0, 0, 0])


def test_ned_axes():
    origin = [35.0, 139.0, 10.0]
    up = ecef_to_ned(llh_to_ecef([35.0, 139.0, 15.0]), origin)
    assert np.allclose(up, [0, 0, -5], atol=1e-6)
    north = ecef_to_ned(llh_to_ecef([35.0001, 139.0, 10.0]), origin)
    assert 11.0 < north[0] < 11.2 and abs(north[1]) < 1e-6


def test_metrics_ignore_vertical_and_gaps():
    est = np.array([[3.0, 4.0, 100.0], [np.nan] * 3])
    out = summarize(horizontal_errors(est, np.zeros((2, 3))))
    assert out["rmse_m"] == pytest.approx(5.0)
    assert out["availability"] == 0.5


def test_outage_windows():
    mask = periodic_outages(np.arange(0, 101.0), duration=10, period=40, warmup=20)
    assert mask.sum() == 20
    assert mask[20] and mask[69] and not mask[30] and not mask[100]
