import numpy as np

from gnssfusion.geodesy import llh_to_ecef, ned_rotation
from gnssfusion.positioning import C, FREQ, base_corrections, solve_epoch, transmit_state
from gnssfusion.rinex import read_obs

T = 1_000_000.0
BASE_LLH = (35.0, 139.0, 50.0)


def ephemeris(node, m0):
    zeros = dict.fromkeys(
        "dn e crs crc cus cuc cis cic idot omega omegadot af0 af1 af2".split(), 0.0)
    return dict(zeros, system="G", sqrta=5153.7, i0=0.96, omega0=node, m0=m0,
                toe=T, toc=T, toe_sow=T % 604800)


def sky(position):
    """Synthetic constellation: keep satellites well above the horizon."""
    nav, up = {}, -ned_rotation(BASE_LLH)[2]
    for i, node in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
        for j, m0 in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False)):
            eph = ephemeris(node, m0)
            line = transmit_state(eph, T, 2.2e7)[0] - position
            if line @ up / np.linalg.norm(line) > 0.5 and len(nav) < 10:
                nav[f"G{len(nav) + 6:02d}"] = [eph]
    return nav


def observe(nav, position, velocity, clock, drift):
    sats = {}
    for sat, (eph,) in nav.items():
        code = 2.2e7
        for _ in range(4):
            pos, sat_clock = transmit_state(eph, T, code)
            code = np.linalg.norm(pos - position) - C * sat_clock + clock
        pos, _, vel, sat_drift = transmit_state(eph, T, code, velocity=True)
        unit = (pos - position) / np.linalg.norm(pos - position)
        sagnac = 7.2921151467e-5 / C * (
            vel[1] * position[0] + pos[1] * velocity[0]
            - vel[0] * position[1] - pos[0] * velocity[1])
        rate = unit @ (vel - velocity) + sagnac + drift - C * sat_drift
        sats[sat] = (code, -rate * FREQ["G"] / C, 45.0)
    return sats


def test_recovers_rover_position_and_velocity():
    base = llh_to_ecef(BASE_LLH)
    to_ned = ned_rotation(BASE_LLH)
    rover = base + to_ned.T @ [800.0, -300.0, -5.0]
    velocity = to_ned.T @ [10.0, 4.0, 0.0]
    nav = sky(base)
    assert len(nav) >= 8
    corrections = base_corrections(nav, T, observe(nav, base, 0 * base, 30.0, 0.0), base)
    pos, vel, _, _, nsat = solve_epoch(
        nav, T, observe(nav, rover, velocity, 250.0, 3.0), corrections, base, to_ned)
    assert nsat == len(nav)
    assert np.linalg.norm(pos - rover) < 0.05
    assert np.linalg.norm(vel - velocity) < 0.05


def test_read_obs(tmp_path):
    def header(text, label):
        return f"{text:<60}{label}\n"

    path = tmp_path / "a.obs"
    path.write_text(
        header("G    3 C1C D1C S1C", "SYS / # / OBS TYPES")
        + header("", "END OF HEADER")
        + "> 2024 07 23 04 04 30.2000000  0  1\n"
        + f"G 7{21000000.5:14.3f}  {-12.25:14.3f}  {44.0:14.3f}\n")
    ((time, sats),) = list(read_obs(path))
    assert abs(time % 1 - 0.2) < 1e-6
    assert sats == {"G07": (21000000.5, -12.25, 44.0)}
