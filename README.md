# GNSS/IMU sensor fusion

[![CI](https://github.com/jiscop85/gnss-imu-fusion/actions/workflows/ci.yml/badge.svg)](https://github.com/jiscop85/gnss-imu-fusion/actions/workflows/ci.yml)

Vehicle positioning in Japanese city streets from raw GNSS observations and a
MEMS IMU, written from scratch in Python with NumPy.

- **GNSS**: RINEX parser, broadcast ephemerides (GPS, Galileo, BeiDou, QZSS),
  code-differential positioning against a base station, Doppler velocity.
- **Fusion**: 15-state error-state Kalman filter with lever arm, innovation
  gating, non-holonomic and standstill constraints.
- **Offline mode**: Rauch-Tung-Striebel smoother for post-processing.
- **Evaluation**: six drives, simulated outages of 10, 30 and 60 s, compared
  with GNSS-only baselines against an Applanix reference.

![Horizontal error by outage length](results/outages.png)

## Results

Mean of the per-drive values over the held-out drives.

### No simulated outage (all epochs)

| Method | RMSE (m) | 95th pct (m) |
|---|---:|---:|
| GNSS hold | 7.76 | 12.59 |
| GNSS const. velocity | 6.39 | 12.32 |
| ESKF | 2.58 | 6.47 |
| ESKF + constraints | 2.14 | 5.21 |
| Smoother (offline) | 1.62 | 3.90 |

### 10 s simulated outages (errors inside outages only)

| Method | RMSE (m) | 95th pct (m) |
|---|---:|---:|
| GNSS hold | 33.75 | 78.85 |
| GNSS const. velocity | 11.40 | 24.93 |
| ESKF | 2.68 | 6.01 |
| ESKF + constraints | 2.23 | 4.63 |
| Smoother (offline) | 1.71 | 3.83 |

### 30 s simulated outages (errors inside outages only)

| Method | RMSE (m) | 95th pct (m) |
|---|---:|---:|
| GNSS hold | 87.70 | 197.18 |
| GNSS const. velocity | 44.87 | 107.33 |
| ESKF | 5.66 | 11.93 |
| ESKF + constraints | 5.73 | 12.01 |
| Smoother (offline) | 1.76 | 3.86 |

### 60 s simulated outages (errors inside outages only)

| Method | RMSE (m) | 95th pct (m) |
|---|---:|---:|
| GNSS hold | 161.43 | 334.21 |
| GNSS const. velocity | 132.34 | 294.33 |
| ESKF | 25.07 | 56.57 |
| ESKF + constraints | 22.48 | 51.16 |
| Smoother (offline) | 2.43 | 5.55 |

Per-drive numbers, including the two drives used for tuning, are in
[results/metrics.csv](results/metrics.csv).

![Outage example](results/track.png)

## Reproduce

Python 3.10 or newer. The first run downloads the dataset (162 MB, checksum
verified) and takes a few minutes.

```bash
pip install -e .
python -m gnssfusion
```

Tests need no data: `pip install -e ".[dev]" && pytest`.

GNSS solutions are cached in `data/cache`; delete that folder after changing
the positioning code.

## How the evaluation works

- `tokyo/run1` and `nagoya/run1` were used to choose settings. The tables above
  average only the other four drives.
- During a simulated outage both GNSS position and velocity are withheld. The
  first starts 60 s after the filter does and they repeat every 120 s.
- "ESKF" and the GNSS baselines use only past data. The smoother uses the whole
  drive and **cannot run in real time**.
- "GNSS const. velocity" moves the last fix with its last Doppler velocity.

## Limitations

- Four held-out drives from one vehicle setup in two cities: not evidence of
  how this behaves elsewhere.
- The outages are simulated. Real urban blockage also degrades the fixes around
  a gap, which this does not reproduce.
- The constraints help when GNSS is present or briefly missing, but in 30 s
  outages they give no gain over the plain filter. Errors grow quickly by 60 s.
- Code and Doppler only: no carrier phase, no RTK, no GLONASS.
- A base station is required.
- Earth rotation is neglected; the gyroscope bias state absorbs part of it.
- The filter starts once the car moves faster than 3 m/s and takes its heading
  from the course over ground, assuming it is driving forward.
- The Tokyo antenna offset is uncertain, see
  [docs/dataset-notes.md](docs/dataset-notes.md).

## Data and licence

Code: MIT. Data: [PPC-Dataset](https://github.com/taroz/PPC-Dataset) by Taro
Suzuki, whose repository carries an MIT licence. No dataset files are included
here.
