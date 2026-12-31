# Notes on PPC-Dataset

Findings made while using [PPC-Dataset](https://github.com/taroz/PPC-Dataset).

## IMU axes

The dataset README describes the IMU axes as forward, right, down. The values
in `imu.csv` behave as forward, **left, up**:

| Check (tokyo/run1 and nagoya/run1) | Expected for forward-right-down | Observed |
|---|---|---|
| Accelerometer Z at standstill | about -9.8 m/s² | about +9.8 m/s² |
| Correlation of gyro Z with reference heading rate | +1 | -1.0 |
| Correlation of accelerometer Y with centripetal acceleration | positive | -0.87, -0.83 |
| Correlation of accelerometer X with forward acceleration | positive | +0.96 |

The loader therefore negates the Y and Z axes of both sensors.

## Antenna lever arm (Tokyo)

The top-level README gives `0.31, 0.0, -0.55` m, the Tokyo README
`0.593, -0.670, -1.216` m (the same numbers as for Nagoya). This project uses
the top-level value. It is an assumption that has not been verified from data.
