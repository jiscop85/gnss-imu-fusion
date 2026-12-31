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

