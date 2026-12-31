"""Minimal RINEX 3 readers: only what code/Doppler positioning needs."""
from datetime import datetime

import numpy as np

GPS_EPOCH = datetime(1980, 1, 6)
# Tracking codes in order of preference, per system (L1/E1/B1I band).
SIGNALS = {"G": ("1C",), "E": ("1C", "1X"), "J": ("1C", "1X"), "C": ("2I",)}


def gps_seconds(year, month, day, hour, minute, second):
    delta = datetime(year, month, day, hour, minute) - GPS_EPOCH
    return delta.total_seconds() + second


def _field(line, column):
    if column is None:
        return np.nan
    text = line[3 + 16 * column: 17 + 16 * column].strip()
    return float(text) if text else np.nan


def read_obs(path):
    """Yield (time, {sat: (pseudorange_m, doppler_hz, snr_dbhz)})."""
    types, columns, system = {}, {}, None
    with open(path, encoding="ascii", errors="replace") as fh:
        for line in fh:
            label = line[60:].strip()
            if label == "SYS / # / OBS TYPES":
                system = line[0] if line[0] != " " else system
                types.setdefault(system, []).extend(line[7:60].split())
            elif label == "END OF HEADER":
                break
        for sys_id, names in types.items():
            if sys_id not in SIGNALS:
                continue
            for code in SIGNALS[sys_id]:
                if "C" + code in names:
                    columns[sys_id] = tuple(
                        names.index(k + code) if k + code in names else None
                        for k in "CDS"
                    )
                    break
        for line in fh:
            if not line.startswith(">"):
                continue
            p = line[1:].split()
            time = gps_seconds(*map(int, p[:5]), float(p[5]))
            flag, count = int(p[6]), int(p[7])
            sats = {}
            for _ in range(count):
                row = next(fh)
                cols = columns.get(row[0])
                if cols is None or flag > 1:
                    continue
                values = tuple(_field(row, c) for c in cols)
                if values[0] > 1e6:  # also drops NaN
                    sats[row[:3].replace(" ", "0")] = values
            if flag <= 1:
                yield time, sats


def read_nav(path):
    """Keplerian ephemerides of GPS, Galileo, QZSS and BeiDou by satellite."""
    records, current = [], None
    with open(path, encoding="ascii", errors="replace") as fh:
        for line in fh:
            if "END OF HEADER" in line:
                break
        for line in fh:
            if line[:1].isalpha():
                current = [line.rstrip("\n")]
                records.append(current)
            elif current is not None:
                current.append(line.rstrip("\n"))

    def num(text):
        text = text.strip().replace("D", "E")
        return float(text) if text else 0.0

    out = {}
    for rec in records:
        system = rec[0][0]
        if system not in SIGNALS or len(rec) < 7:
            continue
        sat = rec[0][:3].replace(" ", "0")
        head = rec[0]
        date = head[3:23].split()
        toc_system = gps_seconds(*map(int, date[:5]), float(date[5]))
        v = [num(line[4 + 19 * i: 23 + 19 * i])
             for line in rec[1:7] for i in range(4)]
        names = ("iode crs dn m0 cuc e cus sqrta toe_sow cic omega0 cis i0 crc "
                 "omega omegadot idot codes week flag accuracy health tgd iodc")
        eph = dict(zip(names.split(), v))
        if eph["health"] != 0:
            continue
        offset = 14.0 if system == "C" else 0.0  # BeiDou time to GPS time
        dtoe = (eph["toe_sow"] - toc_system % 604800 + 302400) % 604800 - 302400
        eph.update(toc=toc_system + offset, toe=toc_system + dtoe + offset,
                   af0=num(head[23:42]), af1=num(head[42:61]),
                   af2=num(head[61:80]), system=system)
        out.setdefault(sat, []).append(eph)
    return out
