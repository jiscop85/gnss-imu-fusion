"""Tables and figures from the evaluation results."""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .evaluate import METHODS, OUTAGES, TUNING_RUNS  # noqa: E402

COLORS = dict(zip(METHODS, ("#9e9e9e", "#c49a6c", "#7fb3d5", "#1f618d", "#c0392b")))


def aggregate(results):
    """Mean over the runs that were not used for tuning."""
    out = {}
    for run, rows, _ in results:
        if run in TUNING_RUNS:
            continue
        for r in rows:
            key = (r["outage_s"], r["scope"], r["method"])
            out.setdefault(key, []).append(r)
    return {key: {m: float(np.mean([r[m] for r in rows]))
                  for m in ("rmse_m", "p95_m", "availability")}
            for key, rows in out.items()}


def markdown(results):
    table = aggregate(results)
    lines = ["Mean of the per-drive values over the held-out drives.", ""]
    for duration in OUTAGES:
        scope = "outage" if duration else "all"
        title = (f"{duration} s simulated outages (errors inside outages only)"
                 if duration else "No simulated outage (all epochs)")
        lines += [f"### {title}", "", "| Method | RMSE (m) | 95th pct (m) |",
                  "|---|---:|---:|"]
        for method in METHODS:
            v = table.get((duration, scope, method))
            if v:
                lines.append(f"| {method} | {v['rmse_m']:.2f} | {v['p95_m']:.2f} |")
        lines.append("")
    return "\n".join(lines)


def _figure_outages(table, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.16
    for i, method in enumerate(METHODS):
        values = [table[(d, "outage" if d else "all", method)]["rmse_m"]
                  for d in OUTAGES]
        ax.bar(np.arange(len(OUTAGES)) + (i - 2) * width, values, width,
               label=method, color=COLORS[method])
    ax.set_xticks(range(len(OUTAGES)), ["none"] + [f"{d} s" for d in OUTAGES[1:]])
    ax.set_yscale("log")
    ax.set_xlabel("simulated GNSS outage")
    ax.set_ylabel("horizontal RMSE (m, log scale)")
    ax.set_title("Held-out drives")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _figure_track(run, tr, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    scored = tr["scored"]
    series = (("reference", tr["truth"], "black"), ("GNSS only", tr["gnss"], "#c49a6c"),
              ("ESKF + constraints", tr["fused"], "#1f618d"),
              ("smoother (offline)", tr["smoothed"], "#c0392b"))
    # Zoom on the first simulated outage, with some context on both sides.
    first = int(np.flatnonzero(tr["withheld"] & scored)[0])
    window = slice(max(first - 75, 0), first + 225)
    for name, pos, color in series:
        left.plot(pos[window, 1], pos[window, 0], color=color, label=name, lw=1.5)
    left.set_aspect("equal", adjustable="datalim")
    left.set_xlabel("east (m)")
    left.set_ylabel("north (m)")
    left.set_title(f"{run}: first 30 s outage")
    left.legend(fontsize=8)
    elapsed = tr["t"] - tr["t"][0]
    for name, pos, color in series[1:]:
        error = np.linalg.norm((pos - tr["truth"])[:, :2], axis=1)
        error[~scored] = np.nan
        right.plot(elapsed, error, color=color, lw=0.8, label=name)
    right.fill_between(elapsed, 0, 1, where=tr["withheld"], alpha=0.12,
                       transform=right.get_xaxis_transform(), color="gray")
    right.set_yscale("log")
    right.set_xlabel("time (s), grey = GNSS withheld")
    right.set_ylabel("horizontal error (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write(results, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for _, run_rows, _ in results for r in run_rows]
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v
                             for k, v in r.items()})
    (out / "summary.md").write_text(markdown(results) + "\n", encoding="utf-8")
    _figure_outages(aggregate(results), out / "outages.png")
    for run, _, tracks in results:
        if run == "tokyo/run2":
            _figure_track(run, tracks, out / "track.png")
