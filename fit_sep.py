r"""Separation of the two qubit states on the I-Q plane.

Reads the single shots saved by mes_sep.py. The further apart the two clouds are compared
with their width, the better one shot can tell the two states apart. The best threshold
between them gives how often one shot is right. Nothing is sent to the machine.

Output, next to the measurement:
    fit_sep_q1_<time>.json      centers, separation and width with errors, and
                                how often one shot gives the right state
    fit_sep_q1_<time>_IQ.png    all shots on the I-Q plane, color-coded
    fit_sep_q1_<time>_hist.png  the shots along the line joining the two centers

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_sep.py
    .\.venv\Scripts\python.exe fit_sep.py data\mes_sep_q1_20261221-120000.csv
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- load data
if len(sys.argv) > 1:
    csv_path = sys.argv[1]
else:  # the newest measurement: the last 19 characters are <date>-<time>.csv
    csv_files = glob.glob(os.path.join("data", "mes_sep_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_sep.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
I_rest, Q_rest, I_pi, Q_pi = np.loadtxt(csv_path, delimiter=",", skiprows=1, unpack=True)
n_shots = len(I_rest)  # of each kind
output_path = csv_path[:-4].replace("mes_", "fit_")
print("reading", csv_path)

# ---------------------------------------------------------------- separation
# center of each cloud, with the error of the mean
center_rest = np.array([I_rest.mean(), Q_rest.mean()])
center_pi = np.array([I_pi.mean(), Q_pi.mean()])
center_rest_err = np.array([I_rest.std(ddof=1), Q_rest.std(ddof=1)]) / np.sqrt(n_shots)
center_pi_err = np.array([I_pi.std(ddof=1), Q_pi.std(ddof=1)]) / np.sqrt(n_shots)

# distance between the centers
separation = np.hypot(*(center_pi - center_rest))
direction = (center_pi - center_rest) / separation  # from the rest to the pi center

# position of every shot along the line joining the centers: 0 = rest center
position_rest = ((I_rest - center_rest[0]) * direction[0]
                 + (Q_rest - center_rest[1]) * direction[1])
position_pi = (I_pi - center_rest[0]) * direction[0] + (Q_pi - center_rest[1]) * direction[1]
width_rest, width_pi = position_rest.std(ddof=1), position_pi.std(ddof=1)
width = np.sqrt((width_rest**2 + width_pi**2) / 2)
separation_err = np.sqrt((width_rest**2 + width_pi**2) / n_shots)

# best threshold between the clouds: try the position of every shot;
# fidelity = average chance of being right
thresholds = np.sort(np.concatenate([position_rest, position_pi]))
right_rest = np.searchsorted(np.sort(position_rest), thresholds, side="right") / n_shots
right_pi = 1 - np.searchsorted(np.sort(position_pi), thresholds, side="right") / n_shots
best = np.argmax(right_rest + right_pi)
threshold = thresholds[best]
p_right_rest, p_right_pi = right_rest[best], right_pi[best]
fidelity = (p_right_rest + p_right_pi) / 2
fidelity_err = np.sqrt((p_right_rest * (1 - p_right_rest)
                        + p_right_pi * (1 - p_right_pi)) / n_shots) / 2

print(f"{qubit} separation, {n_shots} shots of each kind:")
print(f"  center at rest  I = {center_rest[0]:.4e}, Q = {center_rest[1]:.4e} V")
print(f"  center after pi I = {center_pi[0]:.4e}, Q = {center_pi[1]:.4e} V")
print(f"  separation = {separation:.3e} +- {separation_err:.1e} V")
print(f"  width of one cloud (std) = {width:.3e} V  ->  "
      f"separation / width = {separation / width:.2f}")
print(f"  one shot is right {100 * p_right_rest:.1f}% at rest, "
      f"{100 * p_right_pi:.1f}% after pi, "
      f"average {100 * fidelity:.1f} +- {100 * fidelity_err:.1f}%")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "separation": separation,
    "separation_err": separation_err,
    "width": width,            # rms of the two widths below
    "width_rest": width_rest,  # std along the line joining the centers
    "width_pi": width_pi,
    "separation_over_width": separation / width,
    "center_rest": center_rest,  # [I, Q]
    "center_rest_err": center_rest_err,
    "center_pi": center_pi,
    "center_pi_err": center_pi_err,
    "threshold": threshold,  # distance from the rest center towards the pi center
    "p_right_rest": p_right_rest,
    "p_right_pi": p_right_pi,
    "fidelity": fidelity,
    "fidelity_err": fidelity_err,
    "settings": settings,
}


# NumPy values become plain JSON values, undefined errors become null
def json_ready(value):
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(val) for val in value]
    return value


with open(output_path + ".json", "w") as file:
    json.dump(json_ready(results), file, indent=1, allow_nan=False)

# ---------------------------------------------------------------- plots
plt.style.use("lab.mplstyle")
# 1) every shot on the I-Q plane, drawn in turn so that neither cloud hides the other
fig, ax = plt.subplots(figsize=(7, 6))
I_all = np.column_stack([I_rest, I_pi]).ravel()
Q_all = np.column_stack([Q_rest, Q_pi]).ravel()
colors = np.tile(["C0", "C1"], n_shots)
ax.scatter(I_all * 1e6, Q_all * 1e6, c=colors, s=3, alpha=0.3, linewidths=0)
ax.plot(*center_rest * 1e6, "o", color="C0", mec="k", ms=9, zorder=5,
        label=r"$|0\rangle$ prepared, mean")
ax.plot(*center_pi * 1e6, "s", color="C1", mec="k", ms=9, zorder=5,
        label=r"$|1\rangle$ prepared, mean")
# threshold: the line across which a shot is read as |1>
threshold_point = (center_rest + threshold * direction) * 1e6
ax.axline(threshold_point, threshold_point + [-direction[1], direction[0]], color="k", lw=1,
          ls="--", label="Threshold")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.margins(0.01)  # little empty space around the points
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(f"{qubit} single-shot readout in the I-Q plane")
fig.legend(loc="outside lower center", ncols=3)
fig.savefig(output_path + "_IQ.png")

# 2) the same shots along the line joining the centers
fig, ax = plt.subplots()
bins = np.linspace(thresholds[0], thresholds[-1], 100) * 1e6
ax.hist(position_rest * 1e6, bins, color="C0", alpha=0.5, label=r"$|0\rangle$ prepared")
ax.hist(position_pi * 1e6, bins, color="C1", histtype="step", lw=1.8,
        label=r"$|1\rangle$ prepared")
ax.axvline(threshold * 1e6, color="k", lw=1, ls="--", label="Threshold")
ax.set_xlabel("Signal along the line joining the two means (µV)")
ax.set_ylabel("Number of shots")
ax.set_title(f"{qubit} single-shot readout: overlap of the two states")
ax.legend()
fig.savefig(output_path + "_hist.png")

print("saved", output_path + ".json, _IQ.png, _hist.png")
plt.show()
