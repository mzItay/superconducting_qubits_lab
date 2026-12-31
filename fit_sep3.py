r"""Separation of the three qubit states |0>, |1>, |2> on the I-Q plane.

Reads a measurement saved by mes_sep3.py. The best readout frequency is where the two
closest clouds are furthest apart, compared with their width. There, every shot is given to
the nearest center, which shows how often one shot is right. mes_12.py then reads out at this
frequency. Nothing is sent to the machine.

Output, next to the measurement:
    fit_sep3_q1_<time>.json      best readout frequency, centers, and how often one shot
                                 gives the right state
    fit_sep3_q1_<time>_IQ.png    the shots at the best frequency on the I-Q plane, color-coded
    fit_sep3_q1_<time>_scan.png  distances between the clouds at each readout frequency

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_sep3.py
    .\.venv\Scripts\python.exe fit_sep3.py data\mes_sep3_q1_20261221-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_sep3_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_sep3.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
fr_if = settings["fr_if_hz"]
columns = np.loadtxt(csv_path, delimiter=",", skiprows=1)
readout_ifs = columns[:, 0]
clouds = columns[:, 1:].reshape(-1, 3, 3)  # [readout frequency, state] = (I, Q, width)
centers, widths = clouds[..., :2], clouds[..., 2]
# every shot: readout frequency, then I and Q for each of the three states
shots = np.loadtxt(csv_path.replace("mes_", "shots_"), delimiter=",", skiprows=1)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("reading", csv_path)

# ---------------------------------------------------------------- best readout frequency
PAIRS = [(0, 1), (0, 2), (1, 2)]
# distances in units of the wider cloud of each pair
distances = np.array([np.linalg.norm(centers[:, a] - centers[:, b], axis=-1)
                      / np.maximum(widths[:, a], widths[:, b]) for a, b in PAIRS])
best = int(np.argmax(distances.min(axis=0)))
readout_if = int(readout_ifs[best])
centers_best = centers[best]
# shots_best[shot, state] = (I, Q)
shots_best = shots[shots[:, 0] == readout_if][:, 1:].reshape(-1, 3, 2)
n_shots = len(shots_best)  # of each kind


# ---------------------------------------------------------------- how often is one shot right?
def nearest_state(points):
    """The state whose center is closest to each I-Q point."""
    return np.argmin(np.linalg.norm(points[..., None, :] - centers_best, axis=-1), axis=-1)


assigned = nearest_state(shots_best)  # [shot, prepared state]
# assignment[a, b]: chance that a qubit prepared in b is read as a
assignment = np.array([[np.mean(assigned[:, b] == a) for b in range(3)] for a in range(3)])
p_right = np.diag(assignment)
fidelity = p_right.mean()
fidelity_err = np.sqrt(np.sum(p_right * (1 - p_right)) / n_shots) / 3

print(f"{qubit}: best readout IF {readout_if / 1e6:.4f} MHz, "
      f"{(readout_if - fr_if) / 1e3:+.0f} kHz from f_r")
print("  distances in cloud widths: "
      + ", ".join(f"|{a}>-|{b}> {d:.2f}" for (a, b), d in zip(PAIRS, distances[:, best])))
print("  one shot is right: " + ", ".join(f"|{k}> {100 * p:.1f}%" for k, p in enumerate(p_right))
      + f", average {100 * fidelity:.1f} +- {100 * fidelity_err:.1f}%")
if best in (0, len(readout_ifs) - 1):
    print("Warning: the best frequency is at the edge of the scan.")
if widths[best].max() > 1.5 * widths[best].min():
    print(f"Warning: the |{widths[best].argmax()}> cloud is much wider than the others. Its signal "
          "may be jumping between two values; run again later.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "readout_if_hz": readout_if,  # used by mes_12.py
    "centers": centers_best,      # [state] = [I, Q]
    "widths": widths[best],       # [state]
    "assignment": assignment,     # [read as][prepared]
    "fidelity": fidelity,         # average chance that one shot gives the right state
    "fidelity_err": fidelity_err,
    "scan": {
        "readout_if_hz": readout_ifs,
        "pairs": PAIRS,
        "distances_over_width": distances,  # [pair][readout frequency]
    },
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
# 1) every shot at the best frequency, drawn in turn so that no cloud hides another
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(*shots_best.reshape(-1, 2).T * 1e6, c=np.tile(["C0", "C1", "C2"], n_shots), s=3,
           alpha=0.3, linewidths=0)
for state, marker in enumerate("os^"):
    ax.plot(*centers_best[state] * 1e6, marker, color=f"C{state}", mec="k", ms=9, zorder=5,
            label=rf"$|{state}\rangle$ prepared, mean")
# borders between the regions that are read as |0>, |1> and |2>
grid = np.stack(np.meshgrid(np.linspace(*ax.get_xlim(), 400), np.linspace(*ax.get_ylim(), 400)),
                axis=-1)
ax.contour(grid[..., 0], grid[..., 1], nearest_state(grid / 1e6), levels=[0.5, 1.5], colors="k",
           linewidths=1, linestyles="--")
ax.plot([], [], "k--", lw=1, label="Threshold")  # the borders, for the legend
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(f"{qubit} three-state readout in the I-Q plane")
fig.legend(loc="outside lower center", ncols=2)
fig.savefig(output_path + "_IQ.png")

# 2) distances between the clouds at each readout frequency
fig, ax = plt.subplots()
# each line is a pair of states, so it gets a color that no single state has
for (a, b), distance, style, color in zip(PAIRS, distances, ["o-", "s--", "^-."],
                                          ["#5B2A86", "#C2407E", "#D9A520"]):
    ax.plot(readout_ifs / 1e6, distance, style, color=color, ms=5,
            label=rf"$|{a}\rangle$ and $|{b}\rangle$")
ax.axvline(fr_if / 1e6, color="0.4", lw=1, ls=":", label="Resonance $f_r$")
ax.axvline(readout_if / 1e6, color="0.4", lw=1, ls="--", label="Chosen frequency")
ax.set_ylim(0, 1.4 * distances.max())  # room for the legend
ax.set_xlabel("Readout intermediate frequency (MHz)")
ax.set_ylabel("Distance between means / cloud width")
ax.set_title(f"{qubit} three-state readout: separation at each readout frequency")
ax.legend(loc="upper center", ncols=2)
fig.savefig(output_path + "_scan.png")

print("saved", output_path + ".json, _IQ.png, _scan.png")
plt.show()
