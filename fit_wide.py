r"""The six resonator dips in a wide readout sweep.

Reads a measurement saved by mes_wide.py. The dip nearest to a qubit's readout frequency in
the config belongs to that qubit; its position is the deepest point, without a curve fit
(fit_fr.py does that). Nothing is sent to the machine.

Output, next to the measurement:
    fit_wide_q1_<time>.json  IF and depth of each dip
    fit_wide_q1_<time>.png   |I+iQ|^2 vs IF, the six dips named, the chosen one on a gray band

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_wide.py
    .\.venv\Scripts\python.exe fit_wide.py data\mes_wide_q1_20261221-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_wide_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_wide.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
readout_ifs, I, Q = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(0, 1, 3), unpack=True)
power = I**2 + Q**2
output_path = csv_path[:-4].replace("mes_", "fit_")
print("reading", csv_path)

# ---------------------------------------------------------------- the six dips
# deepest point within 3 MHz of each resonator's readout IF in the config
dips = {}
for name, config_if in measurement["config_ifs_hz"].items():
    nearby = np.flatnonzero(np.abs(readout_ifs - config_if) < 3e6)
    deepest = nearby[np.argmin(power[nearby])]
    dips[name] = {"dip_if_hz": int(readout_ifs[deepest]), "if_cal_hz": config_if,
                  "depth": 1 - power[deepest] / np.median(power[nearby])}
    print(f"{name}: dip at IF {readout_ifs[deepest] / 1e6:9.2f} MHz "
          f"(config {config_if / 1e6:9.2f}), depth {100 * dips[name]['depth']:.0f}%"
          + ("   <-- chosen" if name == qubit else ""))

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "dip_if_hz": dips[qubit]["dip_if_hz"],  # the chosen qubit
    # the dip is anywhere within one step: standard deviation of a flat distribution
    "dip_if_err_hz": settings["step_hz"] / np.sqrt(12),
    "depth": dips[qubit]["depth"],          # fraction of the power lost
    "dips": dips,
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
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(readout_ifs / 1e6, power * 1e6, lw=0.7)
for name, dip in dips.items():
    f_dip = dip["dip_if_hz"] / 1e6
    if name == qubit:
        ax.axvspan(f_dip - 4, f_dip + 4, color="0.8", lw=0)
    ax.annotate(name, (f_dip, power.max() * 1e6), xytext=(0, 6), textcoords="offset points",
                ha="center", fontweight="bold" if name == qubit else "normal")
ax.annotate("LO", (0, 0), xytext=(8, 4), textcoords="offset points")  # not a resonator
ax.set_ylim(0, 1.15 * power.max() * 1e6)
ax.set_xlabel("Readout intermediate frequency (MHz)")
ax.set_ylabel("$|I + iQ|^2$ (mV$^2$)")
ax.set_title(f"Wide readout sweep: dips of the six resonators, {qubit} marked")
fig.savefig(output_path + ".png")

print("saved", output_path + ".json, .png")
plt.show()
