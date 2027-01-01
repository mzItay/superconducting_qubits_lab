r"""Energy relaxation time T1: exponential fit of p1 after a pi pulse.

Reads a measurement saved by mes_T1.py and fits it; nothing is sent to the machine.

Output, next to the measurement:
    fit_T1_q1_<time>.json           results with errors, p-value, references, raw fit
    fit_T1_q1_<time>.png            p1 vs delay with the fit
    fit_T1_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_T1.py
    .\.venv\Scripts\python.exe fit_T1.py data\mes_T1_q1_20261223-120000.csv
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2

# ---------------------------------------------------------------- load data
if len(sys.argv) > 1:
    csv_path = sys.argv[1]
else:  # the newest measurement: the last 19 characters are <date>-<time>.csv
    csv_files = glob.glob(os.path.join("data", "mes_T1_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_T1.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
taus_ns, p1, dp1 = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(0, -2, -1), unpack=True)
taus_us = taus_ns / 1000
n_points = len(taus_us)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("fitting", csv_path)

# ---------------------------------------------------------------- fit
def decay(t, amplitude, T1, baseline):
    return amplitude * np.exp(-t / T1) + baseline


# starting guesses read off the data
amplitude_guess = max(p1[0] - p1[-1], 1e-6)
T1_guess = max((taus_us[-1] - taus_us[0]) / 3, 0.001)
baseline_guess = np.median(p1[-max(2, n_points // 5):])
params, covariance = curve_fit(decay, taus_us, p1, p0=[amplitude_guess, T1_guess, baseline_guess],
                               bounds=([0, 1e-6, -np.inf], np.inf),
                               sigma=dp1, absolute_sigma=True, maxfev=20000)
param_errors = np.sqrt(np.diag(covariance))
amplitude, T1, baseline = params
amplitude_err, T1_err, baseline_err = param_errors

residuals = (p1 - decay(taus_us, *params)) / dp1
chi2_min = np.sum(residuals**2)
degrees_of_freedom = n_points - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)

print(f"{qubit} energy relaxation (reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  T1        = {T1:.2f} +- {T1_err:.2f} us")
print(f"  amplitude = {amplitude:.3f} +- {amplitude_err:.3f}, "
      f"baseline = {baseline:.3f} +- {baseline_err:.3f}")
if taus_us[-1] < 3 * T1:
    print("Warning: the scan is shorter than 3 T1; extend it to resolve the baseline.")
if settings["wait_ns"] / 1000 < 10 * T1:
    print("Warning: the pause between shots is shorter than 10 T1; make it longer.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "t1_us": T1,
    "t1_err_us": T1_err,
    "chi2_red": chi2_red,
    "p_value": p_value,
    "references": measurement["references"],
    "raw_fit": {
        "model": "amplitude * exp(-tau_us / T1_us) + baseline",
        "names": ["amplitude", "T1_us", "baseline"],
        "units": ["1", "us", "1"],
        "values": params,
        "errors": param_errors,
        "covariance": covariance,
        "chi2_red": chi2_red,
        "dof": degrees_of_freedom,
        "uncertainty": "Statistical one-standard-error estimate; excludes calibration uncertainty",
    },
    "settings": settings,
    "data": {
        "tau_us": taus_us,
        "p1": p1,
        "dp1": dp1,
        "p1_fitted": decay(taus_us, *params),
    },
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
x_label = r"Delay after the $\pi$ pulse, $\tau$ (µs)"

# 1) data and fit
t_fine = np.linspace(taus_us[0], taus_us[-1], 1000)
fig, ax = plt.subplots()
data = ax.errorbar(taus_us, p1, yerr=dp1, fmt="o", label="Data")
fit, = ax.plot(t_fine, decay(t_fine, *params), "k", zorder=5, label="Exponential fit")
ax.set_ylim(-0.05, 1.1)
ax.set_xlabel(x_label)
ax.set_ylabel("Population $P_1$")
ax.set_title(rf"{qubit} energy relaxation ($T_1$) after a $\pi$ pulse")
ax.legend(handles=[data, fit], loc="upper right")
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(taus_us, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(x_label)
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(f"Fit residuals: {qubit} energy relaxation ($T_1$)")
fig.savefig(output_path + "_residuals.png")

print("saved", output_path + ".json, .png, _residuals.png")
plt.show()
