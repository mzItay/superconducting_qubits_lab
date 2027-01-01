r"""Coherence time T2 from a Hahn echo: exponential fit.

Reads a measurement saved by mes_T2echo.py and fits it; nothing is sent to the machine.

Output, next to the measurement:
    fit_T2echo_q1_<time>.json           results with errors, p-value, references, raw fit
    fit_T2echo_q1_<time>.png            p1 vs delay with the fit
    fit_T2echo_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_T2echo.py
    .\.venv\Scripts\python.exe fit_T2echo.py data\mes_T2echo_q1_20261223-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_T2echo_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_T2echo.py first.")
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
# The total delay tau does not include the refocusing pulse itself. With the same phase for all
# pulses p1 is near 0 at short tau and approaches 0.5. The amplitude is signed, so the fit also
# works for the opposite last pi/2 pulse.
def echo(t, amplitude, T2, baseline):
    return baseline + amplitude * np.exp(-t / T2)


# starting guesses read off the data
span_us = taus_us[-1] - taus_us[0]
baseline_guess = np.median(p1[-max(2, n_points // 5):])
amplitude_guess = p1[0] - baseline_guess

# start from several values of T2 and keep the best fit
best_fit = None
for T2_guess in [span_us / 3, span_us / 10, span_us]:
    guess = [amplitude_guess, max(T2_guess, 0.001), baseline_guess]
    try:
        trial_params, trial_covariance = curve_fit(
            echo, taus_us, p1, p0=guess, bounds=([-np.inf, 1e-6, -np.inf], np.inf),
            sigma=dp1, absolute_sigma=True, maxfev=20000)
    except RuntimeError:  # no convergence from this starting point
        continue
    trial_chi2 = np.sum(((p1 - echo(taus_us, *trial_params)) / dp1)**2)
    if best_fit is None or trial_chi2 < best_fit[0]:
        best_fit = trial_chi2, trial_params, trial_covariance
if best_fit is None:
    raise RuntimeError("The fit failed from every starting point. Check the data.")
chi2_min, params, covariance = best_fit
param_errors = np.sqrt(np.diag(covariance))
amplitude, T2, baseline = params
amplitude_err, T2_err, baseline_err = param_errors

residuals = (p1 - echo(taus_us, *params)) / dp1
degrees_of_freedom = n_points - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)

print(f"{qubit} Hahn echo (reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  T2 (echo) = {T2:.2f} +- {T2_err:.2f} us")
print(f"  amplitude = {amplitude:.3f} +- {amplitude_err:.3f}, "
      f"baseline = {baseline:.3f} +- {baseline_err:.3f}")
if taus_us[-1] < 3 * T2:
    print("Warning: the scan is shorter than 3 T2; extend it to resolve the baseline.")
if settings["dt_ns"] / 1000 > T2 / 5:
    print("Warning: fewer than five points per T2; use a smaller step.")
if not np.isfinite(T2_err) or abs(amplitude) < 3 * amplitude_err:
    print("Warning: the fit may not constrain T2 reliably.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "t2echo_us": T2,
    "t2echo_err_us": T2_err,
    "chi2_red": chi2_red,
    "p_value": p_value,
    "references": measurement["references"],
    "raw_fit": {
        "model": "baseline + amplitude * exp(-tau_us / T2_us)",
        "names": ["amplitude", "T2_us", "baseline"],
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
        "p1_fitted": echo(taus_us, *params),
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
x_label = r"Total delay $\tau$ (µs)"

# 1) data and fit
t_fine = np.linspace(taus_us[0], taus_us[-1], 1000)
fig, ax = plt.subplots()
data = ax.errorbar(taus_us, p1, yerr=dp1, fmt="o", label="Data")
fit, = ax.plot(t_fine, echo(t_fine, *params), "k", zorder=5, label="Exponential fit")
half = ax.axhline(0.5, color="0.4", lw=1, ls="--", label="$P_1 = 1/2$")  # no coherence left
ax.set_ylim(-0.05, 1.1)
ax.set_xlabel(x_label)
ax.set_ylabel("Population $P_1$")
ax.set_title(f"{qubit} coherence ($T_2$): Hahn echo")
ax.legend(handles=[data, fit, half], loc="upper right")
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(taus_us, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(x_label)
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(f"Fit residuals: {qubit} Hahn echo")
fig.savefig(output_path + "_residuals.png")

print("saved", output_path + ".json, .png, _residuals.png")
plt.show()
