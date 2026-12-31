r"""Length of a pi pulse between |1> and |2>, T_pi12: fit of short Rabi oscillations.

Reads a measurement saved by mes_Tpi12.py and fits the oscillations with a slowly decaying cosine.
Half a period is T_pi12.
Nothing is sent to the machine.

Output, next to the measurement:
    fit_Tpi12_q1_<time>.json           T_pi12 and Rabi frequency with errors, N_sigma from
                                       the expected value, p-value, and the raw fit
    fit_Tpi12_q1_<time>.png            shift vs pulse length with the fit
    fit_Tpi12_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_Tpi12.py
    .\.venv\Scripts\python.exe fit_Tpi12.py data\mes_Tpi12_q1_20261221-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_Tpi12_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_Tpi12.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
lengths_ns, shift, dshift = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(0, -2, -1),
                                       unpack=True)
lengths_us = lengths_ns / 1000
n_points = len(lengths_us)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("fitting", csv_path)

# ---------------------------------------------------------------- fit
# the shift is proportional to the population of |2>;
# t = pulse length [us], f = Rabi frequency [MHz], decay_rate in 1/us;
# phase = small shift from the pulse edges (0 for an ideal pulse)
def rabi(t, midline, amplitude, f, decay_rate, phase):
    envelope = amplitude * np.exp(-decay_rate * t)
    return midline - envelope * np.cos(2 * np.pi * f * t + phase)


# starting guess for f: the strongest frequency in the data
spectrum = np.abs(np.fft.rfft(shift - shift.mean(), 8 * n_points))
frequencies = np.fft.rfftfreq(8 * n_points, lengths_us[1] - lengths_us[0])
guess = [shift.mean(), np.ptp(shift) / 2, frequencies[np.argmax(spectrum)], 0.02, 0]
params, covariance = curve_fit(rabi, lengths_us, shift, p0=guess, sigma=dshift, absolute_sigma=True)
param_errors = np.sqrt(np.diag(covariance))
midline, amplitude, f_rabi_MHz, decay_rate, phase = params

residuals = (shift - rabi(lengths_us, *params)) / dshift
chi2_min = np.sum(residuals**2)
degrees_of_freedom = n_points - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)
# p-value of a flat line, must be ~0: this fit can look good on pure noise
flat_line = np.average(shift, weights=1 / dshift**2)
p_flat = chi2.sf(np.sum(((shift - flat_line) / dshift)**2), len(lengths_us) - 1)
if p_flat > 1e-3:
    print("Warning: no oscillation seen, the data fit a flat line. Ignore the results.")

f_rabi = f_rabi_MHz * 1e6  # [Hz]
f_rabi_err = param_errors[2] * 1e6
T_pi = 1e9 / (2 * f_rabi)  # half a period [ns]
T_pi_err = T_pi * f_rabi_err / f_rabi
# distance of T_pi from the expected value, in fit errors (>= 0)
expected_T_pi = measurement["t_pi_expected_ns"]
n_sigma = abs(T_pi - expected_T_pi) / T_pi_err

print(f"{qubit} pi pulse 1 -> 2 (reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  T_pi12   = {T_pi:.2f} +- {T_pi_err:.2f} ns at this drive amplitude")
print(f"  expected = {expected_T_pi:.2f} ns  ->  N_sigma = {n_sigma:.1f}")
print(f"  f_Rabi   = {f_rabi / 1e6:.4f} +- {f_rabi_err / 1e6:.4f} MHz")

if 1 / (f_rabi_MHz * (lengths_us[1] - lengths_us[0])) < 4:
    print("Warning: fewer than four points per Rabi period; use a smaller step.")
if f_rabi_MHz * lengths_us[-1] < 2:
    print("Warning: fewer than two Rabi periods; scan longer pulses.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "t_pi_ns": T_pi,
    "t_pi_err_ns": T_pi_err,
    "f_rabi_hz": f_rabi,
    "f_rabi_err_hz": f_rabi_err,
    "t_pi_expected_ns": expected_T_pi,  # from T_pi, with the factor sqrt(2)
    "n_sigma": n_sigma,                 # |t_pi - expected_t_pi| / t_pi_err
    "chi2_red": chi2_red,
    "p_value": p_value,
    "p_flat": p_flat,  # of a flat line; a real oscillation gives ~0
    "raw_fit": {
        "model": "midline - amplitude exp(-decay_rate t) cos(2 pi f t + phase),"
                 " t in us, y = shift",
        "names": ["midline", "amplitude", "f", "decay_rate", "phase"],
        "units": ["V", "V", "MHz", "1/us", "rad"],
        "values": params,
        "errors": param_errors,
        "covariance": covariance,
        "chi2_red": chi2_red,
        "dof": degrees_of_freedom,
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
x_label = "Drive pulse length $t$ (µs)"

# 1) data and fit
t_fine = np.linspace(lengths_us[0], lengths_us[-1], 2000)
fig, ax = plt.subplots()
data = ax.errorbar(lengths_us, shift * 1e6, yerr=dshift * 1e6, fmt="o", label="Data")
fit, = ax.plot(t_fine, rabi(t_fine, *params) * 1e6, "k", zorder=5, label="Damped cosine fit")
ax.set_xlabel(x_label)
ax.set_ylabel("Signal change, drive on $-$ off (µV)")
ax.set_ylim(top=1.25 * np.max(shift) * 1e6)  # room for the legend
ax.set_title(rf"{qubit} $\pi$-pulse calibration: Rabi oscillations, "
             r"$|1\rangle$–$|2\rangle$ transition")
ax.legend(handles=[data, fit], loc="upper right", ncols=2)
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(lengths_us, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(x_label)
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(rf"Fit residuals: {qubit} Rabi oscillations, $|1\rangle$–$|2\rangle$ transition")
fig.savefig(output_path + "_residuals.png")

print("saved", output_path + ".json, .png, _residuals.png")
plt.show()
