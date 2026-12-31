r"""Frequency f12 of the |1> -> |2> transition: Lorentzian fit.

Reads a measurement saved by mes_f12.py and fits the shift of the points from
the tone-off point with a Lorentzian peak. It also gives the anharmonicity, f12 - f01.
Nothing is sent to the machine.

Output, next to the measurement:
    fit_f12_q1_<time>.json           f12, anharmonicity and FWHM with errors, N_sigma
                                     from the expected f12, p-value, raw fit results
    fit_f12_q1_<time>.png            shift vs drive IF with the fit
    fit_f12_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_f12.py
    .\.venv\Scripts\python.exe fit_f12.py data\mes_f12_q1_20261221-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_f12_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_f12.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
drive_ifs, shift, dshift = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(0, -2, -1),
                                      unpack=True)
expected_if = measurement["if_expected_hz"]  # from f01 and qolab's anharmonicity
n_points = len(drive_ifs)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("fitting", csv_path)

# ---------------------------------------------------------------- fit
offset_MHz = (drive_ifs - expected_if) / 1e6


# the shift is proportional to the population of |2>
def lorentzian(offset_MHz, background, height, center_offset, fwhm):
    return background + height / (1 + ((offset_MHz - center_offset) / (fwhm / 2))**2)


# starting guesses read off the data
background_guess = np.median(shift)
height_guess = shift.max() - background_guess
above_half = shift > background_guess + height_guess / 2
fwhm_guess = max(np.sum(np.gradient(offset_MHz)[above_half]), 2 * np.diff(offset_MHz).min())
guess = [background_guess, height_guess, offset_MHz[np.argmax(shift)], fwhm_guess]
params, covariance = curve_fit(lorentzian, offset_MHz, shift, p0=guess,
                               sigma=dshift, absolute_sigma=True)
params[3] = abs(params[3])  # the sign of fwhm has no meaning
param_errors = np.sqrt(np.diag(covariance))
background, height, center_offset, fwhm = params

residuals = (shift - lorentzian(offset_MHz, *params)) / dshift
chi2_min = np.sum(residuals**2)
degrees_of_freedom = n_points - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)

# results in Hz
f12_if = expected_if + center_offset * 1e6  # as an IF
f12_if_err = param_errors[2] * 1e6
fwhm_hz = fwhm * 1e6
fwhm_err_hz = param_errors[3] * 1e6
# distance of the fitted f12 from the expected value, in fit errors (>= 0)
n_sigma = abs(f12_if - expected_if) / f12_if_err
# both frequencies have the same drive LO, so their IFs can be subtracted
anharmonicity = f12_if - measurement["f01_if_hz"]
anharmonicity_err = np.hypot(f12_if_err, measurement["f01_if_err_hz"])

print(f"{qubit} 1 -> 2 (IF, Lorentzian fit to the shift from the off point, "
      f"reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  f12 (IF)  = {f12_if / 1e6:.4f} MHz +- {f12_if_err / 1e3:.1f} kHz")
print(f"  expected  = {expected_if / 1e6:.4f} MHz  ->  "
      f"offset {(f12_if - expected_if) / 1e3:+.1f} kHz, N_sigma = {n_sigma:.1f}")
print(f"  f12 - f01 = {anharmonicity / 1e6:.4f} MHz +- {anharmonicity_err / 1e3:.1f} kHz"
      "  (anharmonicity)")
print(f"  FWHM      = {fwhm_hz / 1e3:.1f} +- {fwhm_err_hz / 1e3:.1f} kHz")

if abs(center_offset) > 0.8 * (offset_MHz[-1] - offset_MHz[0]) / 2:
    print("Warning: f12 is near the edge of the scan; center the sweep on it.")
if fwhm < 3 * np.diff(offset_MHz).min():
    print("Warning: fewer than 3 points across the peak; use a smaller step.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "f12_if_hz": f12_if,
    "f12_if_err_hz": f12_if_err,
    "anharmonicity_hz": anharmonicity,  # f12 - f01
    "anharmonicity_err_hz": anharmonicity_err,
    "fwhm_hz": fwhm_hz,
    "fwhm_err_hz": fwhm_err_hz,
    "if_expected_hz": expected_if,
    "n_sigma": n_sigma,  # |f12_if - expected_if| / f12_if_err
    "chi2_red": chi2_red,
    "p_value": p_value,
    "raw_fit": {
        "model": "background + height / (1 + ((x - center_offset) / (fwhm/2))^2),"
                 " x = (IF - if_expected_hz) / 1 MHz, y = shift",
        "names": ["background", "height", "center_offset", "fwhm"],
        "units": ["V", "V", "MHz", "MHz"],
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
offset_fine = np.linspace(offset_MHz[0], offset_MHz[-1], 2000)
if_MHz = drive_ifs / 1e6
if_fine_MHz = expected_if / 1e6 + offset_fine
x_label = "Drive intermediate frequency (MHz)"

# 1) data and fit
fig, ax = plt.subplots()
data = ax.errorbar(if_MHz, shift * 1e6, yerr=dshift * 1e6, fmt="o", label="Data")
fit, = ax.plot(if_fine_MHz, lorentzian(offset_fine, *params) * 1e6, "k", zorder=5,
               label="Lorentzian fit")
ax.set_xlabel(x_label)
ax.set_ylabel("Signal change from tone off (µV)")
ax.set_title(f"{qubit} qubit spectroscopy: response to a weak drive, "
             r"$|1\rangle$–$|2\rangle$ transition")
ax.legend(handles=[data, fit])
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(if_MHz, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(x_label)
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(rf"Fit residuals: {qubit} qubit spectroscopy, $|1\rangle$–$|2\rangle$ transition")
fig.savefig(output_path + "_residuals.png")

print("saved", output_path + ".json, .png, _residuals.png")
plt.show()
