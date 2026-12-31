r"""Resonance frequency f_r of a readout resonator: Lorentzian fit.

Reads a measurement saved by mes_fr.py and fits the dip in |I+iQ|^2 with a Lorentzian on
a sloped background. Nothing is sent to the machine.

Output, next to the measurement:
    fit_fr_q1_<time>.json           f_r and FWHM with errors, N_sigma from the config,
                                    p-value, and the raw fit results
    fit_fr_q1_<time>.png            |I+iQ|^2 vs IF with the fit
    fit_fr_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_fr.py
    .\.venv\Scripts\python.exe fit_fr.py data\mes_fr_q1_20261221-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_fr_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_fr.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
readout_ifs, I, dI, Q, dQ, cov_IQ = np.loadtxt(csv_path, delimiter=",", skiprows=1, unpack=True)
config_if = measurement["if_cal_hz"]  # readout IF of the config
n_points = len(readout_ifs)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("fitting", csv_path)

# ---------------------------------------------------------------- fit
# power |I + iQ|^2 and its error
power = I**2 + Q**2
dpower = 2 * np.sqrt((I * dI)**2 + (Q * dQ)**2 + 2 * I * Q * cov_IQ)

offset_MHz = (readout_ifs - config_if) / 1e6


# fwhm = full width at half depth, depth = fraction of the power lost on resonance
def lorentzian(offset_MHz, background, slope, center_offset, fwhm, depth):
    distance = (offset_MHz - center_offset) / (fwhm / 2)  # in half-widths
    return (background + slope * offset_MHz) * (1 - depth / (1 + distance**2))


# starting guesses read off the data
background_guess = np.median(np.r_[power[:15], power[-15:]])
guess = [background_guess, 0, offset_MHz[np.argmin(power)], 0.5, 1 - power.min() / background_guess]
params, covariance = curve_fit(lorentzian, offset_MHz, power, p0=guess,
                               sigma=dpower, absolute_sigma=True)
params[3] = abs(params[3])  # the sign of fwhm has no meaning
param_errors = np.sqrt(np.diag(covariance))
background, slope, center_offset, fwhm, depth = params

residuals = (power - lorentzian(offset_MHz, *params)) / dpower
chi2_min = np.sum(residuals**2)
degrees_of_freedom = n_points - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)

# results in Hz
fr_if = config_if + center_offset * 1e6  # resonance, as an IF
fr_if_err = param_errors[2] * 1e6
# FWHM of the dip; the short readout pulse makes it ~2x wider than the real kappa/2pi
fwhm_hz = fwhm * 1e6
fwhm_err_hz = param_errors[3] * 1e6
# distance of the fitted resonance from the config IF, in fit errors (>= 0)
n_sigma = abs(fr_if - config_if) / fr_if_err

print(f"{qubit} resonator (IF, Lorentzian fit to |I+iQ|^2, "
      f"reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  f_r (IF)  = {fr_if / 1e6:.4f} MHz +- {fr_if_err / 1e3:.1f} kHz")
print(f"  config IF = {config_if / 1e6:.4f} MHz  ->  "
      f"offset {(fr_if - config_if) / 1e3:+.1f} kHz, N_sigma = {n_sigma:.1f}")
print(f"  FWHM      = {fwhm_hz / 1e3:.1f} +- {fwhm_err_hz / 1e3:.1f} kHz")

half_span_MHz = settings["span_hz"] / 2e6
if abs(center_offset) > 0.8 * half_span_MHz:
    print("Warning: the resonance is near the edge of the scan; center the sweep on it.")
if fwhm < 3 * settings["step_hz"] / 1e6:
    print("Warning: fewer than 3 points across the dip; use a smaller step.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "fr_if_hz": fr_if,
    "fr_if_err_hz": fr_if_err,
    "kappa_hz": fwhm_hz,  # FWHM of the dip
    "kappa_err_hz": fwhm_err_hz,
    "if_cal_hz": config_if,
    "n_sigma": n_sigma,  # |fr_if - config_if| / fr_if_err
    "chi2_red": chi2_red,
    "p_value": p_value,
    "raw_fit": {
        "model": "(background + slope x) (1 - depth / (1 + ((x - center_offset)"
                 " / (fwhm/2))^2)), x = (IF - if_cal_hz) / 1 MHz, y = |I+iQ|^2",
        "names": ["background", "slope", "center_offset", "fwhm", "depth"],
        "units": ["V^2", "V^2/MHz", "MHz", "MHz", "1"],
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
if_MHz = readout_ifs / 1e6
if_fine_MHz = config_if / 1e6 + offset_fine
x_label = "Readout intermediate frequency (MHz)"

# 1) data and fit
fig, ax = plt.subplots()
data = ax.errorbar(if_MHz, power * 1e12, yerr=dpower * 1e12, fmt="o", label="Data")
fit, = ax.plot(if_fine_MHz, lorentzian(offset_fine, *params) * 1e12, "k", zorder=5,
               label="Lorentzian fit")
base, = ax.plot(if_fine_MHz, (background + slope * offset_fine) * 1e12, "--", color="0.4",
                label="Fitted background")
ax.set_xlabel(x_label)
ax.set_ylabel("$|I + iQ|^2$ (µV$^2$)")
ax.set_title(f"{qubit} resonator spectroscopy: dip in the readout signal")
ax.legend(handles=[data, fit, base])
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(if_MHz, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(x_label)
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(f"Fit residuals: {qubit} resonator spectroscopy")
fig.savefig(output_path + "_residuals.png")

print("saved", output_path + ".json, .png, _residuals.png")
plt.show()
