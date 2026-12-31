r"""Rabi decay time T_R: fit of long Rabi oscillations.

Reads a measurement saved by mes_Tr.py and fits p1 with a decaying cosine. T_R is the time in
which the swings shrink by a factor e.
Nothing is sent to the machine.

Output, next to the measurement:
    fit_Tr_q1_<time>.json           T_R and Rabi frequency with errors, p-value,
                                    references, and the raw fit results
    fit_Tr_q1_<time>.png            p1 vs pulse length with the fit
    fit_Tr_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_Tr.py
    .\.venv\Scripts\python.exe fit_Tr.py data\mes_Tr_q1_20261221-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_Tr_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_Tr.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
lengths_ns, p1, dp1 = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(0, -2, -1),
                                 unpack=True)
lengths_us = lengths_ns / 1000
n_points = len(lengths_us)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("fitting", csv_path)

# ---------------------------------------------------------------- fit
# t = pulse length [us], f = Rabi frequency [MHz], T_R = decay time [us];
# phase = small shift from the pulse edges (0 for an ideal pulse)
def rabi(t, midline, amplitude, f, T_R, phase):
    envelope = amplitude * np.exp(-t / T_R)
    return midline - envelope * np.cos(2 * np.pi * f * t + phase)


# starting guess for f: the strongest frequency in the data
spectrum = np.abs(np.fft.rfft(p1 - p1.mean(), 8 * n_points))
frequencies = np.fft.rfftfreq(8 * n_points, lengths_us[1] - lengths_us[0])
guess = [p1.mean(), np.ptp(p1) / 2, frequencies[np.argmax(spectrum)],
         lengths_us[-1] / 3, 0]
params, covariance = curve_fit(rabi, lengths_us, p1, p0=guess, sigma=dp1, absolute_sigma=True)
param_errors = np.sqrt(np.diag(covariance))
midline, amplitude, f_rabi_MHz, T_R, phase = params

residuals = (p1 - rabi(lengths_us, *params)) / dp1
chi2_min = np.sum(residuals**2)
degrees_of_freedom = n_points - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)
# p-value of a flat line, must be ~0: this fit can look good on pure noise
flat_line = np.average(p1, weights=1 / dp1**2)
p_flat = chi2.sf(np.sum(((p1 - flat_line) / dp1)**2), len(lengths_us) - 1)
if p_flat > 1e-3:
    print("Warning: no oscillation seen, the data fit a flat line. Ignore the results.")

references = measurement["references"]
T_R_err = param_errors[3]
f_rabi = f_rabi_MHz * 1e6  # [Hz]
f_rabi_err = param_errors[2] * 1e6

print(f"{qubit} Rabi decay (reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  T_R    = {T_R:.2f} +- {T_R_err:.2f} us")
print(f"  p1 swings around {midline:.3f} with amplitude {amplitude:.3f} "
      f"(errors from the references: {references['p1_err_at_0']:.3f} at p1 = 0, "
      f"{references['p1_err_at_1']:.3f} at p1 = 1)")
print(f"  f_Rabi = {f_rabi / 1e6:.5f} +- {f_rabi_err / 1e6:.5f} MHz "
      f"(from T_pi: {500 / settings['t_pi_ns']:.4f} MHz)")

if lengths_us[-1] < T_R:
    print("Warning: the scan is shorter than T_R; extend it to resolve the decay.")
if not np.isfinite(T_R_err) or T_R_err > 0.3 * T_R:
    print("Warning: the fit may not constrain T_R reliably.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "t_r_us": T_R,  # Rabi decay time
    "t_r_err_us": T_R_err,
    "f_rabi_hz": f_rabi,
    "f_rabi_err_hz": f_rabi_err,
    "chi2_red": chi2_red,
    "p_value": p_value,
    "p_flat": p_flat,  # of a flat line; a real oscillation gives ~0
    "references": measurement["references"],
    "raw_fit": {
        "model": "midline - amplitude exp(-t / T_R) cos(2 pi f t + phase),"
                 " t in us, y = p1",
        "names": ["midline", "amplitude", "f", "T_R", "phase"],
        "units": ["1", "1", "MHz", "us", "rad"],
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

# 1) data and fit; (a) all data with the envelope, (b) and (c) the first and the
#    last 2 us with the oscillations
fig, axes = plt.subplot_mosaic([["(a)", "(a)"], ["(b)", "(c)"]], figsize=(7, 6.5))
for name, ax in axes.items():
    ax.set_title(name, loc="left")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Population $p_1$")
    ax.set_ylim(-0.05, 1.25)
top = axes["(a)"]
data = top.errorbar(lengths_us, p1, yerr=dp1, fmt="o", ms=2, lw=0.5, alpha=0.6, label="Data")
t_fine = np.linspace(0, lengths_us[-1], 2000)
envelope = amplitude * np.exp(-t_fine / T_R)
fit, = top.plot(t_fine, midline + envelope, "k", zorder=5, label="Envelope of the fit")
top.plot(t_fine, midline - envelope, "k", zorder=5)
top.legend(handles=[data, fit], loc="upper right", ncols=2)
for ax, part in [(axes["(b)"], lengths_us <= 2), (axes["(c)"], lengths_us >= lengths_us[-1] - 2)]:
    t_fine = np.linspace(lengths_us[part][0], lengths_us[part][-1], 1000)
    data = ax.errorbar(lengths_us[part], p1[part], yerr=dp1[part], fmt="o", label="Data")
    fit, = ax.plot(t_fine, rabi(t_fine, *params), "k", zorder=5, label="Damped cosine fit")
axes["(b)"].legend(handles=[data, fit], loc="upper right", ncols=2)
fig.suptitle(f"{qubit} Rabi decay under a long drive")
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(lengths_us, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(x_label)
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(f"Fit residuals: {qubit} Rabi decay")
fig.savefig(output_path + "_residuals.png")

print("saved", output_path + ".json, .png, _residuals.png")
plt.show()
