r"""Fidelity of a pi pulse: fit of p1 after N pi pulses.

Reads a measurement saved by mes_fid.py and fits how the even-N and odd-N points
move towards each other.
Nothing is sent to the machine.

Output, next to the measurement:
    fit_fid_q1_<time>.json           error and fidelity of one pulse, p-value,
                                     references, and the raw fit results
    fit_fid_q1_<time>.png            p1 vs N, even and odd N in different colors
    fit_fid_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_fid.py
    .\.venv\Scripts\python.exe fit_fid.py data\mes_fid_q1_20261221-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_fid_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_fid.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
settings = measurement["settings"]
pulse_counts, p1, dp1 = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(0, -2, -1),
                                   unpack=True)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("fitting", csv_path)

# ---------------------------------------------------------------- fit
# Two kinds of errors bring even and odd N together:
#   swing_kept: part of the swing that survives one pulse (1 = no loss); decay, dephasing
#   angle: by how much each pulse misses 180 degrees [rad]; wrong amplitude or length
# midline and amplitude take up the errors of the references (ideal: 0.5 and 0.5).
# The fit uses angle^2, because the sign of the angle can not be seen here.
def p1_model(n_pulses, midline, amplitude, swing_kept, angle_squared):
    # noise can make angle^2 slightly negative; the cosine then continues as a cosh
    angle = np.sqrt(abs(angle_squared))
    swing = np.cos(n_pulses * angle) if angle_squared >= 0 else np.cosh(n_pulses * angle)
    return midline - (-1.0)**n_pulses * amplitude * swing_kept**n_pulses * swing


# chi^2 has several minima in the angle, so start from several values and keep the best
best_fit = None
for angle_guess in [0, 0.002, 0.004, 0.007, 0.01, 0.02, 0.03, 0.06, 0.1, 0.15]:
    guess = [0.5, 0.5, 0.995, angle_guess**2]
    try:
        trial_params, trial_covariance = curve_fit(p1_model, pulse_counts, p1, p0=guess,
                                                   sigma=dp1, absolute_sigma=True)
    except RuntimeError:  # no convergence from this starting point
        continue
    trial_chi2 = np.sum(((p1 - p1_model(pulse_counts, *trial_params)) / dp1)**2)
    if best_fit is None or trial_chi2 < best_fit[0]:
        best_fit = trial_chi2, trial_params, trial_covariance
if best_fit is None:
    raise RuntimeError("The fit failed from every starting point. Check the data.")
chi2_min, params, covariance = best_fit
param_errors = np.sqrt(np.diag(covariance))
midline, amplitude, swing_kept, angle_squared = params
residuals = (p1 - p1_model(pulse_counts, *params)) / dp1
degrees_of_freedom = len(pulse_counts) - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)

# Fidelity here = chance that one pi pulse flips the qubit: (1 + swing_kept cos(angle)) / 2,
# with cos(angle) = 1 - angle^2 / 2
fidelity = (1 + swing_kept * (1 - angle_squared / 2)) / 2
# derivatives by midline, amplitude, swing_kept, angle^2
gradient = np.array([0, 0, (1 - angle_squared / 2) / 2, -swing_kept / 4])
fidelity_err = np.sqrt(gradient @ covariance @ gradient)
angle_deg = np.degrees(np.sqrt(max(angle_squared, 0)))
angle_max_deg = np.degrees(np.sqrt(max(angle_squared, 0) + 2 * param_errors[3]))  # ~2 sigma limit

print(f"{qubit} pi pulses, N = 0 ... {pulse_counts[-1]:.0f}, {settings['n_avg']} shots each "
      f"(reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  fidelity of one pi pulse = {100 * fidelity:.3f} +- {100 * fidelity_err:.3f} %")
print(f"  swing kept per pulse     = {swing_kept:.5f} +- {param_errors[2]:.5f}")
print(f"  angle error per pulse    = {angle_deg:.2f} deg (at most ~{angle_max_deg:.2f}; "
      f"angle^2 = {angle_squared:.1e} +- {param_errors[3]:.1e} rad^2)")

if swing_kept ** pulse_counts[-1] > 0.9:
    print("Warning: the swing barely decays; use more pulses for a precise fidelity.")
if not np.isfinite(fidelity_err):
    print("Warning: the fit covariance does not constrain the fidelity reliably.")

# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "fidelity": fidelity,  # chance that one pi pulse flips the qubit
    "fidelity_err": fidelity_err,
    "swing_kept_per_pulse": swing_kept,
    "swing_kept_per_pulse_err": param_errors[2],
    "angle_error_deg": angle_deg,  # size only, the sign is not measured
    "angle_error_max_deg": angle_max_deg,
    "chi2_red": chi2_red,
    "p_value": p_value,
    "references": measurement["references"],
    "raw_fit": {
        "model": "midline - (-1)^N amplitude swing_kept^N cos(N angle), y = p1",
        "names": ["midline", "amplitude", "swing_kept", "angle^2"],
        "units": ["1", "1", "1", "rad^2"],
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
# even N and odd N: different colors and markers
even = pulse_counts % 2 == 0
PARITIES = [(even, "C0", "o", "Even $N$"), (~even, "C1", "s", "Odd $N$")]

# 1) p1 vs N
fig, ax = plt.subplots()
handles = []
for part, color, marker, label in PARITIES:
    handles.append(ax.errorbar(pulse_counts[part], p1[part], yerr=dp1[part], fmt=marker, lw=0.8,
                               color=color, label=label))
    fit, = ax.plot(pulse_counts[part], p1_model(pulse_counts[part], *params), "k", zorder=5,
                   label="Fit")
ax.set_ylim(-0.05, 1.1)
ax.set_xlabel(r"Number of $\pi$ pulses $N$")
ax.set_ylabel("Population $P_1$")
ax.set_title(rf"{qubit} $\pi$-pulse fidelity: repeated $\pi$ pulses")
ax.legend(handles=[*handles, fit])
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
for part, color, marker, label in PARITIES:
    ax.plot(pulse_counts[part], residuals[part], marker, color=color, label=label)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(r"Number of $\pi$ pulses $N$")
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(rf"Fit residuals: {qubit} repeated $\pi$ pulses")
ax.legend(ncols=2)
fig.savefig(output_path + "_residuals.png")

print("saved", output_path + ".json, .png, _residuals.png")
plt.show()
