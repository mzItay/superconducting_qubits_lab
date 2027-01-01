r"""Dephasing time T2*: fit of Ramsey fringes.

Reads a measurement saved by mes_T2star.py and fits it; nothing is sent to the machine.
One frequency is fitted. If that fit is bad (p-value below 0.1%), two frequencies are used: the
fringes can beat, because f01 takes two values, ~30 kHz apart. f01 is then the average of the
two values, weighted by their amplitudes.

Output, next to the measurement:
    fit_T2star_q1_<time>.json           results with errors, p-value, references, raw fit
    fit_T2star_q1_<time>.png            p1 vs delay with the fit
    fit_T2star_q1_<time>_residuals.png  (data - fit) / error
    fit_T2star_q1_<time>_frequencies.png  spectrum of the fringes: two f01 give two peaks

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_T2star.py
    .\.venv\Scripts\python.exe fit_T2star.py data\mes_T2star_q1_20261223-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_T2star_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_T2star.py first.")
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
# t and T2_star are in us, f in MHz, the phase in radians
def ramsey(t, amplitude, T2_star, f, phase, midline):
    return amplitude * np.exp(-t / T2_star) * np.cos(2 * np.pi * f * t + phase) + midline


# The same with two frequencies. f is their average, weighted by amplitude, and weight is the
# share of the lower one, f_low.
def two_lines(f, split, weight):
    f_low = f - (1 - weight) * split
    return f_low, f_low + split


def ramsey_two(t, amplitude, T2_star, f, phase, midline, split, weight):
    f_low, f_high = two_lines(f, split, weight)
    return (ramsey(t, weight * amplitude, T2_star, f_low, phase, midline)
            + ramsey(t, (1 - weight) * amplitude, T2_star, f_high, phase, 0))


detuning = settings["offset_hz"]
detuning_MHz = abs(detuning) / 1e6
tau_step_us = settings["dt_ns"] / 1000
nyquist_MHz = 1 / (2 * tau_step_us)
span_us = taus_us[-1] - taus_us[0]

# starting guesses for f: the strongest frequency in the data (near the detuning) and the
# detuning itself
fft_size = max(2048, 8 * 2**int(np.ceil(np.log2(n_points))))
fft_frequencies = np.fft.rfftfreq(fft_size, d=tau_step_us)
fft_magnitude = np.abs(np.fft.rfft(p1 - np.mean(p1), n=fft_size))
valid = (fft_frequencies > 0) & (fft_frequencies < nyquist_MHz)
near_detuning = (valid & (fft_frequencies >= 0.5 * detuning_MHz)
                 & (fft_frequencies <= 1.5 * detuning_MHz))
if np.any(near_detuning):
    valid = near_detuning
frequency_guesses = [fft_frequencies[valid][np.argmax(fft_magnitude[valid])]]
if detuning_MHz > 0:
    frequency_guesses.append(detuning_MHz)

# start from several points and keep the best fit; a linear fit of a cosine and a sine
# gives the amplitude, phase and midline to start from
best_fit = None
for f_guess in frequency_guesses:
    for T2_guess in [span_us / 3, span_us / 10]:
        T2_guess = max(T2_guess, 0.001)
        envelope = np.exp(-taus_us / T2_guess)
        angle = 2 * np.pi * f_guess * taus_us
        design = np.column_stack([envelope * np.cos(angle), envelope * np.sin(angle),
                                  np.ones(n_points)])
        cosine, sine, midline_guess = np.linalg.lstsq(design / dp1[:, None], p1 / dp1,
                                                      rcond=None)[0]
        amplitude_guess = max(np.hypot(cosine, sine), 1e-6)
        phase_guess = np.arctan2(-sine, cosine)
        try:
            trial_params, trial_covariance = curve_fit(
                ramsey, taus_us, p1,
                p0=[amplitude_guess, T2_guess, f_guess, phase_guess, midline_guess],
                bounds=([0, 1e-6, 0, -np.inf, -np.inf],
                        [np.inf, np.inf, nyquist_MHz, np.inf, np.inf]),
                sigma=dp1, absolute_sigma=True, maxfev=20000)
        except (RuntimeError, ValueError):  # no convergence from this starting point
            continue
        trial_chi2 = np.sum(((p1 - ramsey(taus_us, *trial_params)) / dp1)**2)
        if best_fit is None or trial_chi2 < best_fit[0]:
            best_fit = trial_chi2, trial_params, trial_covariance
if best_fit is None:
    raise RuntimeError("The fit failed from every starting point. Check the data.")
chi2_min, params, covariance = best_fit
amplitude, T2_star, f_ramsey, phase, midline = params
one_frequency_chi2_red = chi2_min / (n_points - len(params))
one_frequency_p_value = chi2.sf(chi2_min, n_points - len(params))
p1_one_frequency = ramsey(taus_us, *params)
model = ramsey
line_frequencies, line_weights = [f_ramsey], [1.0]

# Two frequencies: start from the fit above, which sits on the stronger line. The average
# is then a little above it (if the lower line is the stronger one) or below it.
best_two = None
for split_guess in [0.015, 0.03, 0.045]:
    for weight_guess, average_offset in [(0.25, -0.25), (0.75, 0.25)]:
        try:
            trial_params, trial_covariance = curve_fit(
                ramsey_two, taus_us, p1,
                p0=[amplitude, T2_star, max(f_ramsey + average_offset * split_guess, 0.001),
                    phase, midline, split_guess, weight_guess],
                bounds=([0, 1e-6, 0, -np.inf, -np.inf, 0, 0],
                        [np.inf, np.inf, nyquist_MHz, np.inf, np.inf, nyquist_MHz, 1]),
                sigma=dp1, absolute_sigma=True, maxfev=20000)
        except (RuntimeError, ValueError):  # no convergence from this starting point
            continue
        trial_chi2 = np.sum(((p1 - ramsey_two(taus_us, *trial_params)) / dp1)**2)
        if best_two is None or trial_chi2 < best_two[0]:
            best_two = trial_chi2, trial_params, trial_covariance
# use it only if one frequency does not describe the data (p-value < 0.1%), and if chi^2 drops by
# more than noise would do with two extra parameters (chance < 0.1%)
two_frequencies = (one_frequency_p_value < 1e-3 and best_two is not None
                   and chi2.sf(chi2_min - best_two[0], 2) < 1e-3)
if two_frequencies:
    model = ramsey_two
    chi2_min, params, covariance = best_two
    split, weight = params[5:]
    line_frequencies, line_weights = two_lines(params[2], split, weight), [weight, 1 - weight]

param_errors = np.sqrt(np.diag(covariance))
amplitude, T2_star, f_ramsey, phase, midline = params[:5]
amplitude_err, T2_star_err, f_ramsey_err, phase_err, midline_err = param_errors[:5]
residuals = (p1 - model(taus_us, *params)) / dp1
degrees_of_freedom = n_points - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)

# The fringes give only the distance between the drive and f01, not which one is higher. The
# drive was at the fitted f01 + detuning, so with a positive detuning f01 is below the drive,
# unless f01 has moved by more than the detuning.
f01_correction = detuning - np.sign(detuning) * f_ramsey * 1e6  # from the f01 used in the run
f01_if = settings["f01_if_hz"] + f01_correction
# the same for each line
line_f01_ifs = (settings["f01_if_hz"] + detuning
                - np.sign(detuning) * np.array(line_frequencies) * 1e6)

print(f"{qubit} Ramsey fringes (reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}):")
print(f"  T2*       = {T2_star:.2f} +- {T2_star_err:.2f} us")
print(f"  frequency = {f_ramsey * 1e3:.2f} +- {f_ramsey_err * 1e3:.2f} kHz  ->  "
      f"f01 (IF) = {f01_if / 1e6:.4f} MHz, {f01_correction / 1e3:+.2f} kHz from the value used")
if two_frequencies:
    print("  average of two lines, weighted by amplitude: "
          + ", ".join(f"{line / 1e6:.4f} MHz ({100 * share:.0f}%)"
                      for line, share in zip(line_f01_ifs, line_weights)))
    print(f"  two lines {1e3 * split:.1f} +- {1e3 * param_errors[5]:.1f} kHz apart "
          f"(one line alone: reduced chi^2 = {one_frequency_chi2_red:.2f})")
print(f"  amplitude = {amplitude:.3f} +- {amplitude_err:.3f}, "
      f"midline = {midline:.3f} +- {midline_err:.3f}, "
      f"phase = {phase:.2f} +- {phase_err:.2f} rad")
if taus_us[-1] < 2 * T2_star:
    print("Warning: the scan is shorter than 2 T2*; extend it to resolve the decay.")
if not np.isfinite(T2_star_err):
    print("Warning: the fit does not constrain T2* reliably.")

# ---------------------------------------------------------------- save
raw_model = ("amplitude * exp(-tau_us / T2_star_us) * cos(2*pi*f_MHz*tau_us + phase_rad)"
             " + midline")
raw_names = ["amplitude", "T2_star_us", "f_MHz", "phase_rad", "midline"]
raw_units = ["1", "us", "MHz", "rad", "1"]
if two_frequencies:
    raw_model = ("amplitude * exp(-tau_us / T2_star_us)"
                 " * (weight * cos(2*pi*f_low*tau_us + phase_rad)"
                 " + (1 - weight) * cos(2*pi*(f_low + split_MHz)*tau_us + phase_rad)) + midline;"
                 " f_low = f_MHz - (1 - weight) * split_MHz")
    raw_names += ["split_MHz", "weight"]
    raw_units += ["MHz", "1"]

results = {
    "qubit": qubit,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    "t2star_us": T2_star,
    "t2star_err_us": T2_star_err,
    "ramsey_frequency_hz": f_ramsey * 1e6,
    "ramsey_frequency_err_hz": f_ramsey_err * 1e6,
    # f01 from the fringes, and its distance from the f01 used in the run; right if that
    # distance is smaller than the detuning
    "f01_if_hz": f01_if,
    "f01_if_err_hz": f_ramsey_err * 1e6,
    "f01_correction_hz": f01_correction,
    # one line, or two lines whose weighted average is f01_if_hz
    "line_f01_if_hz": line_f01_ifs,
    "line_weights": line_weights,
    "one_frequency_chi2_red": one_frequency_chi2_red,
    "one_frequency_p_value": one_frequency_p_value,
    "chi2_red": chi2_red,
    "p_value": p_value,
    "references": measurement["references"],
    "raw_fit": {
        "model": raw_model,
        "names": raw_names,
        "units": raw_units,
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
        "p1_fitted": model(taus_us, *params),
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
x_label = r"Delay between the $\pi/2$ pulses, $\tau$ (µs)"

# 1) data and fit
t_fine = np.linspace(taus_us[0], taus_us[-1], 4000)

fig, ax = plt.subplots()
data = ax.errorbar(taus_us, p1, yerr=dp1, fmt="o", label="Data")
fit, = ax.plot(t_fine, model(t_fine, *params), "k", zorder=5,
               label="Two-frequency fit" if two_frequencies else "Damped cosine fit")
half = ax.axhline(0.5, color="0.4", lw=1, ls="--", label="$P_1 = 1/2$")  # no coherence left
ax.set_ylim(-0.05, 1.1)
ax.set_xlabel(x_label)
ax.set_ylabel("Population $P_1$")
ax.set_title(f"{qubit} dephasing ($T_2^*$): Ramsey fringes")
ax.legend(handles=[data, fit, half], loc="upper right")
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(taus_us, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(x_label)
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(f"Fit residuals: {qubit} Ramsey fringes")
fig.savefig(output_path + "_residuals.png")

# 3) frequencies in the fringes
def spectrum(p1_values):
    return np.abs(np.fft.rfft(p1_values - np.mean(p1_values), n=fft_size))


highest = np.max(spectrum(p1))
fig, ax = plt.subplots()
ax.plot(fft_frequencies * 1e3, spectrum(p1) / highest, lw=2.5, label="Data")
ax.plot(fft_frequencies * 1e3, spectrum(model(taus_us, *params)) / highest, "k", zorder=5,
        label="Two-frequency fit" if two_frequencies else "One-frequency fit")
if two_frequencies:
    ax.plot(fft_frequencies * 1e3, spectrum(p1_one_frequency) / highest, "--", color="0.55",
            label="One-frequency fit")
for k, f in enumerate(line_frequencies):
    ax.axvline(f * 1e3, color="0.4", ls=":", label="Fitted frequency" if k == 0 else None)
ax.set_xlim(0, 2 * f_ramsey * 1e3)
ax.set_ylim(0, 1.1)
ax.set_xlabel(r"Fringe frequency $|f_\mathrm{drive} - f_{01}|$ (kHz)")
ax.set_ylabel("Fourier amplitude (normalized)")
ax.set_title(f"{qubit} Ramsey fringes: frequency spectrum")
ax.legend()
fig.savefig(output_path + "_frequencies.png")

print("saved", output_path + ".json, .png, _residuals.png, _frequencies.png")
plt.show()
