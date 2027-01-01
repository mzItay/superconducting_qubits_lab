r"""Fit a measurement of the |1> -> |2> transition, saved by mes_12.py.

    T1       p1 and p2 while the qubit falls |2> -> |1> -> |0>: lifetimes of |2> and |1>
    Tr       decaying Rabi oscillations of p2 - p1
    T2star   Ramsey fringes, with one or two frequencies (as in fit_T2star.py)
    T2echo   exponential decay of the Hahn echo
    fid      p2 - p1 after N pi pulses (as in fit_fid.py), and the leak to |0>
Nothing is sent to the machine.

Output, next to the measurement (here for T1):
    fit_12_T1_q1_<time>.json           results with errors, p-value, raw fit
    fit_12_T1_q1_<time>.png            data with the fit
    fit_12_T1_q1_<time>_residuals.png  (data - fit) / error

Run from this folder (default: the newest measurement):
    .\.venv\Scripts\python.exe fit_12.py
    .\.venv\Scripts\python.exe fit_12.py data\mes_12_T1_q1_20261227-120000.csv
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
    csv_files = glob.glob(os.path.join("data", "mes_12_*.csv"))
    if not csv_files:
        raise FileNotFoundError("No measurement in data/: run mes_12.py first.")
    csv_path = max(csv_files, key=lambda path: path[-19:])
with open(csv_path[:-4] + ".json") as file:
    measurement = json.load(file)  # settings of the measurement
qubit = measurement["qubit"]
experiment = measurement["experiment"]
settings = measurement["settings"]
sweep_values, sign, _, _, _, _, _, p0, dp0, p1, dp1, p2, dp2, cov_p1p2 = np.loadtxt(
    csv_path, delimiter=",", skiprows=1, unpack=True)
output_path = csv_path[:-4].replace("mes_", "fit_")
print("fitting", csv_path)

# ---------------------------------------------------------------- what is fitted
# t: times in us (fid: number of pulses); y, dy: data and errors
if experiment in ("T2star", "T2echo"):
    # difference between the two signs of the last pulse: only coherence is left
    plus, minus = sign > 0, sign < 0
    t = sweep_values[plus] / 1000
    y, dy = p2[plus] - p2[minus], np.hypot(dp2[plus], dp2[minus])
    y_label = "Ramsey signal $P_2^+ - P_2^-$"
    if experiment == "T2echo":  # with + the echo ends in |1>, so turn it over
        y, y_label = -y, "Echo signal $P_2^- - P_2^+$"
elif experiment in ("Tr", "fid"):
    # p2 - p1 swings around 0 even while the qubit slowly decays to |0>
    t = sweep_values / 1000 if experiment == "Tr" else sweep_values
    y, dy = p2 - p1, np.sqrt(dp1**2 + dp2**2 - 2 * cov_p1p2)
    y_label = "$P_2 - P_1$" if experiment == "Tr" else "$P_2 - P_1$ and $P_0$"
elif experiment == "T1":
    # p1 and p2 are fitted together, one after the other in one long list
    t = np.concatenate([sweep_values, sweep_values]) / 1000
    y, dy = np.concatenate([p1, p2]), np.concatenate([dp1, dp2])
    y_label = "Population"

# covariance matrix of y; only in T1 are the values not independent
y_cov = np.diag(dy**2)
if experiment == "T1":
    n_delays = len(sweep_values)
    points = np.arange(n_delays)
    y_cov[points, points + n_delays] = y_cov[points + n_delays, points] = cov_p1p2


# ---------------------------------------------------------------- models
def cascade(t, start_2, T1_2, start_1, T1_1, baseline_1, baseline_2):
    """|2> decays to |1> with lifetime T1_2, and |1> to |0> with lifetime T1_1.

    start_2 and start_1 are the populations of |2> and |1> at the start. Returns p1, then p2.
    """
    t = t[:len(t) // 2]
    decay_2, decay_1 = np.exp(-t / T1_2), np.exp(-t / T1_1)
    fed_from_2 = start_2 * T1_1 / (T1_2 - T1_1) * (decay_2 - decay_1)
    return np.concatenate([start_1 * decay_1 + fed_from_2 + baseline_1,
                           start_2 * decay_2 + baseline_2])


def rabi(t, midline, amplitude, f, T_R, phase):
    return midline - amplitude * np.exp(-t / T_R) * np.cos(2 * np.pi * f * t + phase)


def ramsey(t, amplitude, T2_star, f, phase, midline):
    return amplitude * np.exp(-t / T2_star) * np.cos(2 * np.pi * f * t + phase) + midline


def ramsey_two_low(t, amplitude, T2_star, f_low, phase, midline, split, weight):
    """Two frequencies, f_low and f_low + split; weight is the share of f_low.

    ramsey_two in fit_T2star.py takes their weighted average instead of f_low.
    """
    return (ramsey(t, weight * amplitude, T2_star, f_low, phase, midline)
            + ramsey(t, (1 - weight) * amplitude, T2_star, f_low + split, phase, 0))


def echo(t, amplitude, T2, baseline):
    return baseline + amplitude * np.exp(-t / T2)


def swings(n_pulses, midline, amplitude, swing_kept, angle_squared):
    """The model of fit_fid.py: swing_kept is what one pulse leaves, angle its error."""
    angle = np.sqrt(abs(angle_squared))
    swing = np.cos(n_pulses * angle) if angle_squared >= 0 else np.cosh(n_pulses * angle)
    return midline - (-1.0)**n_pulses * amplitude * swing_kept**n_pulses * swing


# ---------------------------------------------------------------- fit
def chi_squared(model, params):
    difference = y - model(t, *params)
    return difference @ np.linalg.solve(y_cov, difference)


def best_fit(model, guesses, **options):
    """Fit from several starting points and keep the best: chi^2 can have several minima."""
    best = None
    for guess in guesses:
        try:
            params, covariance = curve_fit(model, t, y, p0=guess, sigma=y_cov,
                                           absolute_sigma=True, maxfev=20000, **options)
        except RuntimeError:  # no convergence from this starting point
            continue
        if best is None or chi_squared(model, params) < best[0]:
            best = chi_squared(model, params), params, covariance
    if best is None:
        raise RuntimeError("The fit failed from every starting point. Check the data.")
    return best


span = t.max()
spectrum = np.abs(np.fft.rfft(y - y.mean(), 8 * len(y)))
frequencies = np.fft.rfftfreq(8 * len(y), t[1] - t[0])
f_strongest = frequencies[np.argmax(spectrum)]  # strongest frequency in the data [MHz]
results = {}

if experiment == "T1":
    model, names = cascade, ["start_2", "T1_2_us", "start_1", "T1_1_us", "baseline_1",
                            "baseline_2"]
    chi2_min, params, covariance = best_fit(model, [[1, 0.15 * span, 0, 0.2 * span, 0, 0],
                                                    [1, 0.2 * span, 0, 0.15 * span, 0, 0]])

elif experiment == "Tr":
    model, names = rabi, ["midline", "amplitude", "f_MHz", "T_R_us", "phase"]
    chi2_min, params, covariance = best_fit(model, [[0, 1, f_strongest, span / 3, 0],
                                                    [0, 1, f_strongest, span / 10, 0]])

elif experiment == "T2star":
    model, names = ramsey, ["amplitude", "T2_star_us", "f_MHz", "phase", "midline"]
    positive = {"bounds": ([0, 1e-3, 0, -np.inf, -np.inf], np.inf)}
    chi2_min, params, covariance = best_fit(model, [[1, span / 3, f_strongest, 0, 0],
                                                    [1, span / 8, f_strongest, 0, 0]], **positive)
    one_frequency_chi2_red = chi2_min / (len(y) - len(params))
    one_frequency_p_value = chi2.sf(chi2_min, len(y) - len(params))
    # two frequencies: one of them is near the strongest frequency in the data
    guesses = [[1, span / 4, f_low, 0, 0, split, 0.5] for split in (0.02, 0.04, 0.06)
               for f_low in (f_strongest, max(f_strongest - split, 0.001))]
    limits = {"bounds": ([0, 1e-3, 0, -np.inf, -np.inf, 0, 0],
                         [np.inf, np.inf, np.inf, np.inf, np.inf, 0.5, 1])}
    two = best_fit(ramsey_two_low, guesses, **limits)
    # use them only if one frequency does not describe the data (p-value < 0.1%), and if chi^2
    # drops by more than noise would do (chance < 0.1%)
    if one_frequency_p_value < 1e-3 and chi2.sf(chi2_min - two[0], 2) < 1e-3:
        model, names = ramsey_two_low, ["amplitude", "T2_star_us", "f_low_MHz", "phase", "midline",
                                    "split_MHz", "weight"]
        chi2_min, params, covariance = two

elif experiment == "T2echo":
    model, names = echo, ["amplitude", "T2_us", "baseline"]
    chi2_min, params, covariance = best_fit(model, [[1, span / 3, 0], [1, span / 10, 0]])

elif experiment == "fid":
    model, names = swings, ["midline", "amplitude", "swing_kept", "angle^2"]
    chi2_min, params, covariance = best_fit(
        model, [[0, 1, 0.99, angle**2] for angle in [0, 0.003, 0.01, 0.02, 0.04, 0.08, 0.15]])

    # each pulse also lets a small part leak to |0>
    def leak(n_pulses, start, limit, per_pulse):
        return start + limit * (1 - np.exp(-per_pulse * n_pulses))

    leak_params, leak_covariance = curve_fit(leak, t, p0, p0=[0, 0.9, 0.003], sigma=dp0,
                                             absolute_sigma=True, maxfev=20000,
                                             bounds=([-0.5, 0, 0], [0.5, 1.5, 0.1]))

param_errors = np.sqrt(np.diag(covariance))
fitted = model(t, *params)
residuals = (y - fitted) / dy
degrees_of_freedom = len(y) - len(params)
chi2_red = chi2_min / degrees_of_freedom
p_value = chi2.sf(chi2_min, degrees_of_freedom)

# ---------------------------------------------------------------- results
if experiment == "T1":
    decay_time = params[1]
    results = {"t1_2_us": params[1], "t1_2_err_us": param_errors[1],  # lifetime of |2>
               "t1_1_us": params[3], "t1_1_err_us": param_errors[3]}  # lifetime of |1>
    summary = (f"lifetime of |2> {params[1]:.1f} +- {param_errors[1]:.1f} us, "
             f"of |1> {params[3]:.1f} +- {param_errors[3]:.1f} us")

elif experiment == "Tr":
    decay_time = params[3]
    # p-value of a flat line, must be ~0: this fit can look good on pure noise
    flat_line = np.average(y, weights=1 / dy**2)
    results = {"t_r_us": params[3], "t_r_err_us": param_errors[3],
               "f_rabi_hz": params[2] * 1e6, "f_rabi_err_hz": param_errors[2] * 1e6,
               "p_flat": chi2.sf(np.sum(((y - flat_line) / dy)**2), len(y) - 1)}
    summary = (f"T_R = {params[3]:.1f} +- {param_errors[3]:.1f} us "
             f"(drive {settings['drive_amp_scale']:g} x saturation)")

elif experiment == "T2star":
    decay_time = params[1]
    # the drive was at f12 + detuning, and the fringes oscillate at |drive - f12|
    lines, weights = np.array([params[2]]), [1.0]
    if model is ramsey_two_low:
        lines, weights = params[2] + np.array([0, params[5]]), [params[6], 1 - params[6]]
    line_f12_ifs = settings["f12_if_hz"] + settings["offset_hz"] - lines * 1e6
    results = {"t2star_us": params[1], "t2star_err_us": param_errors[1],
               "line_f12_if_hz": line_f12_ifs, "line_weights": weights,
               "one_frequency_chi2_red": one_frequency_chi2_red}
    summary = f"T2* = {params[1]:.1f} +- {param_errors[1]:.1f} us"
    print("  f12 (IF) from the fringes: "
          + ", ".join(f"{line / 1e6:.4f} MHz ({100 * weight:.0f}%)"
                      for line, weight in zip(line_f12_ifs, weights)))
    if model is ramsey_two_low:
        print(f"  two lines {1e3 * params[5]:.1f} +- {1e3 * param_errors[5]:.1f} kHz apart "
              f"(one line alone: reduced chi^2 = {one_frequency_chi2_red:.2f})")

elif experiment == "T2echo":
    decay_time = params[1]
    results = {"t2echo_us": params[1], "t2echo_err_us": param_errors[1]}
    summary = f"T2 (Hahn echo) = {params[1]:.1f} +- {param_errors[1]:.1f} us"

elif experiment == "fid":
    # Fidelity = chance that one pi pulse moves the qubit from |1> to |2> or back.
    # stays: chance not to leak to |0>. Of the rest, the swing (p2 - p1) that is left after
    # one pulse shows how much was flipped: flipped + not flipped = stays,
    # flipped - not flipped = swing_kept cos(angle), with cos(angle) = 1 - angle^2 / 2.
    swing_kept, angle_squared = params[2:]
    start, limit, per_pulse = leak_params
    leaked = limit * (1 - np.exp(-per_pulse)) / (1 - start)
    gradient = np.array([leaked / (1 - start), (1 - np.exp(-per_pulse)) / (1 - start),
                         limit * np.exp(-per_pulse) / (1 - start)])
    leaked_err = np.sqrt(gradient @ leak_covariance @ gradient)
    swing_left = swing_kept * (1 - angle_squared / 2)
    gradient = np.array([1 - angle_squared / 2, -swing_kept / 2])
    swing_left_err = np.sqrt(gradient @ covariance[2:, 2:] @ gradient)
    results = {"fidelity": (1 - leaked + swing_left) / 2,
               "fidelity_err": np.hypot(leaked_err, swing_left_err) / 2,
               "leak_per_pulse": leaked, "leak_per_pulse_err": leaked_err,
               "swing_kept_per_pulse": swing_kept, "swing_kept_per_pulse_err": param_errors[2],
               "angle_error_deg": np.degrees(np.sqrt(max(angle_squared, 0)))}
    summary = (f"fidelity of one pi pulse = {100 * results['fidelity']:.3f} "
             f"+- {100 * results['fidelity_err']:.3f} %")
    print(f"  leak to |0> per pulse: {100 * leaked:.3f} +- {100 * leaked_err:.3f} %")
    print(f"  angle error per pulse: {results['angle_error_deg']:.2f} deg")

print(f"{qubit} 1 -> 2: {summary}")
print(f"  reduced chi^2 = {chi2_red:.2f}, p-value = {p_value:.2g}")
if experiment == "Tr" and results["p_flat"] > 1e-3:
    print("Warning: no oscillation seen, the data fit a flat line. Ignore the results.")
if experiment != "fid" and span < 2 * decay_time:
    print("Warning: the scan is shorter than 2 decay times; extend it.")
if not np.all(np.isfinite(param_errors)):
    print("Warning: the fit does not constrain all its parameters.")


# ---------------------------------------------------------------- save
results = {
    "qubit": qubit,
    "experiment": experiment,
    "utc_start": measurement["utc_start"],
    "mes_csv": os.path.basename(csv_path),
    **results,
    "chi2_red": chi2_red,
    "p_value": p_value,
    "references": measurement["references"],
    "raw_fit": {"model": model.__name__, "names": names, "values": params,
                "errors": param_errors, "covariance": covariance,
                "chi2_red": chi2_red, "dof": degrees_of_freedom},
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
TRANSITION = r"$|1\rangle$–$|2\rangle$ transition"
TITLES = {"T1": r"energy relaxation ($T_1$) from $|2\rangle$",
          "Tr": f"Rabi decay under a long drive, {TRANSITION}",
          "T2star": f"dephasing ($T_2^*$): Ramsey fringes, {TRANSITION}",
          "T2echo": f"coherence ($T_2$): Hahn echo, {TRANSITION}",
          "fid": rf"$\pi$-pulse fidelity: repeated $\pi$ pulses, {TRANSITION}"}
SHORT_TITLES = {"T1": r"energy relaxation ($T_1$) from $|2\rangle$",
                "Tr": f"Rabi decay, {TRANSITION}",
                "T2star": f"Ramsey fringes, {TRANSITION}",
                "T2echo": f"Hahn echo, {TRANSITION}",
                "fid": rf"repeated $\pi$ pulses, {TRANSITION}"}
X_LABELS = {"T1": r"Delay after the $\pi$ pulse, $\tau$ (µs)", "Tr": "Drive pulse length $t$ (µs)",
            "T2star": r"Delay between the $\pi/2$ pulses, $\tau$ (µs)",
            "T2echo": r"Total delay $\tau$ (µs)", "fid": r"Number of $\pi$ pulses $N$"}
t_fine = np.linspace(0, span, 4000)
if experiment == "fid":  # even N and odd N: different colors and markers
    PARITIES = [(t % 2 == 0, "C0", "o", "Even $N$"), (t % 2 == 1, "C1", "s", "Odd $N$")]

# 1) data and fit
fig, ax = plt.subplots()
if experiment == "T1":
    p1_fit, p2_fit = np.split(cascade(np.tile(t_fine, 2), *params), 2)
    handles = [ax.errorbar(sweep_values / 1000, p, yerr=dp, fmt="os^"[k], color=f"C{k}",
                           label=f"$p_{k}$")
               for k, (p, dp) in enumerate([(p0, dp0), (p1, dp1), (p2, dp2)])]
    for p_fit in (1 - p1_fit - p2_fit, p1_fit, p2_fit):
        fit, = ax.plot(t_fine, p_fit, "k", zorder=5, label="Cascade fit")
elif experiment == "fid":
    handles = []
    for part, color, marker, label in PARITIES:
        handles.append(ax.errorbar(t[part], y[part], yerr=dy[part], fmt=marker, lw=0.8,
                                   color=color, label=f"{label}, $P_2 - P_1$"))
        ax.plot(t[part], fitted[part], "k", zorder=5)
    handles.append(ax.errorbar(t, p0, yerr=dp0, fmt="^", ms=3, lw=0.8, color="0.6", label="$P_0$"))
    fit, = ax.plot(t_fine, leak(t_fine, *leak_params), "k", zorder=5, label="Fits")
elif experiment == "Tr":
    handles = [ax.errorbar(t, y, yerr=dy, fmt="o", ms=2, lw=0.5, alpha=0.6, label="Data")]
    envelope = params[1] * np.exp(-t_fine / params[3])
    fit, = ax.plot(t_fine, params[0] + envelope, "k", zorder=5, label="Envelope of the fit")
    ax.plot(t_fine, params[0] - envelope, "k", zorder=5)
else:
    handles = [ax.errorbar(t, y, yerr=dy, fmt="o", label="Data")]
    fit, = ax.plot(t_fine, model(t_fine, *params), "k", zorder=5,
                   label={ramsey: "Damped cosine fit", ramsey_two_low: "Two-frequency fit",
                          echo: "Exponential fit"}[model])
if experiment != "T1":
    ax.axhline(0, color="0.4", lw=0.8, ls=":")
ax.set_xlabel(X_LABELS[experiment])
ax.set_ylabel(y_label)
ax.set_title(f"{qubit} {TITLES[experiment]}")
ax.legend(handles=[*handles, fit], loc="center right" if experiment == "T1" else "upper right",
          ncols=2 if experiment in ("Tr", "fid") else 1)
if experiment in ("Tr", "fid"):
    ax.set_ylim(-1.15, 1.45)  # room for the legend
fig.savefig(output_path + ".png")

# 2) residuals
fig, ax = plt.subplots(figsize=(7, 2.6))
if experiment == "T1":
    ax.plot(sweep_values / 1000, residuals[:len(sweep_values)], "s", color="C1", label="$P_1$")
    ax.plot(sweep_values / 1000, residuals[len(sweep_values):], "^", color="C2", label="$P_2$")
    ax.legend(ncols=2)
elif experiment == "fid":
    for part, color, marker, label in PARITIES:
        ax.plot(t[part], residuals[part], marker, color=color, label=label)
    ax.legend(ncols=2)
else:
    ax.plot(t, residuals, "o")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(X_LABELS[experiment])
ax.set_ylabel(r"Residual / $\sigma$")
ax.set_title(f"Fit residuals: {qubit} {SHORT_TITLES[experiment]}")
fig.savefig(output_path + "_residuals.png")

# 3) T2star: frequencies in the fringes; two values of f12 give two peaks
if experiment == "T2star":
    fig, ax = plt.subplots()
    fit_spectrum = np.abs(np.fft.rfft(fitted - fitted.mean(), 8 * len(y)))
    ax.plot(frequencies * 1e3, spectrum / spectrum.max(), lw=2.5, label="Data")
    ax.plot(frequencies * 1e3, fit_spectrum / spectrum.max(), "k", zorder=5,
            label="Two-frequency fit" if model is ramsey_two_low else "One-frequency fit")
    for k, f in enumerate(lines):
        ax.axvline(f * 1e3, color="0.4", ls=":", label="Fitted frequency" if k == 0 else None)
    ax.set_xlim(0, 2 * np.mean(lines) * 1e3)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"Fringe frequency $|f_\mathrm{drive} - f_{12}|$ (kHz)")
    ax.set_ylabel("Fourier amplitude (normalized)")
    ax.set_title(f"{qubit} Ramsey fringes: frequency spectrum, {TRANSITION}")
    ax.legend()
    fig.savefig(output_path + "_frequencies.png")

print("saved", output_path + ".json and plots")
plt.show()
