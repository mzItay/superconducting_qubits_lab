r"""Calibrate one qubit: f_r, f01 and the pi pulse, measured and fitted in order.

    .\.venv\Scripts\python.exe run_cal.py           Q1 (default), ~4 min
    .\.venv\Scripts\python.exe run_cal.py Q2        another qubit, Q1 ... Q6
    .\.venv\Scripts\python.exe run_cal.py Q1 fr     only these steps, once each

    fr -> f01 -> Tpi

Each step uses the fits of the steps before it. The run therefore stops if a script fails
or a fit is clearly wrong. A measurement that fails without saving data is tried once more,
because the connection to qolab sometimes drops. run_lab.py runs these steps and all the
measurements after them.

A summary is printed at the end and saved as data/cal_q1_<time>.json. Plots are saved in
data/ but not shown; look at them, because a poor fit can still pass.
"""
import datetime
import glob
import json
import os
import subprocess
import sys

# ---------------------------------------------------------------- the steps
# step: (measurement, fit, what it finds, rough time); mes_12.py also takes the name of an
# experiment
STEPS = {
    "wide": ("mes_wide.py", "fit_wide.py", "all six resonators", "15 s"),
    "fr": ("mes_fr.py", "fit_fr.py", "resonator frequency", "10 s"),
    "f01": ("mes_f01.py", "fit_f01.py", "qubit frequency", "2 min"),
    "Tpi": ("mes_Tpi.py", "fit_Tpi.py", "length of a pi pulse", "1 min"),
    "Tr": ("mes_Tr.py", "fit_Tr.py", "Rabi decay time", "4.5 min"),
    "sep": ("mes_sep.py", "fit_sep.py", "separation of the states", "20 s"),
    "fid": ("mes_fid.py", "fit_fid.py", "fidelity of the pi pulse", "1.5 min"),
    "T1": ("mes_T1.py", "fit_T1.py", "energy relaxation time", "1 min"),
    "T2star": ("mes_T2star.py", "fit_T2star.py", "dephasing time (Ramsey)", "3 min"),
    "T2echo": ("mes_T2echo.py", "fit_T2echo.py", "coherence time (Hahn echo)", "1.5 min"),
    # the next level: |1> -> |2>
    "f12": ("mes_f12.py", "fit_f12.py", "frequency of 1 -> 2", "1 min"),
    "Tpi12": ("mes_Tpi12.py", "fit_Tpi12.py", "length of a pi pulse 1 -> 2", "2 min"),
    "sep3": ("mes_sep3.py", "fit_sep3.py", "separation of the three states", "1.5 min"),
    "12_T1": ("mes_12.py T1", "fit_12.py", "lifetime of |2>", "1 min"),
    "12_Tr": ("mes_12.py Tr", "fit_12.py", "Rabi decay time of 1 -> 2", "3 min"),
    "12_T2star": ("mes_12.py T2star", "fit_12.py", "dephasing time of 1 -> 2", "3 min"),
    "12_T2echo": ("mes_12.py T2echo", "fit_12.py", "coherence time of 1 -> 2", "1 min"),
    "12_fid": ("mes_12.py fid", "fit_12.py", "fidelity of the pi pulse 1 -> 2", "1 min"),
}
CALIBRATION = ["fr", "f01", "Tpi"]

# what the summary shows; step: (label, value and error in the JSON, factor, unit)
SUMMARY = {
    "wide": ("dip, wide sweep", "dip_if_hz", "dip_if_err_hz", 1e-6, "MHz"),
    "fr": ("f_r (IF)", "fr_if_hz", "fr_if_err_hz", 1e-6, "MHz"),
    "f01": ("f01 (IF)", "f01_if_hz", "f01_if_err_hz", 1e-6, "MHz"),
    "Tpi": ("T_pi", "t_pi_ns", "t_pi_err_ns", 1, "ns"),
    "Tr": ("T_R", "t_r_us", "t_r_err_us", 1, "us"),
    "sep": ("one shot right", "fidelity", "fidelity_err", 100, "%"),
    "fid": ("pi pulse fidelity", "fidelity", "fidelity_err", 100, "%"),
    "T1": ("T1", "t1_us", "t1_err_us", 1, "us"),
    "T2star": ("T2*", "t2star_us", "t2star_err_us", 1, "us"),
    "T2echo": ("T2 (echo)", "t2echo_us", "t2echo_err_us", 1, "us"),
    "f12": ("f12 (IF)", "f12_if_hz", "f12_if_err_hz", 1e-6, "MHz"),
    # not a step of its own: fit_f12.py finds it together with f12
    "anharmonicity": ("f12 - f01", "anharmonicity_hz", "anharmonicity_err_hz", 1e-6, "MHz"),
    "Tpi12": ("T_pi12", "t_pi_ns", "t_pi_err_ns", 1, "ns"),
    "sep3": ("one shot right, 3", "fidelity", "fidelity_err", 100, "%"),
    "12_T1": ("lifetime of |2>", "t1_2_us", "t1_2_err_us", 1, "us"),
    "12_Tr": ("T_R, 1 -> 2", "t_r_us", "t_r_err_us", 1, "us"),
    "12_T2star": ("T2*, 1 -> 2", "t2star_us", "t2star_err_us", 1, "us"),
    "12_T2echo": ("T2 (echo), 1 -> 2", "t2echo_us", "t2echo_err_us", 1, "us"),
    "12_fid": ("pi pulse, 1 -> 2", "fidelity", "fidelity_err", 100, "%"),
}


def run_script(script, *arguments):
    """Run one script; True if it succeeded."""
    print(f"\n--- {script}", flush=True)
    no_windows = dict(os.environ, MPLBACKEND="Agg")  # an open plot would stop the run
    command = [sys.executable, "-W", "ignore", script, *arguments]
    return subprocess.run(command, env=no_windows).returncode == 0


def load_newest_result(step, qubit):
    """The JSON that this step has just written."""
    files = glob.glob(os.path.join("data", f"fit_{step}_{qubit.lower()}_*.json"))
    with open(max(files)) as file:
        return json.load(file)


def find_problem(step, result):
    """Why this result can not be used, or None if it looks usable."""
    _, value_key, error_key, _, _ = SUMMARY[step]
    if result[value_key] is None or result[error_key] is None:
        return "the fit gave no error, so its result can not be trusted"
    if "raw_fit" in result:
        fitted = dict(zip(result["raw_fit"]["names"], result["raw_fit"]["values"]))
        errors = dict(zip(result["raw_fit"]["names"], result["raw_fit"]["errors"]))

    if step == "wide" and result["depth"] < 0.2:  # without a resonator: up to 0.12
        return "no clear resonator dip near the config's frequency"
    if step in ("fr", "f01", "f12"):
        half_span_MHz = result["settings"]["span_hz"] / 2e6
        if abs(fitted["center_offset"]) > half_span_MHz:
            return "the fitted frequency is outside the scan"
    if step == "fr" and not 0.1 < fitted["depth"] < 1.1:
        return "no clear resonator dip"
    if step == "f01" and fitted["height"] < 5 * errors["height"]:
        return "no clear f01 peak; look for it with a stronger drive (see README)"
    if step == "f12" and fitted["height"] < 5 * errors["height"]:
        return "no clear f12 peak; try a wider sweep, e.g. mes_f12.py Q1 50e3 10e6"
    if step == "sep3" and result["fidelity"] < 0.75:  # 0.67 if two look the same
        return "the three states look too much alike"
    if step in ("Tpi", "Tr", "Tpi12", "12_Tr") and result["p_flat"] > 1e-3:
        return "no Rabi oscillations"
    if step in ("T2star", "12_T2star") and fitted["amplitude"] < 5 * errors["amplitude"]:
        return "no clear Ramsey fringes"
    return None


def run_step(step, qubit):
    """Measure and fit one step. Returns its result and the reason to stop, if any."""
    measure_command, fit_script, what, time = STEPS[step]
    measure_script, *arguments = measure_command.split()
    print(f"\n=== {step}: {what}, ~{time}", flush=True)

    saved_before = glob.glob(os.path.join("data", "mes_*.csv"))
    if not run_script(measure_script, qubit, *arguments):
        if glob.glob(os.path.join("data", "mes_*.csv")) != saved_before:
            return None, f"{measure_script} saved its data, but they are not usable"
        print("trying once more", flush=True)
        if not run_script(measure_script, qubit, *arguments):
            return None, f"{measure_script} failed twice"
    if not run_script(fit_script):  # fits the newest measurement
        return None, f"{fit_script} failed"

    result = load_newest_result(step, qubit)
    return result, find_problem(step, result)


def run_steps(default_steps, run_name):
    """Run the steps named on the command line, or else default_steps, in order."""
    qubit, *named_steps = sys.argv[1:] or ["Q1"]
    if qubit not in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"):
        sys.exit(f"unknown qubit {qubit}; use Q1 ... Q6")
    for step in named_steps:
        if step not in STEPS:
            sys.exit(f"unknown step {step}; use {', '.join(STEPS)}")
    # named steps always run in the order of STEPS
    steps = [step for step in STEPS if step in named_steps] or default_steps

    start_time = datetime.datetime.now(datetime.timezone.utc)
    results = {}
    problem = None
    for step in steps:
        result, problem = run_step(step, qubit)
        if problem:
            problem = f"STOPPED at {step}: {problem}"
            break
        results[step] = result

    # ---------------------------------------------------------------- summary
    print(f"\n=== {qubit}, {start_time:%Y-%m-%d %H:%M} UTC")
    summary = {"qubit": qubit, "utc_start": start_time.isoformat()}
    rows = []
    for step, result in results.items():
        rows.append((step, result))
        if step == "f12":
            rows.append(("anharmonicity", result))
    for name, result in rows:
        label, value_key, error_key, factor, unit = SUMMARY[name]
        value, error = result[value_key] * factor, result[error_key] * factor
        summary[name] = {"value": value, "error": error, "unit": unit,
                         "measured": result["utc_start"]}
        line = f"{label:18s} {value:11.4f} +- {error:.4f} {unit}"
        if "p_value" in result and name in STEPS:
            line += (f"   (reduced chi^2 {result['chi2_red']:.2f}, "
                     f"p-value {result['p_value']:.2g})")
        print(line)
    if problem:
        summary["problem"] = problem

    summary_file = os.path.join(
        "data", f"{run_name}_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}.json")
    with open(summary_file, "w") as file:
        json.dump(summary, file, indent=1)
    print("saved", summary_file)
    if problem:
        sys.exit(f"\n{problem}")


if __name__ == "__main__":  # only when run as a script, not when run_lab.py imports it
    run_steps(CALIBRATION, "cal")
