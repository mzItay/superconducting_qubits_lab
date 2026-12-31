r"""Measure around f12, the frequency of the |1> -> |2> transition, on the qolab machine.

Like mes_f01.py, but one level higher. The qubit has more levels than two: above |0> and |1>
there is |2>. A pi pulse at f01 first lifts the qubit to |1>. A weak second tone is then
swept around the expected f12, ~300 MHz below f01. At the end, another pi pulse at f01
brings whatever is still in |1> back to |0>, so only |2> looks different. Two kinds of shots
are taken:
    off:  pi(f01) -> wait       -> pi(f01) -> readout   (ends in |0>)
    on:   pi(f01) -> weak pulse -> pi(f01) -> readout   (ends in |2> if the tone hits f12)
Every repetition starts with one "off" shot; then comes one "on" shot at each frequency.
fit_f12.py then fits how far the "on" points move away from the average "off" point.

Run fit_fr.py, fit_f01.py and fit_Tpi.py for the same qubit first. Output, in data/:
    mes_f12_q1_<time>.csv     columns if_Hz, I, dI, Q, dQ, shift, dshift
    mes_f12_q1_<time>.json    settings of the run and the off point
    mes_f12_q1_<time>_IQ.png  the points on the I-Q plane
    refs_f12_q1_<time>.csv    every off shot, in order

Run from this folder (~1 min):
    .\.venv\Scripts\python.exe mes_f12.py
    .\.venv\Scripts\python.exe mes_f12.py Q1 50e3 10e6
Optional inputs, in this order:
    qubit  Q1 ... Q6, default Q1
    step   between frequencies in Hz, default 20e3
    span   width of the sweep in Hz, default 4e6
"""
import copy
import datetime
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from iqcc_cloud_client import IQCC_Cloud
from qm.qua import *
from qualang_tools.loops import from_array

from config_qolab import config

# ---------------------------------------------------------------- settings
qubit = sys.argv[1] if len(sys.argv) > 1 else "Q1"
drive = f"{qubit}.xy"
resonator = f"{qubit}.resonator"
operations = config["elements"][drive]["operations"]
if "saturation" not in operations:
    raise ValueError(f"The config has no \"saturation\" pulse for {drive}. "
                     f"Available operations: {list(operations)}")
# f12 - f01 [Hz], from qolab's own calibration of 23 Dec 2026
ANHARMONICITY = {"Q1": -295.25e6, "Q2": -299.75e6, "Q3": -298.00e6,
                 "Q4": -299.50e6, "Q5": -293.80e6, "Q6": -294.65e6}


def newest_result(script):
    """Newest JSON of an earlier step for this qubit."""
    paths = glob.glob(os.path.join("data", f"{script}_{qubit.lower()}_*.json"))
    if not paths:
        raise FileNotFoundError(f"No {script} result for {qubit} in data/: run "
                                f"{script.replace('fit_', 'mes_')}.py and {script}.py first.")
    with open(max(paths)) as file:
        return max(paths), json.load(file)


def whole_cycles(result):
    """T_pi rounded to whole clock cycles of 4 ns, and the amplitude corrected to match."""
    cycles = round(result["t_pi_ns"] / 4)
    return cycles, result["settings"]["drive_amp_scale"] * result["t_pi_ns"] / (4 * cycles)


# readout parked at the fitted f_r
fr_file, fr_result = newest_result("fit_fr")
fr_if = int(round(fr_result["fr_if_hz"]))

# pi pulse 0 -> 1
f01_file, f01_result = newest_result("fit_f01")
tpi_file, tpi_result = newest_result("fit_Tpi")
f01_if = int(round(f01_result["f01_if_hz"]))
pi_01_cycles, pi_01_scale = whole_cycles(tpi_result)

# weak tone: swept around the expected f12
expected_if = int(round(f01_if + ANHARMONICITY[qubit]))
step = float(sys.argv[2]) if len(sys.argv) > 2 else 20e3  # between points [Hz]
span = float(sys.argv[3]) if len(sys.argv) > 3 else 4e6   # width of the sweep [Hz]
drive_ifs = np.round(expected_if + np.arange(-span / 2, span / 2 + 1, step)).astype(int)
n_points = len(drive_ifs)
if n_points < 10:
    raise ValueError("Use at least 10 frequencies for the fit.")
if np.abs(drive_ifs).max() > 500e6:
    raise ValueError("The sweep leaves the range of the drive, +-500 MHz around its LO.")

# The tone is itself about one pi pulse, but long and weak: a long pulse has a sharp
# frequency. 1 -> 2 reacts sqrt(2) times more strongly to the drive than 0 -> 1.
drive_ns = 10_000  # short compared with T1 (~70 us)
drive_scale = pi_01_scale * 4 * pi_01_cycles / (np.sqrt(2) * drive_ns)
print(f"drive amplitude: {drive_scale:.4f} x saturation pulse, for {drive_ns / 1000:g} us")

n_avg = 500        # shots at each frequency, and number of off shots
wait_ns = 400_000  # pause between shots, ~6 x T1 of Q1

# fixed frequencies are set here, in a copy of the config, and not with update_frequency:
# with two such lines before the loop, qolab read out at the drive's frequency
run_config = copy.deepcopy(config)
run_config["elements"][resonator]["intermediate_frequency"] = fr_if
run_config["elements"][drive]["intermediate_frequency"] = f01_if
print(f"readout at IF {fr_if / 1e6:.4f} MHz, from {fr_file}")
print(f"pi pulse at IF {f01_if / 1e6:.4f} MHz, from {f01_file} and {tpi_file}")
print(f"expected f12 at IF {expected_if / 1e6:.4f} MHz")


# ---------------------------------------------------------------- QUA program
# its commands are inserted into the QUA program wherever it is called
def pi_01():
    """pi pulse at f01: |0> -> |1>, and also |1> -> |0>. It does nothing to |2>."""
    update_frequency(drive, f01_if)
    play("saturation" * amp(pi_01_scale), drive, duration=pi_01_cycles)


with program() as qua_program:
    n = declare(int)
    f = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    I_stream = declare_output_stream()
    Q_stream = declare_output_stream()
    I_off_stream = declare_output_stream()
    Q_off_stream = declare_output_stream()

    with for_(n, 0, n < n_avg, n + 1):  # outer loop: repetitions
        # off shot: no weak tone (wait as long as the tone would take)
        pi_01()
        wait(drive_ns // 4, drive)  # clock cycles of 4 ns
        pi_01()
        align(drive, resonator)
        measure("readout", resonator,
                dual_demod.full("iw1", "iw2", I),
                dual_demod.full("iw3", "iw1", Q))
        save(I, I_off_stream)
        save(Q, Q_off_stream)
        wait(wait_ns // 4, resonator)
        align(drive, resonator)  # the next pulse starts after the pause

        with for_(*from_array(f, drive_ifs)):  # inner loop: frequencies of the weak tone
            pi_01()
            update_frequency(drive, f)
            play("saturation" * amp(drive_scale), drive, duration=drive_ns // 4)
            pi_01()
            align(drive, resonator)
            measure("readout", resonator,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            save(I, I_stream)
            save(Q, Q_stream)
            wait(wait_ns // 4, resonator)
            align(drive, resonator)  # the next pulse starts after the pause

    with stream_processing():
        # no average(): keep every off shot
        I_off_stream.buffer(n_avg).save("I_off")
        Q_off_stream.buffer(n_avg).save("Q_off")
        # averages of I, Q, I^2, Q^2 at each frequency (see mes_fr.py)
        I_stream.buffer(n_points).average().save("I")
        Q_stream.buffer(n_points).average().save("Q")
        (I_stream * I_stream).buffer(n_points).average().save("I_sq")
        (Q_stream * Q_stream).buffer(n_points).average().save("Q_sq")
        # average of I Q, for the covariance of I and Q
        (I_stream * Q_stream).buffer(n_points).average().save("IQ")

# ---------------------------------------------------------------- run
token = json.loads("{" + open("Tokens.txt").read() + "}")["qolab"]
qc = IQCC_Cloud(quantum_computer_backend="qolab", api_token=token)
start_time = datetime.datetime.now(datetime.timezone.utc)
# expected run time; qolab stops a job after 60 s unless given a longer limit
overhead_ns = 3000  # rough time of the readout in each shot
run_time_s = n_avg * (n_points + 1) * (drive_ns + 8 * pi_01_cycles + wait_ns + overhead_ns) / 1e9
print(f"{n_points} frequencies x {n_avg} shots, about {run_time_s / 60:.1f} min")
job = qc.execute(qua_program, run_config, options={"timeout": int(1.5 * run_time_s + 60)})
end_time = datetime.datetime.now(datetime.timezone.utc)
result = job.get("result") or {}
if not result:
    print(job.get("stderr"))
    print(job.get("stdout"))
    raise RuntimeError("No measurement results returned. Check the logs.")


def mean_and_error(label):
    """Mean and standard error, from the averages of the signal and of its square."""
    mean = np.array(result[label])
    std = np.sqrt(np.array(result[label + "_sq"]) - mean**2)
    return mean, std / np.sqrt(n_avg)


# from here on I and Q are the averages, no longer the QUA variables
I, dI = mean_and_error("I")
Q, dQ = mean_and_error("Q")
# I and Q scatter together: errors of quantities that mix them need the covariance
cov_IQ = (np.array(result["IQ"]) - I * Q) / n_avg

if any(x.size != n_points or not np.all(np.isfinite(x)) for x in (I, dI, Q, dQ, cov_IQ)):
    raise RuntimeError("Incomplete or invalid measurement data.")

# ---------------------------------------------------------------- shift from the off point
I_off, Q_off = references = [np.array(result[label]) for label in ("I_off", "Q_off")]
center_off = np.array([I_off.mean(), Q_off.mean()])

# shift of every point from the off point, along the line on which the points move; unlike
# a distance it can go below zero, so noise does not lift the points near it
delta_I, delta_Q = I - center_off[0], Q - center_off[1]
weights = np.hypot(delta_I, delta_Q)  # the points that move most set the direction
direction = np.array([np.sum(weights * delta_I), np.sum(weights * delta_Q)])
direction_I, direction_Q = direction / np.hypot(*direction)  # unit vector along the line
shift = delta_I * direction_I + delta_Q * direction_Q
dshift = np.sqrt((direction_I * dI)**2 + (direction_Q * dQ)**2
                 + 2 * direction_I * direction_Q * cov_IQ)

# error of the off point, along the same line (shared by all points)
off_err = np.std(I_off * direction_I + Q_off * direction_Q, ddof=1) / np.sqrt(n_avg)

# change of the off point from the first half of the run to the second, in errors
drift = {}
for label, shots in zip(("I_off", "Q_off"), references):
    first, second = np.array_split(shots, 2)
    drift[label] = (abs(second.mean() - first.mean())
                    / np.sqrt(first.var(ddof=1) / len(first) + second.var(ddof=1) / len(second)))
if max(drift.values()) > 3:
    print("Warning: the off point moved during the run. The data moved with it, so this "
          "averages out.")

# ---------------------------------------------------------------- save
output_path = os.path.join("data", f"mes_f12_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv", np.column_stack([drive_ifs, I, dI, Q, dQ, shift, dshift]),
           delimiter=",", header="if_Hz,I,dI,Q,dQ,shift,dshift", comments="",
           fmt=["%.0f"] + ["%.6e", "%.3e"] * 3)
np.savetxt(output_path.replace("mes_", "refs_") + ".csv", np.column_stack(references),
           delimiter=",", header="I_off,Q_off", comments="", fmt="%.6e")

lo_port = config["elements"][drive]["MWInput"]["port"]
drive_lo = config["controllers"][lo_port[0]]["fems"][lo_port[1]]["analog_outputs"][
    lo_port[2]]["upconverter_frequency"]
measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "if_expected_hz": expected_if,  # f01 + ANHARMONICITY
    "f01_if_hz": f01_result["f01_if_hz"],
    "f01_if_err_hz": f01_result["f01_if_err_hz"],
    "references": {
        "off_shots": n_avg,  # one in every repetition
        "center_off": center_off,  # [I, Q]
        "off_err": off_err,  # shared by all points
        "drift_in_errors": drift,  # first half to second
    },
    "settings": {
        "fr_file": os.path.basename(fr_file), "fr_if_hz": fr_if,
        "f01_file": os.path.basename(f01_file), "tpi_file": os.path.basename(tpi_file),
        "pi_01_ns": 4 * pi_01_cycles, "pi_01_amp_scale": pi_01_scale,
        "span_hz": span, "step_hz": step,
        "n_points": n_points, "n_avg": n_avg,
        "drive_ns": drive_ns, "drive_amp_scale": drive_scale, "wait_ns": wait_ns,
        "lo_hz": drive_lo,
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
    json.dump(json_ready(measurement), file, indent=1, allow_nan=False)

# ---------------------------------------------------------------- quick look
plt.style.use("lab.mplstyle")
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.errorbar(I * 1e6, Q * 1e6, xerr=dI * 1e6, yerr=dQ * 1e6, fmt=".", lw=0.7, color="0.5",
            label="Data")
ax.plot(*center_off * 1e6, "o", color="C0", mec="k", ms=9, zorder=5,
        label="Weak tone off")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(rf"{qubit} qubit spectroscopy ($|1\rangle$–$|2\rangle$) in the I-Q plane")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("  drift of the off point, first half to second, in errors: "
      + ", ".join(f"{label} {v:.1f}" for label, v in drift.items()))
print("saved", output_path + ".csv, .json, _IQ.png and the off shots")
plt.show()
