r"""Measure around the qubit frequency f01 on the qolab machine (two-tone
spectroscopy).

The readout tone is parked at the resonance f_r from fit_fr.py. A second tone on the drive
line is swept around the f01 of the config, in intermediate frequency (IF; f01 = drive LO +
IF). At each frequency a long, weak drive pulse is followed by a readout. When the drive
hits f01 it excites the qubit, the resonator shifts, and the averaged point moves on the I-Q
plane. fit_f01.py then fits this peak.

Every repetition of the sweep starts with one shot at rest, without drive. The signal is the
shift of each averaged point from the average rest point. If the signal drifts, the rest
shots drift with the data; see README.md. No pi pulse is used, because T_pi is not known yet.

Run mes_fr.py and fit_fr.py for the same qubit first. Output, in data/:
    mes_f01_q1_<time>.csv     columns if_Hz, I, dI, Q, dQ, shift, dshift
    mes_f01_q1_<time>.json    settings of the run and the rest point
    mes_f01_q1_<time>_IQ.png  the points on the I-Q plane
    refs_f01_q1_<time>.csv    every rest shot, in order

Run from this folder (~2 min):
    .\.venv\Scripts\python.exe mes_f01.py
    .\.venv\Scripts\python.exe mes_f01.py Q1 40e3 0.01
Optional inputs, in this order:
    qubit      Q1 ... Q6, default Q1
    step       between frequencies in Hz, default 10e3; half of it within 1 MHz of the
               config f01, twice as much outside
    amplitude  of the drive, as a fraction of the saturation pulse, default 0.005
    span       width of the sweep in Hz, default 4e6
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

from config_qolab import config

# ---------------------------------------------------------------- settings
qubit = sys.argv[1] if len(sys.argv) > 1 else "Q1"
drive = f"{qubit}.xy"
resonator = f"{qubit}.resonator"
operations = config["elements"][drive]["operations"]
if "saturation" not in operations:
    raise ValueError(f"The config has no \"saturation\" pulse for {drive}. "
                     f"Available operations: {list(operations)}")


def newest_result(script):
    """Newest JSON of an earlier step for this qubit."""
    paths = glob.glob(os.path.join("data", f"{script}_{qubit.lower()}_*.json"))
    if not paths:
        raise FileNotFoundError(f"No {script} result for {qubit} in data/: run "
                                f"{script.replace('fit_', 'mes_')}.py and {script}.py first.")
    with open(max(paths)) as file:
        return max(paths), json.load(file)


# readout parked at the fitted f_r
fr_file, fr_result = newest_result("fit_fr")
fr_if = int(round(fr_result["fr_if_hz"]))
# fixed frequencies are set here, in a copy of the config, and not with update_frequency:
# with two such lines before the loop, qolab read out at the drive's frequency
run_config = copy.deepcopy(config)
run_config["elements"][resonator]["intermediate_frequency"] = fr_if
print(f"readout at IF {fr_if / 1e6:.4f} MHz, from {fr_file}")

# drive: swept around the f01 of the config (f01 = drive LO + IF)
config_if = int(round(config["elements"][drive]["intermediate_frequency"]))
# width of the sweep [Hz]; default 4 MHz = +-2 MHz around the config value
span = float(sys.argv[4]) if len(sys.argv) > 4 else 4e6
# step between points [Hz]; halved within +-1 MHz of the config f01, doubled outside
step = float(sys.argv[2]) if len(sys.argv) > 2 else 10e3
fine_step, coarse_step = step / 2, step * 2
fine_range = min(1e6, span / 2)  # fine step within +-1 MHz
inner = np.arange(-fine_range, fine_range + 1, fine_step)
outer = np.arange(fine_range + coarse_step, span / 2 + 1, coarse_step)
offsets = np.concatenate([-outer[::-1], inner, outer])  # from low to high
drive_ifs = np.round(config_if + offsets).astype(int)
n_points = len(drive_ifs)
if n_points < 10:
    raise ValueError("Use at least 10 frequencies for the fit.")

# drive: the config's constant "saturation" pulse, stretched to drive_ns
drive_ns = 100_000  # long compared with T2* (~27 us)
# fraction of its amplitude; a stronger drive distorts the peak
drive_scale = float(sys.argv[3]) if len(sys.argv) > 3 else 0.005
print(f"drive amplitude: {drive_scale:g} x saturation pulse")

n_avg = 500        # shots at each frequency, and number of rest shots
wait_ns = 400_000  # pause between shots, ~6 x T1 of Q1

# QUA durations are in clock cycles of 4 ns
for duration_ns in (drive_ns, wait_ns):
    if duration_ns < 16 or duration_ns % 4 != 0:
        raise ValueError(f"{duration_ns} ns does not work: every duration must be at least "
                         "16 ns and a multiple of 4 ns.")

# ---------------------------------------------------------------- QUA program
with program() as qua_program:
    n = declare(int)
    f = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    I_stream = declare_output_stream()
    Q_stream = declare_output_stream()
    I_rest_stream = declare_output_stream()
    Q_rest_stream = declare_output_stream()

    with for_(n, 0, n < n_avg, n + 1):  # outer loop: repetitions
        # rest shot: no drive
        measure("readout", resonator,
                dual_demod.full("iw1", "iw2", I),
                dual_demod.full("iw3", "iw1", Q))
        save(I, I_rest_stream)
        save(Q, Q_rest_stream)
        wait(wait_ns // 4, resonator)
        # align() makes both elements wait for the later one: the next pulse starts after the pause
        align(drive, resonator)

        # for_each_ goes through any list of values; for_ needs even steps
        with for_each_(f, drive_ifs.tolist()):  # inner loop: drive frequencies
            update_frequency(drive, f)
            # duration [clock cycles of 4 ns] stretches the constant pulse
            play("saturation" * amp(drive_scale), drive, duration=drive_ns // 4)
            align(drive, resonator)  # readout starts after the drive
            measure("readout", resonator,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            save(I, I_stream)
            save(Q, Q_stream)
            wait(wait_ns // 4, resonator)
            align(drive, resonator)  # the next pulse starts after the pause

    with stream_processing():
        # no average(): keep every rest shot
        I_rest_stream.buffer(n_avg).save("I_rest")
        Q_rest_stream.buffer(n_avg).save("Q_rest")
        # averages of I, Q, I^2, Q^2 at each drive frequency (see mes_fr.py)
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
run_time_s = n_avg * (n_points * (drive_ns + wait_ns + overhead_ns) + wait_ns + overhead_ns) / 1e9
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

# ---------------------------------------------------------------- shift from rest
I_rest, Q_rest = references = [np.array(result[label]) for label in ("I_rest", "Q_rest")]
center_rest = np.array([I_rest.mean(), Q_rest.mean()])

# shift of every point from the rest point, along the line on which the points move; unlike
# a distance it can go below zero, so noise does not lift the points near rest
delta_I, delta_Q = I - center_rest[0], Q - center_rest[1]
weights = np.hypot(delta_I, delta_Q)  # the points that move most set the direction
direction = np.array([np.sum(weights * delta_I), np.sum(weights * delta_Q)])
direction_I, direction_Q = direction / np.hypot(*direction)  # unit vector along the line
shift = delta_I * direction_I + delta_Q * direction_Q
dshift = np.sqrt((direction_I * dI)**2 + (direction_Q * dQ)**2
                 + 2 * direction_I * direction_Q * cov_IQ)

# error of the rest point, along the same line (shared by all points)
rest_err = np.std(I_rest * direction_I + Q_rest * direction_Q, ddof=1) / np.sqrt(n_avg)

# change of the rest point from the first half of the run to the second, in errors
drift = {}
for label, shots in zip(("I_rest", "Q_rest"), references):
    first, second = np.array_split(shots, 2)
    drift[label] = (abs(second.mean() - first.mean())
                    / np.sqrt(first.var(ddof=1) / len(first) + second.var(ddof=1) / len(second)))
if max(drift.values()) > 3:
    print("Warning: the rest point moved during the run. The data moved with it, so this "
          "averages out.")

# ---------------------------------------------------------------- save
output_path = os.path.join("data", f"mes_f01_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv", np.column_stack([drive_ifs, I, dI, Q, dQ, shift, dshift]),
           delimiter=",", header="if_Hz,I,dI,Q,dQ,shift,dshift", comments="",
           fmt=["%.0f"] + ["%.6e", "%.3e"] * 3)
np.savetxt(output_path.replace("mes_", "refs_") + ".csv", np.column_stack(references),
           delimiter=",", header="I_rest,Q_rest", comments="", fmt="%.6e")

lo_port = config["elements"][drive]["MWInput"]["port"]
drive_lo = config["controllers"][lo_port[0]]["fems"][lo_port[1]]["analog_outputs"][
    lo_port[2]]["upconverter_frequency"]
measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "if_cal_hz": config_if,  # f01 of the config, as an IF
    "references": {
        "rest_shots": n_avg,  # one in every repetition
        "center_rest": center_rest,  # [I, Q]
        "rest_err": rest_err,  # shared by all points
        "drift_in_errors": drift,  # first half to second
    },
    "settings": {
        "fr_file": os.path.basename(fr_file), "fr_if_hz": fr_if,
        "span_hz": span, "step_hz": step, "fine_step_hz": fine_step,
        "coarse_step_hz": coarse_step, "fine_range_hz": fine_range,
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
ax.plot(*center_rest * 1e6, "o", color="C0", mec="k", ms=9, zorder=5,
        label=r"Reference $|0\rangle$")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(f"{qubit} qubit spectroscopy in the I-Q plane")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("  drift of the rest point, first half to second, in errors: "
      + ", ".join(f"{label} {v:.1f}" for label, v in drift.items()))
print("saved", output_path + ".csv, .json, _IQ.png and the rest shots")
plt.show()
