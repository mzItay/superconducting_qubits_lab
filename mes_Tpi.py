r"""Measure short Rabi oscillations of one qubit on the qolab machine.

The readout tone is parked at f_r (from fit_fr.py) and the drive tone at f01 (from
fit_f01.py). The length t of the drive pulse is swept up to 2 us. The drive turns the qubit
from |0> to |1> and back again. fit_Tpi.py then finds T_pi, the length of a pi pulse.

Every repetition of the sweep starts with one shot at rest, without drive. The signal is the
shift of each averaged point from the average rest point. If the signal drifts, the rest
shots drift with the data; see README.md. No pi pulse is used, because T_pi is not known yet.

Run fit_fr.py and fit_f01.py for the same qubit first. Output, in data/:
    mes_Tpi_q1_<time>.csv     columns t_ns, I, dI, Q, dQ, shift, dshift
    mes_Tpi_q1_<time>.json    settings of the run and the rest point
    mes_Tpi_q1_<time>_IQ.png  the points on the I-Q plane
    refs_Tpi_q1_<time>.csv    every rest shot, in order

Run from this folder (~1 min):
    .\.venv\Scripts\python.exe mes_Tpi.py
    .\.venv\Scripts\python.exe mes_Tpi.py Q1 0.25
Optional inputs, in this order:
    qubit      Q1 ... Q6, default Q1
    amplitude  of the drive, as a fraction of the saturation pulse, default 0.5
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


def newest_result(script):
    """Newest JSON of an earlier step for this qubit."""
    paths = glob.glob(os.path.join("data", f"{script}_{qubit.lower()}_*.json"))
    if not paths:
        raise FileNotFoundError(f"No {script} result for {qubit} in data/: run "
                                f"{script.replace('fit_', 'mes_')}.py and {script}.py first.")
    with open(max(paths)) as file:
        return max(paths), json.load(file)


# readout parked at the fitted f_r, drive at the fitted f01
fr_file, fr_result = newest_result("fit_fr")
f01_file, f01_result = newest_result("fit_f01")
fr_if = int(round(fr_result["fr_if_hz"]))
f01_if = int(round(f01_result["f01_if_hz"]))
# fixed frequencies are set here, in a copy of the config, and not with update_frequency:
# with two such lines before the loop, qolab read out at the drive's frequency
run_config = copy.deepcopy(config)
run_config["elements"][resonator]["intermediate_frequency"] = fr_if
run_config["elements"][drive]["intermediate_frequency"] = f01_if
print(f"readout at IF {fr_if / 1e6:.4f} MHz, from {fr_file}")
print(f"drive at IF {f01_if / 1e6:.4f} MHz, from {f01_file}")

# drive: the config's constant "saturation" pulse, cut to length t; this is its amplitude
drive_scale = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

n_avg = 500        # shots at each pulse length, and number of rest shots
wait_ns = 400_000  # pause between shots, ~6 x T1 of Q1

# expected Rabi frequency: the area of the config's x180 (pi) pulse gives half a period
waveforms, pulses = config["waveforms"], config["pulses"]
x180_area = np.sum(waveforms[pulses[operations["x180"]]["waveforms"]["I"]]["samples"])
drive_amp = drive_scale * waveforms[
    pulses[operations["saturation"]]["waveforms"]["I"]]["sample"]
expected_f_rabi = drive_amp / (2 * abs(x180_area) * 1e-9)  # [Hz], samples are 1 ns
print(f"drive amplitude: {drive_scale:g} x saturation pulse, "
      f"expected Rabi frequency {expected_f_rabi / 1e6:.3f} MHz")

# pulse lengths up to 2 us, in clock cycles of 4 ns (the shortest pulse is 4 cycles)
max_length_ns = 2000  # longest pulse [ns]
step_cycles = 2       # 2 cycles = 8 ns
lengths_cycles = np.arange(4, max_length_ns // 4 + 1, step_cycles)
lengths_ns = 4 * lengths_cycles
n_points = len(lengths_cycles)

# QUA durations are in clock cycles of 4 ns
if wait_ns < 16 or wait_ns % 4 != 0:
    raise ValueError("wait_ns must be at least 16 ns and a multiple of 4 ns.")

# ---------------------------------------------------------------- QUA program
with program() as qua_program:
    n = declare(int)
    length = declare(int)  # [clock cycles]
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
        align(drive, resonator)  # the next pulse starts after the pause

        with for_(*from_array(length, lengths_cycles)):  # inner loop: pulse lengths
            play("saturation" * amp(drive_scale), drive, duration=length)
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
        # averages of I, Q, I^2, Q^2 at each pulse length (see mes_fr.py)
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
run_time_s = n_avg * (np.sum(lengths_ns + wait_ns + overhead_ns) + wait_ns + overhead_ns) / 1e9
print(f"{n_points} pulse lengths x {n_avg} shots, about {run_time_s / 60:.1f} min")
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
output_path = os.path.join("data", f"mes_Tpi_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv", np.column_stack([lengths_ns, I, dI, Q, dQ, shift, dshift]),
           delimiter=",", header="t_ns,I,dI,Q,dQ,shift,dshift", comments="",
           fmt=["%.0f"] + ["%.6e", "%.3e"] * 3)
np.savetxt(output_path.replace("mes_", "refs_") + ".csv", np.column_stack(references),
           delimiter=",", header="I_rest,Q_rest", comments="", fmt="%.6e")

measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "t_pi_cal_ns": 1e9 / (2 * expected_f_rabi),  # expected from the config's x180 pulse
    "references": {
        "rest_shots": n_avg,  # one in every repetition
        "center_rest": center_rest,  # [I, Q]
        "rest_err": rest_err,  # shared by all points
        "drift_in_errors": drift,  # first half to second
    },
    "settings": {
        "fr_file": os.path.basename(fr_file), "fr_if_hz": fr_if,
        "f01_file": os.path.basename(f01_file), "f01_if_hz": f01_if,
        "drive_amp_scale": drive_scale, "drive_amp": drive_amp,
        "t_min_ns": lengths_ns[0], "t_max_ns": lengths_ns[-1], "t_step_ns": 4 * step_cycles,
        "n_points": n_points, "n_avg": n_avg, "wait_ns": wait_ns,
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
ax.set_title(f"{qubit} Rabi oscillations in the I-Q plane")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("  drift of the rest point, first half to second, in errors: "
      + ", ".join(f"{label} {v:.1f}" for label, v in drift.items()))
print("saved", output_path + ".csv, .json, _IQ.png and the rest shots")
plt.show()
