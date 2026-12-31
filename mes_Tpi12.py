r"""Measure short Rabi oscillations between |1> and |2> on the qolab machine.

Like mes_Tpi.py, but one level higher. A pi pulse at f01 lifts the qubit to |1>. Then the
drive tone, now at f12 (from fit_f12.py), is played for a time t, up to 2 us. A last pi
pulse at f01 brings whatever is in |1> back to |0>, so only |2> looks different. At each
length two kinds of shots are taken in turn:
    off:  pi(f01) -> wait t       -> pi(f01) -> readout   (ends in |0>)
    on:   pi(f01) -> drive pulse t -> pi(f01) -> readout  (swings between |0> and |2>)
fit_Tpi12.py then finds T_pi12, the length of a pi pulse between |1> and |2>.

Run fit_fr.py, fit_f01.py, fit_Tpi.py and fit_f12.py for the same qubit first. Output, in
data/:
    mes_Tpi12_q1_<time>.csv     off point, on point, shift, with errors
    mes_Tpi12_q1_<time>.json    settings of the run
    mes_Tpi12_q1_<time>_IQ.png  the off and on points on the I-Q plane

Run from this folder (~2 min):
    .\.venv\Scripts\python.exe mes_Tpi12.py
    .\.venv\Scripts\python.exe mes_Tpi12.py Q1 0.25
Optional inputs, in this order:
    qubit      Q1 ... Q6, default Q1
    amplitude  of the drive, as a fraction of the saturation pulse, default that of
               mes_Tpi.py / sqrt(2)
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

# The transition 1 -> 2 reacts sqrt(2) times more strongly to the drive than 0 -> 1. By
# default the amplitude is that much smaller, so the pi pulse is about as long as T_pi.
f12_file, f12_result = newest_result("fit_f12")
f12_if = int(round(f12_result["f12_if_hz"]))
drive_01_scale = tpi_result["settings"]["drive_amp_scale"]
drive_scale = float(sys.argv[2]) if len(sys.argv) > 2 else round(drive_01_scale / np.sqrt(2), 3)
expected_T_pi = tpi_result["t_pi_ns"] * drive_01_scale / (np.sqrt(2) * drive_scale)
print(f"drive amplitude: {drive_scale:g} x saturation pulse, "
      f"expected T_pi12 {expected_T_pi:.0f} ns")

n_avg = 500        # shots of each kind (off, on) at each pulse length
wait_ns = 400_000  # pause between shots, ~6 x T1 of Q1

# fixed frequencies are set here, in a copy of the config, and not with update_frequency:
# with two such lines before the loop, qolab read out at the drive's frequency
run_config = copy.deepcopy(config)
run_config["elements"][resonator]["intermediate_frequency"] = fr_if
run_config["elements"][drive]["intermediate_frequency"] = f01_if
print(f"readout at IF {fr_if / 1e6:.4f} MHz, from {fr_file}")
print(f"pi pulse at IF {f01_if / 1e6:.4f} MHz, from {f01_file} and {tpi_file}")
print(f"drive at IF {f12_if / 1e6:.4f} MHz, from {f12_file}")

# pulse lengths up to 2 us, in clock cycles of 4 ns (the shortest pulse is 4 cycles)
max_length_ns = 2000  # longest pulse [ns]
step_cycles = 2       # 2 cycles = 8 ns
lengths_cycles = np.arange(4, max_length_ns // 4 + 1, step_cycles)
lengths_ns = 4 * lengths_cycles
n_points = len(lengths_cycles)


# ---------------------------------------------------------------- QUA program
# its commands are inserted into the QUA program wherever it is called
def pi_01():
    """pi pulse at f01: |0> -> |1>, and also |1> -> |0>. It does nothing to |2>."""
    update_frequency(drive, f01_if)
    play("saturation" * amp(pi_01_scale), drive, duration=pi_01_cycles)


with program() as qua_program:
    n = declare(int)
    length = declare(int)  # [clock cycles]
    I = declare(fixed)
    Q = declare(fixed)
    I_off_stream = declare_output_stream()
    Q_off_stream = declare_output_stream()
    I_on_stream = declare_output_stream()
    Q_on_stream = declare_output_stream()

    with for_(n, 0, n < n_avg, n + 1):                   # outer loop: repetitions
        with for_(*from_array(length, lengths_cycles)):  # inner loop: pulse lengths
            # shot 1: drive off (wait as long as the drive would take)
            pi_01()
            wait(length, drive)
            pi_01()
            align(drive, resonator)
            measure("readout", resonator,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            save(I, I_off_stream)
            save(Q, Q_off_stream)
            wait(wait_ns // 4, resonator)
            align(drive, resonator)  # the next pulse starts after the pause

            # shot 2: drive on for this length
            pi_01()
            update_frequency(drive, f12_if)
            play("saturation" * amp(drive_scale), drive, duration=length)
            pi_01()
            align(drive, resonator)
            measure("readout", resonator,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            save(I, I_on_stream)
            save(Q, Q_on_stream)
            wait(wait_ns // 4, resonator)
            align(drive, resonator)  # the next pulse starts after the pause

    with stream_processing():
        # averages of I, Q, I^2, Q^2 at each pulse length, off and on (see mes_fr.py)
        I_off_stream.buffer(n_points).average().save("I_off")
        Q_off_stream.buffer(n_points).average().save("Q_off")
        (I_off_stream * I_off_stream).buffer(n_points).average().save("I_off_sq")
        (Q_off_stream * Q_off_stream).buffer(n_points).average().save("Q_off_sq")
        I_on_stream.buffer(n_points).average().save("I_on")
        Q_on_stream.buffer(n_points).average().save("Q_on")
        (I_on_stream * I_on_stream).buffer(n_points).average().save("I_on_sq")
        (Q_on_stream * Q_on_stream).buffer(n_points).average().save("Q_on_sq")
        # averages of I Q, for the covariance of I and Q
        (I_off_stream * Q_off_stream).buffer(n_points).average().save("IQ_off")
        (I_on_stream * Q_on_stream).buffer(n_points).average().save("IQ_on")

# ---------------------------------------------------------------- run
token = json.loads("{" + open("Tokens.txt").read() + "}")["qolab"]
qc = IQCC_Cloud(quantum_computer_backend="qolab", api_token=token)
start_time = datetime.datetime.now(datetime.timezone.utc)
# expected run time; qolab stops a job after 60 s unless given a longer limit
overhead_ns = 3000  # rough time of the readout in each shot
run_time_s = n_avg * 2 * np.sum(lengths_ns + 8 * pi_01_cycles + wait_ns + overhead_ns) / 1e9
print(f"{n_points} pulse lengths x 2 x {n_avg} shots, about {run_time_s / 60:.1f} min")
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


I_off, dI_off = mean_and_error("I_off")
Q_off, dQ_off = mean_and_error("Q_off")
I_on, dI_on = mean_and_error("I_on")
Q_on, dQ_on = mean_and_error("Q_on")
# I and Q scatter together: errors of quantities that mix them need the covariance
cov_off = (np.array(result["IQ_off"]) - I_off * Q_off) / n_avg
cov_on = (np.array(result["IQ_on"]) - I_on * Q_on) / n_avg

if any(x.size != n_points or not np.all(np.isfinite(x))
       for x in (I_off, dI_off, Q_off, dQ_off, I_on, dI_on, Q_on, dQ_on,
                 cov_off, cov_on)):
    raise RuntimeError("Incomplete or invalid measurement data.")

# shift of the on point along the line on which it moves; unlike a distance it can go
# below zero, so noise does not lift the points near |0>
delta_I, delta_Q = I_on - I_off, Q_on - Q_off
direction = np.array([delta_I.sum(), delta_Q.sum()])
direction_I, direction_Q = direction / np.hypot(*direction)  # unit vector along the line
shift = delta_I * direction_I + delta_Q * direction_Q
# propagated error
dshift = np.sqrt(direction_I**2 * (dI_on**2 + dI_off**2)
                 + direction_Q**2 * (dQ_on**2 + dQ_off**2)
                 + 2 * direction_I * direction_Q * (cov_on + cov_off))

# ---------------------------------------------------------------- save
output_path = os.path.join("data", f"mes_Tpi12_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv",
           np.column_stack([lengths_ns, I_off, dI_off, Q_off, dQ_off,
                            I_on, dI_on, Q_on, dQ_on, shift, dshift]),
           delimiter=",", comments="",
           header="t_ns,I_off,dI_off,Q_off,dQ_off,I_on,dI_on,Q_on,dQ_on,shift,dshift",
           fmt=["%.0f"] + ["%.6e", "%.3e"] * 5)

measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "t_pi_expected_ns": expected_T_pi,  # from T_pi, with the factor sqrt(2)
    "settings": {
        "fr_file": os.path.basename(fr_file), "fr_if_hz": fr_if,
        "f01_file": os.path.basename(f01_file), "f01_if_hz": f01_if,
        "tpi_file": os.path.basename(tpi_file),
        "pi_01_ns": 4 * pi_01_cycles, "pi_01_amp_scale": pi_01_scale,
        "f12_file": os.path.basename(f12_file), "f12_if_hz": f12_if,
        "drive_amp_scale": drive_scale,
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
# I-Q plane: "off" points form one spot, "on" points swing along a line
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.errorbar(I_off * 1e6, Q_off * 1e6, xerr=dI_off * 1e6, yerr=dQ_off * 1e6, fmt="o", lw=0.7,
            color="C0", label="Drive off")
ax.errorbar(I_on * 1e6, Q_on * 1e6, xerr=dI_on * 1e6, yerr=dQ_on * 1e6, fmt="s", lw=0.7,
            color="C1", label="Drive on")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(rf"{qubit} Rabi oscillations ($|1\rangle$–$|2\rangle$) in the I-Q plane")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("saved", output_path + ".csv, .json, _IQ.png")
plt.show()
