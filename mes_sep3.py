r"""Measure single shots of the three qubit states |0>, |1>, |2> on the qolab machine.

Like mes_sep.py, with three kinds of shots in turn:
    0:  readout
    1:  pi pulse 0 -> 1                     -> readout
    2:  pi pulse 0 -> 1, pi pulse 1 -> 2    -> readout
The shots are NOT averaged: each kind forms a cloud on the I-Q plane.

At f_r, where the other scripts read out, |1> and |2> can look alike. So the shots are
repeated at 21 readout frequencies below f_r. fit_sep3.py then finds the best one, and
mes_12.py reads out there.

Run fit_fr.py, fit_f01.py, fit_Tpi.py, fit_f12.py and fit_Tpi12.py for the same qubit first.
Output, in data/:
    mes_sep3_q1_<time>.csv     center (I, Q) and width of each cloud, at each readout frequency
    mes_sep3_q1_<time>.json    settings of the run
    mes_sep3_q1_<time>_IQ.png  the centers on the I-Q plane
    shots_sep3_q1_<time>.csv   I and Q of every shot, at each readout frequency

Run from this folder (~1.5 min):
    .\.venv\Scripts\python.exe mes_sep3.py
Optional input:
    qubit  Q1 ... Q6, default Q1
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


fr_file, fr_result = newest_result("fit_fr")
f01_file, f01_result = newest_result("fit_f01")
tpi_file, tpi_result = newest_result("fit_Tpi")
f12_file, f12_result = newest_result("fit_f12")
tpi12_file, tpi12_result = newest_result("fit_Tpi12")
fr_if = int(round(fr_result["fr_if_hz"]))
f01_if = int(round(f01_result["f01_if_hz"]))
f12_if = int(round(f12_result["f12_if_hz"]))
pi_01_cycles, pi_01_scale = whole_cycles(tpi_result)
pi_12_cycles, pi_12_scale = whole_cycles(tpi12_result)
print(f"pi pulse 0 -> 1: {4 * pi_01_cycles} ns at {pi_01_scale:.4f} x saturation, "
      f"IF {f01_if / 1e6:.4f} MHz")
print(f"pi pulse 1 -> 2: {4 * pi_12_cycles} ns at {pi_12_scale:.4f} x saturation, "
      f"IF {f12_if / 1e6:.4f} MHz")

# readout frequencies: below f_r, because the full readout amplitude and excited states lower
# the resonance
readout_ifs = fr_if + np.arange(-2_000_000, 1, 100_000)
n_points = len(readout_ifs)
n_shots = 2000     # shots of each kind at each readout frequency
wait_ns = 600_000  # pause between shots, ~9 x T1 of Q1
# QUA durations are in clock cycles of 4 ns
if wait_ns < 16 or wait_ns % 4 != 0:
    raise ValueError("wait_ns must be at least 16 ns and a multiple of 4 ns.")

# fixed frequencies are set here, in a copy of the config, and not with update_frequency:
# with two such lines before the loop, qolab read out at the drive's frequency
run_config = copy.deepcopy(config)
run_config["elements"][resonator]["intermediate_frequency"] = fr_if
run_config["elements"][drive]["intermediate_frequency"] = f01_if
# The 1 -> 2 pulses get their own element: a copy of the drive, on the same line, at f12.
# With update_frequency for both the drive and the readout in one loop, qolab used wrong
# frequencies.
drive_12 = f"{drive}_12"
run_config["elements"][drive_12] = copy.deepcopy(run_config["elements"][drive])
run_config["elements"][drive_12]["intermediate_frequency"] = f12_if


# ---------------------------------------------------------------- QUA program
# its commands are inserted into the QUA program wherever it is called
def prepare(state):
    """Lift the qubit from |0> to the given state: no pulse, one pi pulse, or two."""
    if state >= 1:
        play("saturation" * amp(pi_01_scale), drive, duration=pi_01_cycles)
    if state == 2:
        align(drive, drive_12)  # one pulse after the other
        play("saturation" * amp(pi_12_scale), drive_12, duration=pi_12_cycles)


with program() as qua_program:
    n = declare(int)
    f = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    I_stream = declare_output_stream()
    Q_stream = declare_output_stream()

    with for_(n, 0, n < n_shots, n + 1):         # outer loop: repetitions
        with for_(*from_array(f, readout_ifs)):  # inner loop: readout frequencies
            # plain Python loop: writes the three shots into the program, one after the other
            for state in (0, 1, 2):
                prepare(state)
                align(drive, drive_12, resonator)  # readout starts after the pulses
                update_frequency(resonator, f)
                measure("readout", resonator,
                        dual_demod.full("iw1", "iw2", I),
                        dual_demod.full("iw3", "iw1", Q))
                save(I, I_stream)
                save(Q, Q_stream)
                wait(wait_ns // 4, resonator)
                align(drive, drive_12, resonator)  # the next pulse starts after the pause

    with stream_processing():
        # no averaging: keep every shot
        I_stream.buffer(3).buffer(n_points).buffer(n_shots).save("I")
        Q_stream.buffer(3).buffer(n_points).buffer(n_shots).save("Q")

# ---------------------------------------------------------------- run
token = json.loads("{" + open("Tokens.txt").read() + "}")["qolab"]
qc = IQCC_Cloud(quantum_computer_backend="qolab", api_token=token)
start_time = datetime.datetime.now(datetime.timezone.utc)
# expected run time; qolab stops a job after 60 s unless given a longer limit
overhead_ns = 3500  # rough time of the readout and pi pulses in each shot
run_time_s = 3 * n_points * n_shots * (wait_ns + overhead_ns) / 1e9
print(f"{n_points} readout frequencies x 3 x {n_shots} shots, about {run_time_s / 60:.1f} min")
job = qc.execute(qua_program, run_config, options={"timeout": int(1.5 * run_time_s + 60)})
end_time = datetime.datetime.now(datetime.timezone.utc)
result = job.get("result") or {}
if not result:
    print(job.get("stderr"))
    print(job.get("stdout"))
    raise RuntimeError("No measurement results returned. Check the logs.")

# from here on I and Q are the measured shots, no longer the QUA variables
I, Q = np.array(result["I"]), np.array(result["Q"])
if any(x.size != 3 * n_points * n_shots or not np.all(np.isfinite(x)) for x in (I, Q)):
    raise RuntimeError("Incomplete or invalid measurement data.")
# IQ[shot, readout frequency, state] = (I, Q)
IQ = np.stack([I, Q], axis=-1).reshape(n_shots, n_points, 3, 2)

centers = IQ.mean(axis=0)  # [readout frequency, state] = (I, Q)
# width of each cloud, [readout frequency, state]: the larger of its spreads in I and in Q
widths = IQ.std(axis=0, ddof=1).max(axis=-1)

# ---------------------------------------------------------------- save
output_path = os.path.join("data", f"mes_sep3_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
clouds = np.concatenate([centers, widths[..., None]], axis=-1)  # I, Q, width of each state
np.savetxt(output_path + ".csv", np.column_stack([readout_ifs, clouds.reshape(n_points, 9)]),
           delimiter=",", header="if_Hz,I_0,Q_0,width_0,I_1,Q_1,width_1,I_2,Q_2,width_2",
           comments="", fmt=["%.0f"] + ["%.6e"] * 9)
# every shot: first all shots at the first readout frequency, then at the next one, ...
shots = IQ.swapaxes(0, 1).reshape(n_points * n_shots, 6)
np.savetxt(output_path.replace("mes_", "shots_") + ".csv",
           np.column_stack([np.repeat(readout_ifs, n_shots), shots]), delimiter=",",
           header="if_Hz,I_0,Q_0,I_1,Q_1,I_2,Q_2", comments="", fmt=["%.0f"] + ["%.6e"] * 6)

measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "settings": {
        "fr_file": os.path.basename(fr_file), "fr_if_hz": fr_if,
        "f01_file": os.path.basename(f01_file), "f01_if_hz": f01_if,
        "tpi_file": os.path.basename(tpi_file),
        "pi_01_ns": 4 * pi_01_cycles, "pi_01_amp_scale": pi_01_scale,
        "f12_file": os.path.basename(f12_file), "f12_if_hz": f12_if,
        "tpi12_file": os.path.basename(tpi12_file),
        "pi_12_ns": 4 * pi_12_cycles, "pi_12_amp_scale": pi_12_scale,
        "n_points": n_points, "n_shots": n_shots, "wait_ns": wait_ns,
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
for state, marker in enumerate("os^"):  # one point for each readout frequency
    ax.plot(*centers[:, state].T * 1e6, marker + "-", color=f"C{state}", lw=0.7,
            label=rf"$|{state}\rangle$ prepared, mean")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(f"{qubit} three states in the I-Q plane, at all readout frequencies")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("saved", output_path + ".csv, .json, _IQ.png and every shot")
plt.show()
