r"""Measure single shots of the two qubit states on the qolab machine.

The readout tone is parked at f_r (from fit_fr.py) and the drive tone at f01 (from
fit_f01.py). Two kinds of shots are taken in turn, 10000 times:
    rest:  readout               (qubit in |0>, its ground state)
    pi:    pi pulse -> readout   (qubit flipped to |1>, its excited state)
Here the shots are NOT averaged: every single shot is one point on the I-Q plane.
The two kinds form two clouds. fit_sep.py then finds how well one shot can tell the
two states apart.

Run fit_fr.py, fit_f01.py and fit_Tpi.py for the same qubit first. The drive
amplitude is the one used in mes_Tpi.py. Output, in data/:
    mes_sep_q1_<time>.csv     I and Q of every shot, at rest and after pi
    mes_sep_q1_<time>.json    settings of the run
    mes_sep_q1_<time>_IQ.png  all shots on the I-Q plane, color-coded

Run from this folder (~20 s):
    .\.venv\Scripts\python.exe mes_sep.py
    .\.venv\Scripts\python.exe mes_sep.py Q1 400
Optional inputs, in this order:
    qubit  Q1 ... Q6, default Q1
    pause  between shots in us, default 800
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


def whole_cycles(result):
    """T_pi rounded to whole clock cycles of 4 ns, and the amplitude corrected to match."""
    cycles = round(result["t_pi_ns"] / 4)
    return cycles, result["settings"]["drive_amp_scale"] * result["t_pi_ns"] / (4 * cycles)


# readout parked at the fitted f_r, drive at the fitted f01
fr_file, fr_result = newest_result("fit_fr")
f01_file, f01_result = newest_result("fit_f01")
tpi_file, tpi_result = newest_result("fit_Tpi")
fr_if = int(round(fr_result["fr_if_hz"]))
f01_if = int(round(f01_result["f01_if_hz"]))
# fixed frequencies are set here, in a copy of the config, and not with update_frequency:
# with two such lines before the loop, qolab read out at the drive's frequency
run_config = copy.deepcopy(config)
run_config["elements"][resonator]["intermediate_frequency"] = fr_if
run_config["elements"][drive]["intermediate_frequency"] = f01_if
print(f"readout at IF {fr_if / 1e6:.4f} MHz, from {fr_file}")
print(f"drive at IF {f01_if / 1e6:.4f} MHz, from {f01_file}")

pi_cycles, pi_scale = whole_cycles(tpi_result)
print(f"pi pulse: {4 * pi_cycles} ns at {pi_scale:.4f} x saturation pulse, from {tpi_file}")

n_shots = 10_000  # shots of each kind (rest, pi)
# pause between shots, ~12 x T1 of Q1
wait_ns = int(float(sys.argv[2]) * 1000) if len(sys.argv) > 2 else 800_000
# QUA durations are in clock cycles of 4 ns
if wait_ns < 16 or wait_ns % 4 != 0:
    raise ValueError("wait_ns must be at least 16 ns and a multiple of 4 ns.")

# ---------------------------------------------------------------- QUA program
with program() as qua_program:
    n = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    I_rest_stream = declare_output_stream()
    Q_rest_stream = declare_output_stream()
    I_pi_stream = declare_output_stream()
    Q_pi_stream = declare_output_stream()

    with for_(n, 0, n < n_shots, n + 1):  # outer loop: repetitions
        # shot 1: qubit at rest
        measure("readout", resonator,
                dual_demod.full("iw1", "iw2", I),
                dual_demod.full("iw3", "iw1", Q))
        save(I, I_rest_stream)
        save(Q, Q_rest_stream)
        wait(wait_ns // 4, resonator)
        align(drive, resonator)  # the next pulse starts after the pause

        # shot 2: qubit flipped by a pi pulse
        play("saturation" * amp(pi_scale), drive, duration=pi_cycles)
        align(drive, resonator)  # readout starts after the pulse
        measure("readout", resonator,
                dual_demod.full("iw1", "iw2", I),
                dual_demod.full("iw3", "iw1", Q))
        save(I, I_pi_stream)
        save(Q, Q_pi_stream)
        wait(wait_ns // 4, resonator)
        align(drive, resonator)  # the next pulse starts after the pause

    with stream_processing():
        # no averaging: keep every shot
        I_rest_stream.buffer(n_shots).save("I_rest")
        Q_rest_stream.buffer(n_shots).save("Q_rest")
        I_pi_stream.buffer(n_shots).save("I_pi")
        Q_pi_stream.buffer(n_shots).save("Q_pi")

# ---------------------------------------------------------------- run
token = json.loads("{" + open("Tokens.txt").read() + "}")["qolab"]
qc = IQCC_Cloud(quantum_computer_backend="qolab", api_token=token)
start_time = datetime.datetime.now(datetime.timezone.utc)
# expected run time; qolab stops a job after 60 s unless given a longer limit
overhead_ns = 3000  # rough time of the readout in each shot
run_time_s = 2 * n_shots * (wait_ns + overhead_ns) / 1e9
print(f"2 x {n_shots} shots, about {run_time_s:.0f} s")
job = qc.execute(qua_program, run_config, options={"timeout": int(1.5 * run_time_s + 60)})
end_time = datetime.datetime.now(datetime.timezone.utc)
result = job.get("result") or {}
if not result:
    print(job.get("stderr"))
    print(job.get("stdout"))
    raise RuntimeError("No measurement results returned. Check the logs.")

I_rest, Q_rest = np.array(result["I_rest"]), np.array(result["Q_rest"])
I_pi, Q_pi = np.array(result["I_pi"]), np.array(result["Q_pi"])

if any(x.size != n_shots or not np.all(np.isfinite(x)) for x in (I_rest, Q_rest, I_pi, Q_pi)):
    raise RuntimeError("Incomplete or invalid measurement data.")

# ---------------------------------------------------------------- save
output_path = os.path.join("data", f"mes_sep_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv", np.column_stack([I_rest, Q_rest, I_pi, Q_pi]),
           delimiter=",", header="I_rest,Q_rest,I_pi,Q_pi", comments="", fmt="%.6e")

measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "settings": {
        "fr_file": os.path.basename(fr_file), "fr_if_hz": fr_if,
        "f01_file": os.path.basename(f01_file), "f01_if_hz": f01_if,
        "tpi_file": os.path.basename(tpi_file), "pi_pulse_ns": 4 * pi_cycles,
        "pi_amp_scale": pi_scale,
        "n_shots": n_shots, "wait_ns": wait_ns,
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
# drawn in turn so that neither cloud hides the other
I_all = np.column_stack([I_rest, I_pi]).ravel()
Q_all = np.column_stack([Q_rest, Q_pi]).ravel()
colors = np.tile(["C0", "C1"], n_shots)
ax.scatter(I_all * 1e6, Q_all * 1e6, c=colors, s=3, alpha=0.3, linewidths=0)
ax.plot([], [], "o", color="C0", label=r"$|0\rangle$ prepared")  # for the legend
ax.plot([], [], "o", color="C1", label=r"$|1\rangle$ prepared")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(f"{qubit} single shots in the I-Q plane")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("saved", output_path + ".csv, .json, _IQ.png")
plt.show()
