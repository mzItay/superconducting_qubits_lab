r"""Measure long Rabi oscillations of one qubit on the qolab machine.

Like mes_Tpi.py (readout at f_r, drive at f01, pulse length swept), but with much longer
pulses. The qubit swings between |0> and |1> many times, and the swings slowly fade.
fit_Tr.py then finds T_R, the time they take to shrink by a factor e.

The result is given as p1, the chance that the qubit is in |1>. For this, every repetition
of the sweep starts with two reference shots, one at rest and one after a pi pulse. Their
averages mark p1 = 0 and p1 = 1 on the I-Q plane. If the signal drifts during the run,
they drift with the data; see README.md.

Run fit_fr.py, fit_f01.py and fit_Tpi.py for the same qubit first. The drive
amplitude is the one used in mes_Tpi.py. Output, in data/:
    mes_Tr_q1_<time>.csv     columns t_ns, I, dI, Q, dQ, p1, dp1
    mes_Tr_q1_<time>.json    settings of the run and the references
    mes_Tr_q1_<time>_IQ.png  the points on the I-Q plane
    refs_Tr_q1_<time>.csv    every reference shot, in order

Run from this folder (~4.5 min):
    .\.venv\Scripts\python.exe mes_Tr.py
    .\.venv\Scripts\python.exe mes_Tr.py Q1 100
Optional inputs, in this order:
    qubit          Q1 ... Q6, default Q1
    longest pulse  in us, default 50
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

# the drive is the "saturation" pulse at the same amplitude as in mes_Tpi.py
drive_scale = tpi_result["settings"]["drive_amp_scale"]
T_pi = tpi_result["t_pi_ns"]
print(f"T_pi = {T_pi:.2f} ns, from {tpi_file}")

pi_cycles, pi_scale = whole_cycles(tpi_result)  # pi pulse of the reference shots

n_avg = 500        # shots at each pulse length, and of each reference
wait_ns = 400_000  # pause between shots, ~6 x T1 of Q1

# pulse lengths in clock cycles of 4 ns, in steps of ~0.2 T_pi
max_length_ns = float(sys.argv[2]) * 1000 if len(sys.argv) > 2 else 50_000  # longest pulse [ns]
step_cycles = max(1, round(0.2 * T_pi / 4))
lengths_cycles = np.arange(4, int(max_length_ns) // 4 + 1, step_cycles)
lengths_ns = 4 * lengths_cycles
print(f"pulse length step: {4 * step_cycles} ns = {4 * step_cycles / T_pi:.3f} T_pi")
n_points = len(lengths_cycles)
if n_points < 6:
    raise ValueError("Use at least six pulse lengths for a five-parameter fit.")

# QUA durations are in clock cycles of 4 ns
if wait_ns < 16 or wait_ns % 4 != 0:
    raise ValueError("wait_ns must be at least 16 ns and a multiple of 4 ns.")

# ---------------------------------------------------------------- QUA program
# its commands are inserted into the QUA program wherever it is called
def reference_shot(pulse_scale, I, Q, I_ref_stream, Q_ref_stream):
    """One reference shot: a pulse as long as the pi pulse, then the readout."""
    play("saturation" * amp(pulse_scale), drive, duration=pi_cycles)
    align(drive, resonator)  # readout starts after the pulse
    measure("readout", resonator,
            dual_demod.full("iw1", "iw2", I),
            dual_demod.full("iw3", "iw1", Q))
    save(I, I_ref_stream)
    save(Q, Q_ref_stream)
    wait(wait_ns // 4, resonator)
    align(drive, resonator)  # the next pulse starts after the pause


with program() as qua_program:
    n = declare(int)
    length = declare(int)  # [clock cycles]
    I = declare(fixed)
    Q = declare(fixed)
    I_stream = declare_output_stream()
    Q_stream = declare_output_stream()
    I_rest_stream = declare_output_stream()
    Q_rest_stream = declare_output_stream()
    I_pi_stream = declare_output_stream()
    Q_pi_stream = declare_output_stream()

    with for_(n, 0, n < n_avg, n + 1):  # outer loop: repetitions
        reference_shot(0.0, I, Q, I_rest_stream, Q_rest_stream)  # at rest: amplitude 0, no pulse
        reference_shot(pi_scale, I, Q, I_pi_stream, Q_pi_stream)  # after a pi pulse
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
        # no average(): keep every reference shot
        I_rest_stream.buffer(n_avg).save("I_rest")
        Q_rest_stream.buffer(n_avg).save("Q_rest")
        I_pi_stream.buffer(n_avg).save("I_pi")
        Q_pi_stream.buffer(n_avg).save("Q_pi")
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
run_time_s = n_avg * (np.sum(lengths_ns + wait_ns + overhead_ns)
                      + 2 * (wait_ns + overhead_ns)) / 1e9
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

# ---------------------------------------------------------------- p1
I_rest, Q_rest, I_pi, Q_pi = references = [
    np.array(result[label]) for label in ("I_rest", "Q_rest", "I_pi", "Q_pi")]
center_rest = np.array([I_rest.mean(), Q_rest.mean()])
center_pi = np.array([I_pi.mean(), Q_pi.mean()])

# state discrimination axis: from the |0> cloud to the |1> cloud
direction = center_pi - center_rest
separation = np.hypot(*direction)
direction_I, direction_Q = direction / separation  # unit vector along the axis

# p1 is the position along this axis: 0 at center_rest, 1 at center_pi. Do not clip p1:
# clipping would bias the fit.
p1 = ((I - center_rest[0]) * direction_I + (Q - center_rest[1]) * direction_Q) / separation
dp1 = np.sqrt((direction_I * dI)**2 + (direction_Q * dQ)**2
              + 2 * direction_I * direction_Q * cov_IQ) / separation

# errors of the two reference centers, in p1 (shared by all points)
rest_std = np.std(I_rest * direction_I + Q_rest * direction_Q, ddof=1) / separation
pi_std = np.std(I_pi * direction_I + Q_pi * direction_Q, ddof=1) / separation
p1_err_at_0 = rest_std / np.sqrt(n_avg)
p1_err_at_1 = pi_std / np.sqrt(n_avg)

# change of each reference from the first half of the run to the second, in errors
drift = {}
for label, shots in zip(("I_rest", "Q_rest", "I_pi", "Q_pi"), references):
    first, second = np.array_split(shots, 2)
    drift[label] = (abs(second.mean() - first.mean())
                    / np.sqrt(first.var(ddof=1) / len(first) + second.var(ddof=1) / len(second)))
if max(drift.values()) > 3:
    print("Warning: the references moved during the run. The data moved with them, so this "
          "averages out.")

# ---------------------------------------------------------------- save
output_path = os.path.join("data", f"mes_Tr_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv", np.column_stack([lengths_ns, I, dI, Q, dQ, p1, dp1]),
           delimiter=",", header="t_ns,I,dI,Q,dQ,p1,dp1", comments="",
           fmt=["%.0f"] + ["%.6e", "%.3e"] * 3)
np.savetxt(output_path.replace("mes_", "refs_") + ".csv", np.column_stack(references),
           delimiter=",", header="I_rest,Q_rest,I_pi,Q_pi", comments="", fmt="%.6e")

measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "references": {
        "pairs": n_avg,  # one in every repetition
        "center_rest": center_rest,  # [I, Q]
        "center_pi": center_pi,
        "p1_err_at_0": p1_err_at_0,  # shared by all points
        "p1_err_at_1": p1_err_at_1,
        "drift_in_errors": drift,  # first half to second
    },
    "settings": {
        "fr_file": os.path.basename(fr_file), "fr_if_hz": fr_if,
        "f01_file": os.path.basename(f01_file), "f01_if_hz": f01_if,
        "tpi_file": os.path.basename(tpi_file), "t_pi_ns": T_pi,
        "drive_amp_scale": drive_scale,
        "pi_pulse_ns": 4 * pi_cycles, "pi_amp_scale": pi_scale,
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
ax.plot(*center_rest * 1e6, "o", color="C0", mec="k", ms=9, label=r"Reference $|0\rangle$")
ax.plot(*center_pi * 1e6, "s", color="C1", mec="k", ms=9, label=r"Reference $|1\rangle$")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(f"{qubit} Rabi decay in the I-Q plane")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("  reference drift, first half to second, in errors: "
      + ", ".join(f"{label} {v:.1f}" for label, v in drift.items()))
print("saved", output_path + ".csv, .json, _IQ.png and the reference shots")
# the two reference centers must be clearly apart: at least 10 errors
if not max(p1_err_at_0, p1_err_at_1) < 0.1:
    raise ValueError("The centers of the two clouds must be finite and distinct: "
                     "did the pi pulse flip the qubit? The data are saved, but p1 is not usable.")
plt.show()
