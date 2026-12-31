r"""Measure the |1> -> |2> transition of one qubit on the qolab machine.

The same five experiments as for 0 -> 1, one level higher. Each one starts with a pi pulse at
f01, which lifts the qubit to |1>. "pi" below is the pi pulse at f12:
    T1       pi, wait x                                 how long |2> lives
    Tr       drive at f12 for a time x                  Rabi decay time
    T2star   pi/2, wait x, +-pi/2, detuned from f12     dephasing time (Ramsey)
    T2echo   pi/2, wait x/2, pi, wait x/2, +-pi/2       coherence time (Hahn echo)
    fid      x pi pulses in a row                       fidelity of the pi pulse
In T2star and T2echo every delay is measured twice, with opposite signs of the last pulse. In
the difference everything cancels that is not coherence, such as decay to |0>.
fit_12.py then finds the results.

p0, p1, p2 are the chances that the qubit is in |0>, |1>, |2>. Every repetition starts with one
reference shot of each state. Their averages mark three points on the I-Q plane, and every
averaged point is a mix of these three; see README.md. The references are spread over the whole
run because the signal of |1> can jump. Then it jumps in the references and the data alike.

Run fit_fr.py, fit_f01.py, fit_Tpi.py, fit_f12.py, fit_Tpi12.py and fit_sep3.py for the same
qubit first. Output, in data/:
    mes_12_T1_q1_<time>.csv      I, Q and p0, p1, p2 at each x, with errors
    mes_12_T1_q1_<time>.json     settings of the run and the references
    mes_12_T1_q1_<time>_IQ.png   the points on the I-Q plane
    refs_12_T1_q1_<time>.csv     every reference shot, in order

Run from this folder (1 to 3 min):
    .\.venv\Scripts\python.exe mes_12.py T1
    .\.venv\Scripts\python.exe mes_12.py Q2 T1
Inputs, in this order:
    qubit       Q1 ... Q6, default Q1; can be left out
    experiment  T1, Tr, T2star, T2echo or fid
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
EXPERIMENTS = ("T1", "Tr", "T2star", "T2echo", "fid")
*named_qubit, experiment = sys.argv[1:] or [""]
if experiment not in EXPERIMENTS or len(named_qubit) > 1:
    sys.exit(f"Name the experiment, e.g. mes_12.py T1 or mes_12.py Q2 T1. "
             f"Experiments: {', '.join(EXPERIMENTS)}")
qubit = named_qubit[0] if named_qubit else "Q1"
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
        raise FileNotFoundError(f"No {script} result for {qubit} in data/: run the steps "
                                "listed at the top of this file first.")
    with open(max(paths)) as file:
        return max(paths), json.load(file)


def whole_cycles(result):
    """T_pi rounded to whole clock cycles of 4 ns, and the amplitude corrected to match."""
    cycles = round(result["t_pi_ns"] / 4)
    return cycles, result["settings"]["drive_amp_scale"] * result["t_pi_ns"] / (4 * cycles)


f01_file, f01_result = newest_result("fit_f01")
tpi_file, tpi_result = newest_result("fit_Tpi")
f12_file, f12_result = newest_result("fit_f12")
tpi12_file, tpi12_result = newest_result("fit_Tpi12")
sep3_file, sep3_result = newest_result("fit_sep3")
f01_if = int(round(f01_result["f01_if_hz"]))
f12_if = int(round(f12_result["f12_if_hz"]))
pi_01_cycles, pi_01_scale = whole_cycles(tpi_result)
pi_12_cycles, pi_12_scale = whole_cycles(tpi12_result)
# pi/2 pulse at f12: half as long, amplitude corrected if that is not a whole cycle
pi_half_12_cycles = round(pi_12_cycles / 2)
pi_half_12_scale = pi_12_scale * pi_12_cycles / (2 * pi_half_12_cycles)
# the readout frequency at which the three states look most different
readout_if = sep3_result["readout_if_hz"]

# What is swept: a time or a number of pulses. Times are in ns here (sweep_values) and in
# clock cycles of 4 ns in the QUA program (sweep_qua).
detuning = 0  # detuning of the drive from f12 [Hz]
signs = [1]   # signs of the last pi/2 pulse
n_avg = 1000  # shots at each value (and sign)
if experiment == "T1":
    sweep_values = np.arange(16, 300_000, 5_000)
elif experiment == "Tr":
    drive_scale = tpi12_result["settings"]["drive_amp_scale"]
    # up to 40 us, in steps of 0.2 T_pi12
    sweep_values = 4 * np.arange(4, 10_000, round(0.2 * pi_12_cycles))
    n_avg = 400
elif experiment == "T2star":
    sweep_values = np.arange(16, 60_000, 400)
    detuning = 250_000
    signs = [1, -1]
elif experiment == "T2echo":
    # total delay; half of it on each side of the pi pulse
    sweep_values = np.arange(32, 100_000, 2_000)
    signs = [1, -1]
elif experiment == "fid":
    sweep_values = np.arange(201)  # number of pi pulses
    n_avg = 500
if experiment == "fid":
    sweep_qua = sweep_values
elif experiment == "T2echo":
    sweep_qua = sweep_values // 8  # half of the delay
else:
    sweep_qua = sweep_values // 4
wait_ns = 500_000  # pause between shots, ~7 x T1 of Q1
# QUA durations are in clock cycles of 4 ns
if wait_ns < 16 or wait_ns % 4 != 0:
    raise ValueError("wait_ns must be at least 16 ns and a multiple of 4 ns.")

# fixed frequencies are set here, in a copy of the config, and not with update_frequency:
# with two such lines before the loop, qolab read out at the drive's frequency
run_config = copy.deepcopy(config)
run_config["elements"][resonator]["intermediate_frequency"] = readout_if
run_config["elements"][drive]["intermediate_frequency"] = f01_if
# The 1 -> 2 pulses get their own elements: copies of the drive, on the same line (see
# mes_sep3.py). The one for the references is exactly at f12, without the detuning.
drive_12, drive_12_ref = f"{drive}_12", f"{drive}_12_ref"
for name, frequency in [(drive_12, f12_if + detuning), (drive_12_ref, f12_if)]:
    run_config["elements"][name] = copy.deepcopy(run_config["elements"][drive])
    run_config["elements"][name]["intermediate_frequency"] = frequency
all_elements = (drive, drive_12, drive_12_ref, resonator)
print(f"{qubit} {experiment}: readout IF {readout_if / 1e6:.4f} MHz, f01 {f01_if / 1e6:.4f} MHz, "
      f"f12 {f12_if / 1e6:.4f} MHz")
print(f"pi pulse 0 -> 1: {4 * pi_01_cycles} ns at {pi_01_scale:.4f} x saturation; "
      f"1 -> 2: {4 * pi_12_cycles} ns at {pi_12_scale:.4f}")


# ---------------------------------------------------------------- QUA program
# their commands are inserted into the QUA program wherever they are called
def pi_01():
    play("saturation" * amp(pi_01_scale), drive, duration=pi_01_cycles)


def pi_12(element):
    play("saturation" * amp(pi_12_scale), element, duration=pi_12_cycles)


def pi_half_12(sign):
    play("saturation" * amp(sign * pi_half_12_scale), drive_12, duration=pi_half_12_cycles)


def pulses(value, sign, pulse):
    """The pulses of one shot. value is the QUA variable that is swept; pulse counts in fid."""
    pi_01()                 # |0> -> |1>
    align(drive, drive_12)  # the 1 -> 2 pulses start after it
    if experiment == "T1":
        pi_12(drive_12)
        wait(value, drive_12)
    elif experiment == "Tr":
        play("saturation" * amp(drive_scale), drive_12, duration=value)
    elif experiment == "T2star":
        pi_half_12(1)
        wait(value, drive_12)
        pi_half_12(sign)
    elif experiment == "T2echo":
        pi_half_12(1)
        wait(value, drive_12)
        pi_12(drive_12)
        wait(value, drive_12)
        pi_half_12(sign)
    elif experiment == "fid":
        with for_(pulse, 0, pulse < value, pulse + 1):
            pi_12(drive_12)


def read_out(I, Q, I_stream, Q_stream):
    align(*all_elements)  # readout starts after the pulses
    measure("readout", resonator,
            dual_demod.full("iw1", "iw2", I),
            dual_demod.full("iw3", "iw1", Q))
    save(I, I_stream)
    save(Q, Q_stream)
    wait(wait_ns // 4, resonator)
    align(*all_elements)  # the next pulse starts after the pause


def reference_shots(I, Q, I_ref_stream, Q_ref_stream):
    """One shot of each state: |0>, |1> and |2>."""
    # plain Python loop: writes the three shots into the program, one after the other
    for state in (0, 1, 2):
        if state >= 1:
            pi_01()
        if state == 2:
            align(drive, drive_12_ref)
            pi_12(drive_12_ref)
        read_out(I, Q, I_ref_stream, Q_ref_stream)


with program() as qua_program:
    n = declare(int)
    value = declare(int)
    pulse = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    I_stream = declare_output_stream()
    Q_stream = declare_output_stream()
    I_ref_stream = declare_output_stream()
    Q_ref_stream = declare_output_stream()

    with for_(n, 0, n < n_avg, n + 1):  # outer loop: repetitions
        reference_shots(I, Q, I_ref_stream, Q_ref_stream)
        with for_(*from_array(value, sweep_qua)):  # inner loop: what is swept
            for sign in signs:  # plain Python loop: writes one shot for each sign
                pulses(value, sign, pulse)
                read_out(I, Q, I_stream, Q_stream)

    with stream_processing():
        # averages of I, Q, I^2, Q^2, I Q at each value and sign (see mes_fr.py)
        I_stream.buffer(len(signs)).buffer(len(sweep_values)).average().save("I")
        Q_stream.buffer(len(signs)).buffer(len(sweep_values)).average().save("Q")
        (I_stream * I_stream).buffer(len(signs)).buffer(len(sweep_values)).average().save("I_sq")
        (Q_stream * Q_stream).buffer(len(signs)).buffer(len(sweep_values)).average().save("Q_sq")
        (I_stream * Q_stream).buffer(len(signs)).buffer(len(sweep_values)).average().save("IQ")
        # no average(): keep every reference shot
        I_ref_stream.buffer(3).buffer(n_avg).save("I_ref")
        Q_ref_stream.buffer(3).buffer(n_avg).save("Q_ref")

# ---------------------------------------------------------------- run
token = json.loads("{" + open("Tokens.txt").read() + "}")["qolab"]
qc = IQCC_Cloud(quantum_computer_backend="qolab", api_token=token)
start_time = datetime.datetime.now(datetime.timezone.utc)
# expected run time; qolab stops a job after 60 s unless given a longer limit
overhead_ns = 4000  # rough time of the readout and pi pulses in each shot
shot_ns = sweep_values * 4 * pi_12_cycles if experiment == "fid" else sweep_values
run_time_s = n_avg * (len(signs) * np.sum(shot_ns + wait_ns + overhead_ns)
                      + 3 * (wait_ns + overhead_ns)) / 1e9
print(f"{len(sweep_values)} points x {len(signs)} x {n_avg} shots, about {run_time_s / 60:.1f} min")
job = qc.execute(qua_program, run_config, options={"timeout": int(1.5 * run_time_s + 60)})
end_time = datetime.datetime.now(datetime.timezone.utc)
result = job.get("result") or {}
if not result:
    print(job.get("stderr"))
    print(job.get("stdout"))
    raise RuntimeError("No measurement results returned. Check the logs.")

# from here on I and Q are the averages, no longer the QUA variables
# (one row per value and sign)
I, Q, I_sq, Q_sq, IQ = [np.array(result[label]).ravel()
                        for label in ("I", "Q", "I_sq", "Q_sq", "IQ")]
references = np.stack([result["I_ref"], result["Q_ref"]], axis=-1)  # [shot, state] = (I, Q)
if (any(values.size != len(sweep_values) * len(signs) or not np.all(np.isfinite(values))
        for values in (I, Q, I_sq, Q_sq, IQ))
        or references.shape != (n_avg, 3, 2) or not np.all(np.isfinite(references))):
    raise RuntimeError("Incomplete or invalid measurement data.")
# variances and covariance of the averages
var_I, var_Q, cov_IQ = (I_sq - I**2) / n_avg, (Q_sq - Q**2) / n_avg, (IQ - I * Q) / n_avg

# ---------------------------------------------------------------- p0, p1, p2
# The three reference centers form a triangle on the I-Q plane. An averaged point is
#     (I, Q) = p0 center_0 + p1 center_1 + p2 center_2,   with p0 + p1 + p2 = 1:
# three equations for p0, p1, p2. This is the p1 of the other scripts, with three states.
# Do not clip: clipping would bias the fit.
centers = references.mean(axis=0)  # [state] = (I, Q)
to_p = np.linalg.inv(np.vstack([centers.T, np.ones(3)]))
p = to_p @ np.array([I, Q, np.ones(len(I))])  # rows p0, p1, p2


def p_covariance(a, b):
    """Covariance of p_a and p_b (a = b: the variance)."""
    return (to_p[a, 0] * to_p[b, 0] * var_I + to_p[a, 1] * to_p[b, 1] * var_Q
            + (to_p[a, 0] * to_p[b, 1] + to_p[a, 1] * to_p[b, 0]) * cov_IQ)


dp = np.sqrt([p_covariance(k, k) for k in range(3)])

# error of each reference center, in p (shared by all points)
center_errors = [np.sqrt(np.max(np.diag(to_p[:, :2] @ np.cov(references[:, k].T) @ to_p[:, :2].T))
                         / n_avg) for k in range(3)]
# change of each reference from the first half of the run to the second, in errors
first, second = np.array_split(references, 2)
drift = (np.abs(second.mean(axis=0) - first.mean(axis=0))
         / np.sqrt(first.var(axis=0, ddof=1) / len(first)
                   + second.var(axis=0, ddof=1) / len(second)))
if drift.max() > 3:
    print("Warning: the references moved during the run, in errors:", drift.round(1).tolist())
# Width of each reference cloud. A cloud much wider than the others is two clouds: the signal
# of that state was jumping between two values.
widths = references.std(axis=0, ddof=1).max(axis=-1)
if widths.max() > 1.5 * widths.min():
    print(f"Warning: the signal of |{widths.argmax()}> was jumping between two values.")
if drift.max() > 3 or widths.max() > 1.5 * widths.min():
    print("  The data moved with it, so this averages out. Still, check the p-value of the fit.")

# ---------------------------------------------------------------- save
output_path = os.path.join(
    "data", f"mes_12_{experiment}_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv",
           np.column_stack([np.repeat(sweep_values, len(signs)), np.tile(signs, len(sweep_values)),
                            I, np.sqrt(var_I), Q, np.sqrt(var_Q), cov_IQ,
                            p[0], dp[0], p[1], dp[1], p[2], dp[2], p_covariance(1, 2)]),
           delimiter=",", comments="",
           header="x,sign,I,dI,Q,dQ,cov_IQ,p0,dp0,p1,dp1,p2,dp2,cov_p1p2",
           fmt=["%d", "%d"] + ["%.6e", "%.3e"] * 2 + ["%.3e"] + ["%.6e", "%.3e"] * 3 + ["%.3e"])
np.savetxt(output_path.replace("mes_", "refs_") + ".csv", references.reshape(-1, 6),
           delimiter=",", header="I_0,Q_0,I_1,Q_1,I_2,Q_2", comments="", fmt="%.6e")

measurement = {
    "qubit": qubit,
    "experiment": experiment,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "references": {
        "shots": n_avg,                     # of each state, one in every repetition
        "centers": centers,                 # [state] = [I, Q]
        "p_err_at_centers": center_errors,  # shared by all points
        "widths": widths,                   # [state]; should be about equal
        "drift_in_errors": drift,           # [state] = [I, Q], first half to second
    },
    "settings": {
        "f01_file": os.path.basename(f01_file), "f01_if_hz": f01_if,
        "tpi_file": os.path.basename(tpi_file),
        "pi_01_ns": 4 * pi_01_cycles, "pi_01_amp_scale": pi_01_scale,
        "f12_file": os.path.basename(f12_file), "f12_if_hz": f12_if,
        "tpi12_file": os.path.basename(tpi12_file), "t_pi12_ns": tpi12_result["t_pi_ns"],
        "drive_amp_scale": tpi12_result["settings"]["drive_amp_scale"],
        "pi_12_ns": 4 * pi_12_cycles, "pi_12_amp_scale": pi_12_scale,
        "sep3_file": os.path.basename(sep3_file), "readout_if_hz": readout_if,
        "offset_hz": detuning, "n_points": len(sweep_values), "n_avg": n_avg, "wait_ns": wait_ns,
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
# all points should lie inside the triangle of the three references
TRANSITION = r"$|1\rangle$–$|2\rangle$"
TITLES = {"T1": r"energy relaxation from $|2\rangle$", "Tr": f"Rabi decay ({TRANSITION})",
          "T2star": f"Ramsey fringes ({TRANSITION})", "T2echo": f"Hahn echo ({TRANSITION})",
          "fid": rf"repeated $\pi$ pulses ({TRANSITION})"}
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.errorbar(I * 1e6, Q * 1e6, xerr=np.sqrt(var_I) * 1e6, yerr=np.sqrt(var_Q) * 1e6, fmt=".",
            lw=0.7, color="0.5", label="Data")
for state, marker in enumerate("os^"):
    ax.plot(*centers[state] * 1e6, marker, color=f"C{state}", mec="k", ms=9,
            label=rf"Reference $|{state}\rangle$")
ax.set_xlabel("$I$ (µV)")
ax.set_ylabel("$Q$ (µV)")
ax.set_aspect("equal", adjustable="datalim")
ax.set_title(f"{qubit} {TITLES[experiment]} in the I-Q plane")
ax.legend()
fig.savefig(output_path + "_IQ.png")

print("saved", output_path + ".csv, .json, _IQ.png and the reference shots")
# the three reference centers must be clearly apart: at least 10 errors
if not max(center_errors) < 0.1:
    raise ValueError("The three reference centers are too close together. The data are saved, "
                     "but p0, p1 and p2 are not usable.")
plt.show()
