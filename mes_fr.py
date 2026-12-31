r"""Measure one readout resonator on the qolab machine: narrow frequency sweep.

New to QUA? Start here: this is the simplest measurement.

Sweeps the readout tone +-3 MHz around the config's value, in intermediate frequency (IF;
real frequency = LO + IF, LO = 6.15 GHz), and averages I and Q at each frequency. Near the
resonance the signal dips. The tone is weak, 10% of the normal readout: a strong one moves
the resonance and distorts the dip. fit_fr.py then finds the resonance frequency f_r.

Output, in the folder data/ (name = qubit + UTC time of the run):
    mes_fr_q1_<time>.csv      columns if_Hz, I, dI, Q, dQ, cov_IQ
    mes_fr_q1_<time>.json     settings of the run
    mes_fr_q1_<time>_raw.png  |I+iQ|^2 vs IF, for a quick look

Run from this folder (~10 s):
    .\.venv\Scripts\python.exe mes_fr.py
    .\.venv\Scripts\python.exe mes_fr.py Q1 5e3
Optional inputs, in this order:
    qubit  Q1 ... Q6, default Q1
    step   between frequencies in Hz, default 50e3
"""
import datetime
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
resonator = f"{qubit}.resonator"

# readout IF of this resonator in the config
config_if = int(config["elements"][resonator]["intermediate_frequency"])

span = 6e6  # sweep +-3 MHz around the config IF
step = float(sys.argv[2]) if len(sys.argv) > 2 else 50e3  # step between points [Hz]; default 50 kHz
readout_ifs = np.arange(config_if - span / 2, config_if + span / 2 + 1, step).astype(int)
n_points = len(readout_ifs)
if n_points < 10:
    raise ValueError("Use at least 10 frequencies for the fit.")

n_avg = 5000         # sweep repetitions, samples averaged per frequency
wait_ns = 10_000     # pause between measurements so the resonator empties
readout_scale = 0.1  # amplitude of the tone, as a fraction of the config's readout

# the config holds a "readout" pulse for each qubit
readout_pulse = config["pulses"][config["elements"][resonator]["operations"]["readout"]]
readout_amp = config["waveforms"][readout_pulse["waveforms"]["I"]]["sample"]

# QUA durations are in clock cycles of 4 ns
if wait_ns < 16 or wait_ns % 4 != 0:
    raise ValueError("wait_ns must be at least 16 ns and a multiple of 4 ns.")

# ---------------------------------------------------------------- QUA program
with program() as qua_program:
    n = declare(int)
    f = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    I_stream = declare_output_stream()
    Q_stream = declare_output_stream()

    with for_(n, 0, n < n_avg, n + 1):  # outer loop: repetitions
        # from_array makes a QUA loop from an evenly spaced numpy array
        with for_(*from_array(f, readout_ifs)):  # inner loop: frequencies
            update_frequency(resonator, f)
            measure("readout" * amp(readout_scale), resonator,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            save(I, I_stream)
            save(Q, Q_stream)
            wait(wait_ns // 4, resonator)  # wait() counts clock cycles of 4 ns

    with stream_processing():
        # What happens to the streams on their way to the PC. The numbers arrive in the
        # order they were saved: all frequencies, then all frequencies again, ...
        #   buffer(n_points): cut the stream into rows, one row per sweep
        #   average():        average the rows, so one value per frequency is left
        #   save("I"):        the name under which Python finds it in the results
        # <I^2>, <Q^2> and <I Q> are only needed for the error bars.
        I_stream.buffer(n_points).average().save("I")
        Q_stream.buffer(n_points).average().save("Q")
        (I_stream * I_stream).buffer(n_points).average().save("I_sq")
        (Q_stream * Q_stream).buffer(n_points).average().save("Q_sq")
        (I_stream * Q_stream).buffer(n_points).average().save("IQ")

# ---------------------------------------------------------------- run
token = json.loads("{" + open("Tokens.txt").read() + "}")["qolab"]
qc = IQCC_Cloud(quantum_computer_backend="qolab", api_token=token)
start_time = datetime.datetime.now(datetime.timezone.utc)
# expected run time; qolab stops a job after 60 s unless given a longer limit
overhead_ns = 3000  # rough time of the readout in each shot
run_time_s = n_avg * n_points * (wait_ns + overhead_ns) / 1e9
print(f"{n_points} frequencies x {n_avg} shots, about {run_time_s:.0f} s")
job = qc.execute(qua_program, config, options={"timeout": int(1.5 * run_time_s + 60)})
end_time = datetime.datetime.now(datetime.timezone.utc)
result = job.get("result") or {}
if not result:
    print(job.get("stderr"))
    print(job.get("stdout"))
    raise RuntimeError("No measurement results returned. Check the logs.")


def mean_and_error(label):
    """Mean and standard error, from the averages of the signal and of its square."""
    mean = np.array(result[label])
    std = np.sqrt(np.array(result[label + "_sq"]) - mean**2)  # std^2 = <I^2> - <I>^2
    return mean, std / np.sqrt(n_avg)


# from here on I and Q are the averages, no longer the QUA variables
I, dI = mean_and_error("I")
Q, dQ = mean_and_error("Q")
# I and Q scatter together: errors of quantities that mix them need the covariance
cov_IQ = (np.array(result["IQ"]) - I * Q) / n_avg

if any(x.size != n_points or not np.all(np.isfinite(x)) for x in (I, Q, dI, dQ, cov_IQ)):
    raise RuntimeError("Incomplete or invalid measurement data.")

# ---------------------------------------------------------------- save
os.makedirs("data", exist_ok=True)
output_path = os.path.join("data", f"mes_fr_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv", np.column_stack([readout_ifs, I, dI, Q, dQ, cov_IQ]),
           delimiter=",", header="if_Hz,I,dI,Q,dQ,cov_IQ", comments="",
           fmt=["%.0f", "%.6e", "%.3e", "%.6e", "%.3e", "%.3e"])

measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    "if_cal_hz": config_if,  # readout IF of the config
    "settings": {
        "span_hz": span, "step_hz": step, "n_points": n_points, "n_avg": n_avg,
        "wait_ns": wait_ns,
        "readout_amp": readout_scale * readout_amp, "readout_scale": readout_scale,
        "readout_ns": readout_pulse["length"],
        "lo_hz": config["controllers"]["con1"]["fems"][1]["analog_outputs"][1]
                       ["upconverter_frequency"],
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
power = I**2 + Q**2
dpower = 2 * np.sqrt((I * dI)**2 + (Q * dQ)**2 + 2 * I * Q * cov_IQ)
fig, ax = plt.subplots()
data = ax.errorbar(readout_ifs / 1e6, power * 1e12, yerr=dpower * 1e12, fmt="o", label="Data")
line = ax.axvline(config_if / 1e6, color="0.4", lw=1, ls=":", label="Value in the config")
ax.set_xlabel("Readout intermediate frequency (MHz)")
ax.set_ylabel("$|I + iQ|^2$ (µV$^2$)")
ax.set_title(f"{qubit} resonator spectroscopy: dip in the readout signal")
ax.legend(handles=[data, line])
fig.savefig(output_path + "_raw.png")

print("saved", output_path + ".csv, .json, _raw.png")
plt.show()
