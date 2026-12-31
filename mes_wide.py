r"""Measure all six readout resonators on the qolab machine: a wide frequency sweep.

Sends a readout tone down the line that all six resonators share and sweeps it over their
whole band, in intermediate frequency (IF; real frequency = LO + IF, LO = 6.15 GHz). Every
resonator shows up as a narrow dip. fit_wide.py then finds the dips and marks the one of the
chosen qubit; mes_fr.py measures it closely.

The broad dip around IF = 0 comes from the electronics (the tone sits on the LO); it
is not a resonator.

Output, in the folder data/:
    mes_wide_q1_<time>.csv      columns if_Hz, I, dI, Q, dQ
    mes_wide_q1_<time>.json     settings of the run
    mes_wide_q1_<time>_raw.png  |I+iQ|^2 vs IF, for a quick look

Run from this folder (~15 s on the machine):
    .\.venv\Scripts\python.exe mes_wide.py
    .\.venv\Scripts\python.exe mes_wide.py Q1
Optional input:
    qubit  Q1 ... Q6, default Q1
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
resonator = f"{qubit}.resonator"  # its readout pulse is used for the whole band

if_start, if_stop = -240_000_000, 260_000_000  # [Hz], covers all six resonators
step = 100_000  # 100 kHz: about 5 points across a dip
readout_ifs = np.arange(if_start, if_stop + 1, step)
n_points = len(readout_ifs)

n_avg = 200       # repeat the whole sweep this many times and average
wait_ns = 10_000  # pause between measurements so the resonators empty

# QUA durations are in clock cycles of 4 ns
if wait_ns < 16 or wait_ns % 4 != 0:
    raise ValueError("wait_ns must be at least 16 ns and a multiple of 4 ns.")

# ---------------------------------------------------------------- QUA program
# same as in mes_fr.py, over a wider range
with program() as qua_program:
    n = declare(int)
    f = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    I_stream = declare_output_stream()
    Q_stream = declare_output_stream()

    with for_(n, 0, n < n_avg, n + 1):           # outer loop: repetitions
        with for_(*from_array(f, readout_ifs)):  # inner loop: frequencies
            update_frequency(resonator, f)
            measure("readout", resonator,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            save(I, I_stream)
            save(Q, Q_stream)
            wait(wait_ns // 4, resonator)  # clock cycles of 4 ns

    with stream_processing():
        # averages of I, Q, I^2, Q^2 at each frequency (explained in mes_fr.py)
        I_stream.buffer(n_points).average().save("I")
        Q_stream.buffer(n_points).average().save("Q")
        (I_stream * I_stream).buffer(n_points).average().save("I_sq")
        (Q_stream * Q_stream).buffer(n_points).average().save("Q_sq")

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
    std = np.sqrt(np.array(result[label + "_sq"]) - mean**2)
    return mean, std / np.sqrt(n_avg)


# from here on I and Q are the averages, no longer the QUA variables
I, dI = mean_and_error("I")
Q, dQ = mean_and_error("Q")

if any(x.size != n_points or not np.all(np.isfinite(x)) for x in (I, dI, Q, dQ)):
    raise RuntimeError("Incomplete or invalid measurement data.")

# ---------------------------------------------------------------- save
os.makedirs("data", exist_ok=True)
output_path = os.path.join("data", f"mes_wide_{qubit.lower()}_{start_time:%Y%m%d-%H%M%S}")
np.savetxt(output_path + ".csv", np.column_stack([readout_ifs, I, dI, Q, dQ]),
           delimiter=",", header="if_Hz,I,dI,Q,dQ", comments="",
           fmt=["%.0f", "%.6e", "%.3e", "%.6e", "%.3e"])

measurement = {
    "qubit": qubit,
    "utc_start": start_time.isoformat(),
    "utc_end": end_time.isoformat(),
    "csv": os.path.basename(output_path + ".csv"),
    # readout IF of every qubit in the config: tells which dip is which
    "config_ifs_hz": {name: config["elements"][f"{name}.resonator"]["intermediate_frequency"]
                      for name in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")},
    "settings": {
        "step_hz": step, "n_points": n_points, "n_avg": n_avg, "wait_ns": wait_ns,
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
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(readout_ifs / 1e6, (I**2 + Q**2) * 1e6, lw=0.7)
ax.set_xlabel("Readout intermediate frequency (MHz)")
ax.set_ylabel("$|I + iQ|^2$ (mV$^2$)")
ax.set_title("Wide readout sweep over the six resonators")
fig.savefig(output_path + "_raw.png")

print("saved", output_path + ".csv, .json, _raw.png")
plt.show()
