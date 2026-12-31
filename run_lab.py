r"""Run the whole lab on one qubit: a wide sweep, calibration, then all measurements.

    wide            all six resonators in one sweep
    fr, f01, Tpi    calibration (as in run_cal.py)
    Tr              Rabi decay time
    sep             separation of the two states
    fid             fidelity of the pi pulse
    T1, T2star, T2echo    relaxation, dephasing and coherence times
    f12, Tpi12, sep3    the next level, |2>: frequency, pi pulse, three-state readout
    12_T1, 12_Tr, 12_T2star, 12_T2echo, 12_fid    the same measurements for 1 -> 2

    .\.venv\Scripts\python.exe run_lab.py                 everything on Q1 (default), ~30 min
    .\.venv\Scripts\python.exe run_lab.py Q2              another qubit, Q1 ... Q6
    .\.venv\Scripts\python.exe run_lab.py Q1 T1 T2echo    only these steps, once each

The steps, the stop checks and the summary are in run_cal.py. The summary is saved as
data/lab_q1_<time>.json.
"""
from run_cal import STEPS, run_steps

run_steps(list(STEPS), "lab")
