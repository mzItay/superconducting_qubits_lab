# Relaxation times of superconducting qubits and their implications for the limits of quantum computing

## Abstract

This repository holds the code and data of the paper, in which we measure one superconducting transmon
qubit (Q1) of the Qolab quantum processor at the Israeli Quantum Computing Center (IQCC) and ask how its
relaxation and coherence times limit quantum computation. The measurement scripts (`mes_*`), written in
Python and QUA, find the frequencies of the readout resonator and the qubit, calibrate the π pulse, and
measure the Rabi decay, T1, T2\* (Ramsey), T2 (Hahn echo) and the π-pulse fidelity; they then repeat this one
level higher, between |1⟩ and |2⟩. The fit scripts (`fit_*`) turn the saved data into figures and into
results with errors, and need no access to the processor. The folder `data/` holds one complete run of all
measurements, taken on 27 December 2026.

## File descriptions

In the file names, `<id>` stands for the qubit and the UTC start time, e.g. `q1_20261227-201013`. A fit has the
same `<id>` as its measurement. All outputs go to `data/`.

**Optional inputs** are typed after the script name, in the order shown and separated by spaces, e.g.
`mes_f01.py Q1 20e3 0.01`. The value in brackets is used if you leave one out. To give one, also give those before it.

### Measurement scripts

Each of these also needs **machine access**: `config_qolab.py`, a personal token in `Tokens.txt`, and a
connection to the IQCC cloud. All of them take their figure style from `lab.mplstyle`.

| File | Description | Inputs | Optional inputs (default) | Outputs |
|---|---|---|---|---|
| [mes_wide.py](mes_wide.py) | Sweeps the readout tone over all six resonators | machine access only | qubit (`Q1`) | `mes_wide_<id>` `.csv`, `.json`, `_raw.png` |
| [mes_fr.py](mes_fr.py) | Sweeps a weak readout tone closely around one resonator | machine access only | qubit (`Q1`), step in Hz (`50e3`) | `mes_fr_<id>` `.csv`, `.json`, `_raw.png` |
| [mes_f01.py](mes_f01.py) | Qubit spectroscopy: sweeps a weak drive around the qubit frequency f01 | `fit_fr` | qubit (`Q1`), step in Hz (`10e3`; halved within 1 MHz of the expected f01, doubled outside), drive amplitude (`0.005`), span in Hz (`4e6`) | `mes_f01_<id>` `.csv`, `.json`, `_IQ.png`; `refs_f01_<id>.csv` |
| [mes_Tpi.py](mes_Tpi.py) | Short Rabi oscillations: drive pulses up to 2 μs | `fit_fr`, `fit_f01` | qubit (`Q1`), drive amplitude (`0.5`) | `mes_Tpi_<id>` `.csv`, `.json`, `_IQ.png`; `refs_Tpi_<id>.csv` |
| [mes_Tr.py](mes_Tr.py) | Long Rabi oscillations: drive pulses up to 50 μs | `fit_fr`, `fit_f01`, `fit_Tpi` | qubit (`Q1`), longest pulse in μs (`50`) | `mes_Tr_<id>` `.csv`, `.json`, `_IQ.png`; `refs_Tr_<id>.csv` |
| [mes_sep.py](mes_sep.py) | Single-shot readout: 10000 shots at rest and 10000 after a π pulse | `fit_fr`, `fit_f01`, `fit_Tpi` | qubit (`Q1`), pause between shots in μs (`800`) | `mes_sep_<id>` `.csv`, `.json`, `_IQ.png` |
| [mes_fid.py](mes_fid.py) | Plays 0 to 200 π pulses in a row | `fit_fr`, `fit_f01`, `fit_Tpi` | qubit (`Q1`), shots per N (`1000`), largest N (`200`) | `mes_fid_<id>` `.csv`, `.json`, `_IQ.png`; `refs_fid_<id>.csv` |
| [mes_T1.py](mes_T1.py) | Energy relaxation: π pulse, delay, readout | `fit_fr`, `fit_f01`, `fit_Tpi` | qubit (`Q1`), longest delay in μs (`450`) | `mes_T1_<id>` `.csv`, `.json`, `_IQ.png`; `refs_T1_<id>.csv` |
| [mes_T2star.py](mes_T2star.py) | Ramsey: two π/2 pulses with a delay between them, drive detuned from f01 | `fit_fr`, `fit_f01`, `fit_Tpi` | qubit (`Q1`), longest delay in μs (`75`), detuning in Hz (`100e3`) | `mes_T2star_<id>` `.csv`, `.json`, `_IQ.png`; `refs_T2star_<id>.csv` |
| [mes_T2echo.py](mes_T2echo.py) | Hahn echo: like Ramsey, with a π pulse in the middle of the delay | `fit_fr`, `fit_f01`, `fit_Tpi` | qubit (`Q1`), longest delay in μs (`150`) | `mes_T2echo_<id>` `.csv`, `.json`, `_IQ.png`; `refs_T2echo_<id>.csv` |
| [mes_f12.py](mes_f12.py) | Spectroscopy of the \|1⟩–\|2⟩ transition, frequency f12 | `fit_fr`, `fit_f01`, `fit_Tpi` | qubit (`Q1`), step in Hz (`20e3`), span in Hz (`4e6`) | `mes_f12_<id>` `.csv`, `.json`, `_IQ.png`; `refs_f12_<id>.csv` |
| [mes_Tpi12.py](mes_Tpi12.py) | Short Rabi oscillations between \|1⟩ and \|2⟩ | `fit_fr`, `fit_f01`, `fit_Tpi`, `fit_f12` | qubit (`Q1`), drive amplitude (that of `mes_Tpi.py` / √2) | `mes_Tpi12_<id>` `.csv`, `.json`, `_IQ.png` |
| [mes_sep3.py](mes_sep3.py) | Single-shot readout of \|0⟩, \|1⟩ and \|2⟩ at 21 readout frequencies | `fit_fr`, `fit_f01`, `fit_Tpi`, `fit_f12`, `fit_Tpi12` | qubit (`Q1`) | `mes_sep3_<id>` `.csv`, `.json`, `_IQ.png`; `shots_sep3_<id>.csv` |
| [mes_12.py](mes_12.py) | Repeats one experiment between \|1⟩ and \|2⟩ | the experiment, typed last: `T1`, `Tr`, `T2star`, `T2echo` or `fid`; `fit_f01`, `fit_Tpi`, `fit_f12`, `fit_Tpi12`, `fit_sep3` | qubit (`Q1`), typed before the experiment | `mes_12_<experiment>_<id>` `.csv`, `.json`, `_IQ.png`; `refs_12_<experiment>_<id>.csv` |

`fit_fr` in the Inputs column means the newest `data/fit_fr_<id>.json` of the same qubit, and so on. The qubit is `Q1` to
`Q6`. Drive amplitudes are fractions of the config's `saturation` pulse.

### Fit scripts

Each reads the `.csv` and `.json` file of one measurement, and `lab.mplstyle`. Each saves
`fit_<step>_<id>.json` (results with errors, p-value, raw fit), `fit_<step>_<id>.png` (data with the fit) and
`fit_<step>_<id>_residuals.png` ((data - fit) / error). The three without a curve fit save the files named in their row.

All have one optional input, the path of the measurement's `.csv` file, e.g.
`fit_T1.py data/mes_T1_q1_20261227-202115.csv`. The default is the newest one of its kind in `data/`.

| File | Description | Inputs | Optional inputs (default) | Outputs |
|---|---|---|---|---|
| [fit_wide.py](fit_wide.py) | Finds the six resonator dips and marks the chosen qubit's; no curve fit | `mes_wide_<id>` | path (newest `mes_wide_*.csv`) | `fit_wide_<id>` `.json`, `.png`: frequency of each dip |
| [fit_fr.py](fit_fr.py) | Lorentzian fit of the resonator dip | `mes_fr_<id>` | path (newest `mes_fr_*.csv`) | `fit_fr_<id>`: resonator frequency f_r |
| [fit_f01.py](fit_f01.py) | Lorentzian fit of the qubit peak | `mes_f01_<id>` | path (newest `mes_f01_*.csv`) | `fit_f01_<id>`: f01 |
| [fit_Tpi.py](fit_Tpi.py) | Fit of the short Rabi oscillations | `mes_Tpi_<id>` | path (newest `mes_Tpi_*.csv`) | `fit_Tpi_<id>`: π-pulse length T_pi, Rabi frequency |
| [fit_Tr.py](fit_Tr.py) | Decaying cosine fit of the long Rabi oscillations | `mes_Tr_<id>` | path (newest `mes_Tr_*.csv`) | `fit_Tr_<id>`: Rabi decay time T_R |
| [fit_sep.py](fit_sep.py) | Finds the best threshold between the two states; no curve fit | `mes_sep_<id>` | path (newest `mes_sep_*.csv`) | `fit_sep_<id>` `.json`, `_IQ.png`, `_hist.png`: how often one shot gives the right state |
| [fit_fid.py](fit_fid.py) | Fit of the population after N π pulses | `mes_fid_<id>` | path (newest `mes_fid_*.csv`) | `fit_fid_<id>`: error and fidelity of one π pulse |
| [fit_T1.py](fit_T1.py) | Exponential fit | `mes_T1_<id>` | path (newest `mes_T1_*.csv`) | `fit_T1_<id>`: T1 |
| [fit_T2star.py](fit_T2star.py) | Fit of the Ramsey fringes with one frequency, or two if one does not fit | `mes_T2star_<id>` | path (newest `mes_T2star_*.csv`) | `fit_T2star_<id>`: T2\*, fringe frequency; also `_frequencies.png`, the spectrum of the fringes |
| [fit_T2echo.py](fit_T2echo.py) | Exponential fit | `mes_T2echo_<id>` | path (newest `mes_T2echo_*.csv`) | `fit_T2echo_<id>`: T2 |
| [fit_f12.py](fit_f12.py) | Lorentzian fit of the \|1⟩–\|2⟩ peak | `mes_f12_<id>` | path (newest `mes_f12_*.csv`) | `fit_f12_<id>`: f12, anharmonicity f12 - f01 |
| [fit_Tpi12.py](fit_Tpi12.py) | Fit of the short \|1⟩–\|2⟩ Rabi oscillations | `mes_Tpi12_<id>` | path (newest `mes_Tpi12_*.csv`) | `fit_Tpi12_<id>`: π-pulse length T_pi12 |
| [fit_sep3.py](fit_sep3.py) | Finds the readout frequency at which the three states differ most; no curve fit | `mes_sep3_<id>`, `shots_sep3_<id>.csv` | path (newest `mes_sep3_*.csv`) | `fit_sep3_<id>` `.json`, `_IQ.png`, `_scan.png`: this frequency, and how often one shot gives the right state |
| [fit_12.py](fit_12.py) | Fits any of the five `mes_12.py` experiments | `mes_12_<experiment>_<id>` | path (newest `mes_12_*.csv`) | `fit_12_<experiment>_<id>`: lifetimes, T_R, T2\*, T2 or fidelity; for `T2star` also `_frequencies.png` |

### Automation scripts

| File | Description | Inputs | Optional inputs (default) | Outputs |
|---|---|---|---|---|
| [run_cal.py](run_cal.py) | Calibration: measures and fits f_r, f01 and T_pi. Stops if a result is clearly wrong | machine access, the scripts above | qubit (`Q1`), [step names](#measuring-again) (`fr f01 Tpi`) | all files of these steps, and the summary `cal_<id>.json` |
| [run_lab.py](run_lab.py) | Everything: all measurements and fits above, in order | machine access, `run_cal.py`, the scripts above | qubit (`Q1`), [step names](#measuring-again) (all) | all files of all steps, and the summary `lab_<id>.json` |

### Data files

`data/` holds the run of 27 December 2026, 20:07 UTC, on Q1: 124 files, 8 MB.

| File | Description | Made by | Used by |
|---|---|---|---|
| `mes_<step>_<id>.csv` | Averaged data with errors; for `sep` every single shot, for `sep3` the center and width of each state's cloud | `mes_*` | `fit_*` |
| `mes_<step>_<id>.json` | Settings of the measurement and the calibration it used | `mes_*` | `fit_*` |
| `mes_<step>_<id>_IQ.png`, `_raw.png` | Quick look at the raw data | `mes_*` | - |
| `refs_<step>_<id>.csv` | Every reference shot, in order (see [How populations are measured](#how-populations-are-measured)) | `mes_*` | - |
| `shots_sep3_<id>.csv` | Single shots of the three states. This run holds those at the chosen readout frequency; a new run saves all 21 frequencies | `mes_sep3.py` | `fit_sep3.py` |
| `fit_<step>_<id>.json` | Results with errors, p-value and raw fit | `fit_*` | later measurements |
| `fit_<step>_<id>.png`, `_residuals.png`, `_frequencies.png`, `_IQ.png`, `_hist.png`, `_scan.png` | Figures | `fit_*` | paper |
| `lab_<id>.json` | All results of the run in one list | `run_lab.py` | - |

### Other files

| File | Description |
|---|---|
| [config_qolab.py](config_qolab.py) | Settings of the processor's control electronics: Qolab's own calibration of 23 December 2026. Input of every measurement |
| [lab.mplstyle](lab.mplstyle) | Colors, fonts and sizes of all figures. Input of every script that draws |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [.python-version](.python-version) | Python version and packages. Input of `uv sync` |
| [src/my_iqcc_project/\_\_init\_\_.py](src/my_iqcc_project/__init__.py) | Placeholder package that `uv sync` needs; not used by the scripts |
| [.gitignore](.gitignore) | Files that git leaves out: the token, the Python environment, temporary files |

Not in the repository: `Tokens.txt` (personal access tokens, never to be shared).

## Reproducing the figures

No access to the processor is needed for this.

1. Install [uv](https://docs.astral.sh/uv/), open a terminal in this folder, and install the packages:

   ```powershell
   uv sync
   ```

   Without uv, Python with `numpy`, `scipy` and `matplotlib` is enough for the fits.

2. Run the fit of the figure you want, for example T1:

   ```powershell
   .\.venv\Scripts\python.exe fit_T1.py
   ```

   On macOS and Linux, write `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`. The script prints the results, saves
   the figures in `data/`, and shows them; close the windows to end it.

| Figure in the paper | Content | Command (after `python.exe`) | File in `data/` |
|---|---|---|---|
| 3 | Wide readout sweep | `fit_wide.py` | `fit_wide_q1_20261227-200746.png` |
| 4 | Resonator dip | `fit_fr.py` | `fit_fr_q1_20261227-201013.png` |
| 5 | Qubit spectroscopy | `fit_f01.py` | `fit_f01_q1_20261227-201106.png` |
| 6 | Rabi oscillations | `fit_Tpi.py` | `fit_Tpi_q1_20261227-201343.png` |
| 7 | Rabi decay | `fit_Tr.py` | `fit_Tr_q1_20261227-201442.png` |
| 8(a), 8(b) | Two-state readout: I-Q plane and histogram | `fit_sep.py` | `fit_sep_q1_20261227-201917_IQ.png`, `_hist.png` |
| 9 | π-pulse fidelity | `fit_fid.py` | `fit_fid_q1_20261227-201941.png` |
| 10 | Energy relaxation, T1 | `fit_T1.py` | `fit_T1_q1_20261227-202115.png` |
| 11(a) | Ramsey fringes, T2\* | `fit_T2star.py` | `fit_T2star_q1_20261227-202220.png` |
| 11(b) | Spectrum of the Ramsey fringes | `fit_T2star.py` | `fit_T2star_q1_20261227-202220_frequencies.png` |
| 12 | Hahn echo, T2 | `fit_T2echo.py` | `fit_T2echo_q1_20261227-202507.png` |
| - | \|1⟩–\|2⟩ spectroscopy | `fit_f12.py` | `fit_f12_q1_20261227-202637.png` |
| 13 | \|1⟩–\|2⟩ Rabi oscillations | `fit_Tpi12.py` | `fit_Tpi12_q1_20261227-202728.png` |
| - | Three-state readout: I-Q plane and choice of the frequency | `fit_sep3.py` | `fit_sep3_q1_20261227-202917_IQ.png`, `_scan.png` |
| - | Relaxation from \|2⟩ | `fit_12.py data/mes_12_T1_q1_20261227-203040.csv` | `fit_12_T1_q1_20261227-203040.png` |
| 14 | \|1⟩–\|2⟩ Rabi decay | `fit_12.py data/mes_12_Tr_q1_20261227-203129.csv` | `fit_12_Tr_q1_20261227-203129.png` |
| - | \|1⟩–\|2⟩ Ramsey fringes and their spectrum | `fit_12.py data/mes_12_T2star_q1_20261227-203432.csv` | `fit_12_T2star_q1_20261227-203432.png`, `_frequencies.png` |
| 15 | \|1⟩–\|2⟩ Hahn echo | `fit_12.py data/mes_12_T2echo_q1_20261227-203721.csv` | `fit_12_T2echo_q1_20261227-203721.png` |
| - | \|1⟩–\|2⟩ π-pulse fidelity | `fit_12.py data/mes_12_fid_q1_20261227-203827.csv` | `fit_12_fid_q1_20261227-203827.png` |

Figures 1 and 2 are diagrams of the setup, drawn in the paper itself. The fitted numbers in the tables and the text come
from the `fit_*.json` files, and the settings in Table I from the `mes_*.json` files. Other numbers are calculated from
these and are not saved in a file: the durations and ratios for Shor's algorithm, the pure-dephasing times, the losses per
π pulse expected from the decay times, the expected width of the f01 peak, the frequency splits and the faster
\|1⟩–\|2⟩ drive expected from the transmon Hamiltonian, and the decay of the long \|1⟩–\|2⟩ Rabi oscillations relative
to the population in \|1⟩ and \|2⟩.

Without a file name, a fit takes the newest measurement of its kind in `data/`. To redraw the figures of this run
after measuring again, name the file as for `fit_12.py`.

## Measuring again

This needs an IQCC account with access to qolab. Save your token in a file `Tokens.txt` in this folder:

```text
"qolab": "<your token>"
```

```powershell
.\.venv\Scripts\python.exe run_lab.py Q1
```

runs everything in 30 to 40 minutes; `run_cal.py Q1` runs only the calibration, in about 4 minutes. To run
single steps, name them after the qubit, e.g. `run_lab.py Q1 T1 T2echo`. You can also run the scripts one by one.
Then run each fit before the next measurement, in this order:

| Step name | Scripts | Time |
|---|---|---|
| `wide` | `mes_wide.py`, `fit_wide.py` | 15 s |
| `fr` | `mes_fr.py`, `fit_fr.py` | 10 s |
| `f01` | `mes_f01.py`, `fit_f01.py` | 2 min |
| `Tpi` | `mes_Tpi.py`, `fit_Tpi.py` | 1 min |
| `Tr` | `mes_Tr.py`, `fit_Tr.py` | 4.5 min |
| `sep` | `mes_sep.py`, `fit_sep.py` | 20 s |
| `fid` | `mes_fid.py`, `fit_fid.py` | 1.5 min |
| `T1` | `mes_T1.py`, `fit_T1.py` | 1 min |
| `T2star` | `mes_T2star.py`, `fit_T2star.py` | 3 min |
| `T2echo` | `mes_T2echo.py`, `fit_T2echo.py` | 1.5 min |
| `f12` | `mes_f12.py`, `fit_f12.py` | 1 min |
| `Tpi12` | `mes_Tpi12.py`, `fit_Tpi12.py` | 2 min |
| `sep3` | `mes_sep3.py`, `fit_sep3.py` | 1.5 min |
| `12_T1`, `12_Tr`, `12_T2star`, `12_T2echo`, `12_fid` | `mes_12.py` with that experiment, `fit_12.py` | 1 to 3 min each |

- **Look at every figure.** A fit can report good numbers on pure noise, and the next step uses them.
- **No f_r dip?** `mes_fr.py` sweeps only ±3 MHz around the config's f_r, and the resonator may lie outside. Run the
  wide sweep, `mes_wide.py Q1` and then `fit_wide.py`, and look for the dip in the figure. Do not rely on the
  printed frequency: it is the lowest point within the same ±3 MHz. Then adjust f_r manually: read the dip's
  frequency off the figure, enter it in `config_qolab.py` as the `intermediate_frequency` of `Q1.resonator`
  (in Hz, e.g. `-233.8e6` for -233.8 MHz), and run `mes_fr.py` again.
- **No f01 peak?** The scan is centered on the config's f01, and the qubit may have moved out of it. Search with a
  stronger drive over a wider range: `mes_f01.py Q1 100e3 0.05 10e6`. Then correct f01 in `config_qolab.py`
  and measure again with the defaults, because a strong drive distorts the peak.

## Reading the results

**Frequencies** are intermediate frequencies (IF). Real frequency = LO + IF, with LO = 6.15 GHz for the readout and
5.2 GHz for the drive.

**Fit quality** is in the `fit_*.json` of every curve fit: a good fit has `chi2_red` near 1 and `p_value` above about 0.05. For
the resonator the p-value is near 0, because the dip is not exactly a Lorentzian. In the run in `data/`, three fits on the
\|1⟩–\|2⟩ transition are also below 0.05: the lifetime of \|2⟩ (0.0056), the Ramsey fringes (0.026) and the long Rabi
oscillations (0.042). Errors are one standard error (1σ).

### How populations are measured

p1 is the chance that the qubit is in |1⟩. Single shots are not sorted with a threshold, because the two clouds on the
I-Q plane overlap. Instead, every repetition of a sweep starts with two reference shots, one at rest and one after a
π pulse. Their averages S_rest and S_pi mark p1 = 0 and p1 = 1, and every averaged point S lies between them:

**p1 = (S - S_rest) / (S_pi - S_rest)**, projected on the line joining the two references.

If the signal drifts during a measurement, the references drift with the data and p1 stays right. Noise can give values slightly
below 0 or above 1; they are kept, because cutting them off would bias the fits. `mes_f01.py` and
`mes_Tpi.py` run before the π pulse is known, so they use only the shot at rest. Their signal is the distance from it, in μV.

`mes_12.py` uses three references, one for each state. Every averaged point is a mix of them, which gives all three
populations:

**S = p0 S_0 + p1 S_1 + p2 S_2**, with p0 + p1 + p2 = 1.

### Limits of the data

- **The errors are fit errors only.** They do not include slow changes of the qubit between measurements, such as a drift
  of f01.
- **Two frequencies.** The Ramsey fringes show a second, weaker value of f01, 30 kHz below the main one. The f01 that
  `fit_T2star.py` reports is the weighted average of the two.
- **f_r depends on the readout power.** It was measured at 10% of the normal readout amplitude, because a stronger tone
  shifts the resonance. The width of the dip comes mostly from the short readout pulse, not from the resonator.
