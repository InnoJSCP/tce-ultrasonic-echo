# TCE: time-of-flight-referenced complex-envelope classification of pulse-echo ultrasonic echoes

Code and result files for "Time-of-Flight-Referenced Complex-Envelope Classification of Pulse-Echo Ultrasonic Signals: Grouped Evaluation and Injected-Delay Tests on Recorded Hardware Echoes" (D. Dutta, IEEE Sensors Letters submission).

## Data (not redistributed)
U2R dataset, Kono et al., ICASSP 2024, doi 10.1109/ICASSP48485.2024.10447761, https://github.com/Nyamotaro/U2R (commit 75948871686c), CC BY-SA 4.0. Clone it and set the environment variable `U2R_DIR` to its `dataset/` folder (with a trailing slash).

## Confirmatory and exploratory analyses
- Confirmatory: designs frozen on the 50 and 60 kHz recordings and run once on 70 and 80 kHz: `final.py` (TCE, baselines, hybrid, deep CNN), `devD.py` and `final3.py` (TCE-D, per-echo jitter).
- Exploratory (examined after the withheld results were seen): `final2.py`, `conv.py`, `rev.py`, `rev_explore.py`, `rev3.py` to `rev7.py` (amplitude-referenced input, self-phase variant, ablations, gain scaling, fractional shifts, wider differential-delay range, 512-point carrier estimate, fold-level statistics), `rev_u2r.py` (re-implemented original U2R pipeline).

## Run order
1. `code/extract.py` -> `u2r_pulses.npz` (2160 pulses x 1375 samples with metadata); copy it and `code/load.py` next to the other scripts.
2. `feats.py`, `dev.py`, `dev2.py`, `dev3.py`, `dev4.py`: development analyses on 50 and 60 kHz.
3. `bench.py`: preliminary all-carrier benchmark.
4. `final.py` -> `final_res.json`: locked evaluation on 70 and 80 kHz.
5. `stats.py`: aggregate tables and paired Wilcoxon tests.
6. `devD.py`, `final3.py`: TCE-D development and locked evaluation.
7. `final2.py`, `conv.py`, `rev.py`, `rev3.py`-`rev7.py`, `rev_u2r.py`: exploratory analyses (`rev.py` is imported by `rev3.py` to `rev7.py`; run them in the same folder as `final_res.json` and `final3_res.json`).

`results/final_run1_BUGGED.*` is the first execution of the locked evaluation (onset-detector fault, superseded; described in the letter). Neural-network results vary by about 1 point between runs.

## Measuring your own sensor
`kit/` holds `frozen_eval.py`, its configuration and the protocol for running the frozen pipeline on new recordings.

## Citation and licence
Code: MIT (see LICENSE). The U2R data keep their own licence.
