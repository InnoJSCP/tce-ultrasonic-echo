Own_Sensor_Kit_v2: frozen evaluation of TCE / TCE-amp / TCE-D / raw baselines on new recordings.
Files: frozen_eval.py, config.json, manifest_example.csv, PROTOCOL.md, PREREGISTRATION.md.
Self-test on the public U2R data reproduces the letter (python3 frozen_eval.py --selftest_u2r u2r_pulses.npz).
Outputs: results.json and results_table.tex (insert in the letter / response).
Requires numpy, scipy, scikit-learn.
