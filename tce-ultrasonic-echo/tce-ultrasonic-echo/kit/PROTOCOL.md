# Recording protocol (new data for R2.1, R2.3, R2.4, R2.6, AE-3)
1. Materials: >=6, each with >=2 physically distinct specimens (same material, different piece/batch). Group = specimen.
2. Sessions: >=3 sessions on different days/temperatures; log temperature (C), gain setting, coupling, distance.
3. Pulses: >=20 per condition; record raw ADC trace, same sampling rate throughout, direct burst and first echo both in record, no clipping of the direct burst (check max|x| < 95% full scale).
4. Save each trace as a 1-D .npy; fill manifest.csv (see manifest_example.csv). group = specimen id (specimen-grouped test) ; run once more with group = session id (session-grouped test).
5. Do NOT tune anything on these data. Freeze config.json (hash it in PREREGISTRATION.md) BEFORE the first run.
6. Run:  python3 frozen_eval.py manifest.csv config.json --out results_specimen
          (edit manifest group column -> session) python3 frozen_eval.py manifest.csv config.json --out results_session
7. Embedded cost (R2.2): time the feature extraction on the target MCU/SBC and report ms and RAM; the script's operation counts are in the letter's cost table.
8. Report all outputs unchanged, including those where TCE does not win.
