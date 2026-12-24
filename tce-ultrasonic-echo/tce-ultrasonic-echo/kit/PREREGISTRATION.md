# Pre-registration (fill and timestamp before first run)
- Date / SHA-256 of config.json and frozen_eval.py: ______
- Primary endpoint: mean accuracy of TCE vs ToF-aligned raw SVM, specimen-held-out, with bootstrap 95% interval over held-out groups.
- Secondary: TCE-amp, TCE-D, trigger raw SVM; gain test (config gains); rigid and differential delay (3.2 us) and half-sample jitter; session-held-out.
- Statistics: exact Wilcoxon over folds (descriptive), no re-tuning, no excluded pulses (failed onset detection counts as an error).
- Reporting rule: all numbers reported as produced.
