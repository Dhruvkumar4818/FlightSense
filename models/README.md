# Saved inference artifact

The downloadable project includes `flight_delay_model.joblib`. It stores a scikit-learn pipeline, the validation-selected decision threshold, cumulative **training-only** history tables, known input codes, training route distances and data coverage.

The app loads this file once; it does not retrain on page visits. Rebuild with `python train_model.py` after preprocessing. `--max-train 0` uses all training rows instead of the reproducible 120,000-row laptop sample, and will produce different results that must be evaluated and reported again.

The saved binary is explicitly included in source control for Render deployment. Other generated model files remain ignored. The regeneration instructions are part of the README. Load only trusted Joblib files because deserialization executes Python code. Use the pinned scikit-learn 1.6.1 environment for the supplied model.
