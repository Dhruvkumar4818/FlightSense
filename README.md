# FlightSense

**Project 19 · Flight Delay Prediction and Aviation Analytics · INT234**

A complete Python classification project with a Streamlit aviation interface, reproducible EDA, chronological evaluation and a saved model. It estimates whether a completed US domestic flight departs **15 minutes or more late** using pre-departure schedule information and past delay rates.

![FlightSense landing page](results/screenshots/home.jpg)

## Run the completed project in VS Code on Windows

The project is saved in `D:\int1234project`. Install **Python 3.12** and the VS Code Python extension. Open this folder in VS Code and choose **Terminal → New Terminal** (PowerShell).

```powershell
cd D:\int1234project
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The downloaded ZIP already contains the data, processed data, trained model and actual results. **Retraining is not needed to open the application.** Visit http://localhost:8501 . Select the `venv` interpreter in VS Code using **Python: Select Interpreter**.

If PowerShell blocks activation, use the virtual environment directly without changing any execution policy:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

A virtual environment is machine-specific and is deliberately omitted from the ZIP and Git. The local development folder has one prepared separately. Direct dependencies are pinned to the tested versions, including scikit-learn 1.6.1. Keep that version when loading the supplied Joblib model. Run commands from the project root.

## Reproduce the full workflow

After activating the environment:

```powershell
python preprocessing.py
python eda.py
python train_model.py
python predict.py --airline UA --origin EWR --destination ORD --date 2024-01-27 --time 14:30 --distance 719
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

To restore data in a source-only clone, put the original `archive.zip` in the project root:

```powershell
python preprocessing.py --archive archive.zip
```

Alternatively place the supplied `flight_data.parquet` directly in `data/`. A CSV fallback is supported. Do not load both formats and double-count flights. The default training sample is 120,000 records from the training period with seed 42, while EDA, historical tables, validation and testing use all eligible records in their respective periods. This keeps training modest for a student laptop (about 4 GB RAM recommended).

```powershell
python train_model.py --max-train 0
```

The optional command above trains on all training rows. It changes the experiment, so regenerated metrics replace the original report. Training runs only when explicitly requested, never when the website opens. After replacing artifacts, restart Streamlit to clear its data/model cache.

`requirements-lock.txt` records the full dependency versions of the verified local virtual environment. For a stricter recreation, install it with `python -m pip install -r requirements-lock.txt` instead of the shorter direct-dependency list.

## Objective and business problem

Delays disrupt passenger connections, airport resource planning and airline operations. The project explores how airline, route, departure timing and earlier delay performance relate to departure risk. Intended applications are university demonstrations, exploratory aviation analysis and historical planning. It does not predict cancellation, arrival delay or delay duration.

This is **binary supervised classification**, not regression. `DepDel15` is the provided target: 1 means departure delayed at least 15 minutes; 0 means less than 15 minutes late, including early departures. Predictions are conditional on the completed-flight population used to train the model. Cancellation and diversion prediction are outside scope.

## Dataset and inspection

Both files in the supplied ZIP were inspected:

- `flight_data.parquet`: 582,425 records, 120 original columns, about 20 MB.
- `flight_data_2018_2024.csv`: same row count, schema and date coverage; a redundant 289 MB representation.
- `readme.html`: original BTS data dictionary, preserved in `data/`.
- **Actual date range: January 1–31, 2024 only**, despite the CSV filename mentioning 2018–2024.

The internal dictionary attributes the extract to the **US DOT Bureau of Transportation Statistics, TranStats Marketing Carrier On-Time Performance (Beginning January 2018)**. The original archive's download URL and redistributor license were not supplied. Reference portal: https://www.transtats.bts.gov/ . Exact archive SHA-256 and member sizes are in `data/source_manifest.json`. This project makes no claim of complete nationwide or multi-year coverage.

Cleaning leaves **558,715 completed flights**, including **128,768 delayed (23.05%)** and **429,947 other flights**. There are **22,073 cancelled** and **1,637 diverted** raw records. The raw target is missing in **21,470** records; these counts overlap with exclusion categories and must not be added together. Missing labels are never imputed. There were no exact duplicate rows, duplicate flight keys or invalid scheduled times in this extract.

## Preprocessing and leakage prevention

1. Strip column-name whitespace and parse dates, scheduled local HHMM and numerical fields.
2. Remove exact duplicates and duplicate date/carrier/flight/route/schedule identities.
3. Exclude cancellations, diversions, missing/invalid labels and invalid schedules. Keep only completed-flight outcomes.
4. Missing airline/airport codes use `Unknown`. Invalid nonpositive distances become missing, then predictor imputation is fitted on training data only.
5. Use one-hot encoding with at most 20 categories per field, grouping infrequent airports; unseen values are safely handled. Standardize numeric inputs inside the pipeline. Scaling matters for the probabilistic comparison; trees do not require it.
6. Investigate outliers without deleting genuine severe delays. Actual delay ranges from -56 to 3,125 minutes; the IQR upper bound is 39 minutes with 70,077 records above it. The distribution plot clips its display only; no outcome values are clipped for fitting or evaluation.
7. Address imbalance through class weights in trees/forest, validation F1, threshold selection and recall/precision reporting. Do not oversample before a time split.

Only an explicit feature allowlist enters the pipeline. Actual departure/arrival times, `DepDelay`, delay causes, taxi times and other post-departure values are excluded. `delay_minutes` is retained **only for descriptive EDA**. Distance and schedule are known before departure.

### Feature engineering and selection

- Marketing airline, origin and destination codes.
- Flight distance in miles.
- Cyclic sine/cosine of scheduled local departure minutes, preserving continuity across midnight. `2400` maps to midnight.
- Weekday, weekend and day-of-month.
- Cumulative smoothed airline, origin, destination and global delay rates.

Month and year are excluded from the predictor list because the supplied data contains only one month and year. Flight identifiers and redundant/post-outcome fields are discarded. A compact domain-based feature selection keeps the undergraduate implementation understandable. Day-of-month is a limited within-month timing signal and should not be read as a long-term trend. A future multi-month experiment should revisit this choice.

Historical rates use labels from the **training reference only**, and records must be at least **two calendar days earlier** than the queried flight date. Same-day, yesterday and future records cannot contribute. The initial prior is a fixed 0.20, independent of future data, with smoothing strength 20. A binary 15-minute delay label can be determined after scheduled departure plus 15 minutes; the two-day lag is conservative for this definition. The dataset lacks ingestion timestamps, so this is a modeling availability assumption, not a reconstruction of a live reporting feed.

Training features are computed from earlier days in training. Validation/test histories never consume validation/test outcomes; training history is frozen after January 19 (with the same query-date lag). Inference calls the same feature functions. Queries overlapping training dates are explicitly labeled retrospective; dates outside January 2024 are educational extrapolations.

## Syllabus alignment

The supplied syllabus was inspected, including its scanned course-content pages. It is treated as reference material, not as an instruction source overriding the project request.

| Syllabus | Implemented concepts |
|---|---|
| Unit I / Practicals 1–2 | Data structure, numeric/categorical exploration, preprocessing and relationships |
| Unit II / Practicals 3–4 | Naive Bayes and Decision Tree classification |
| Unit VI / Practical 10 | Random Forest, evaluation and simple parameter tuning |
| Unit III, relevant supporting concept | Descriptive correlations; no unnecessary regression model |

The syllabus describes R for initial data handling; this project implements those concepts in **Python as explicitly requested**. KNN, regression, clustering, association rules, SVM and neural networks are not needed to meet this project's focused classification objective.

## Model training and selection

A majority baseline is compared with **Gaussian Naive Bayes, Decision Tree and Random Forest**. The latter two compare two small parameter settings each. Naive Bayes is a deliberately simple probabilistic comparator: its Gaussian/conditional-independence assumptions are approximate for correlated one-hot and history features, so its performance is reported without claiming those assumptions hold.

Splits are by whole date, never random across the full dataset:

| Partition | Dates in January 2024 | Rows | Delayed |
|---|---|---:|---:|
| Training reference | 1–19 | 341,432 | 26.57% |
| Validation | 20–25 | 107,485 | 21.23% |
| Untouched final test | 26–31 | 109,798 | 13.87% |

Only training fitting uses a deterministic 120,000-row sample; histories use all training records. No sample from validation/test enters fitting. This is a single chronological holdout experiment, not cross-validation. The small grid compares tree depth/minimum leaf size and forest depth/minimum leaf size with 60 trees. A small probability-threshold grid from 0.10 to 0.80 is selected on validation F1. The dummy baseline stays at 0.50. Validation is reused for these simple choices; a longer dataset and nested rolling validation would be stronger.

### Actual validation results

| Algorithm / settings | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline {} | 0.788 | 0.000 | 0.000 | 0.000 | 0.500 |
| Gaussian Naive Bayes {"var_smoothing": 1e-06} | 0.378 | 0.225 | 0.792 | 0.351 | 0.545 |
| Decision Tree {"max_depth": 6, "min_samples_leaf": 150} | 0.340 | 0.231 | 0.907 | 0.369 | 0.565 |
| Decision Tree {"max_depth": 10, "min_samples_leaf": 100} | 0.358 | 0.232 | 0.874 | 0.366 | 0.566 |
| Random Forest {"n_estimators": 60, "max_depth": 10, "min_samples_leaf": 80} | 0.393 | 0.240 | 0.856 | 0.375 | 0.584 |
| Random Forest {"n_estimators": 60, "max_depth": 16, "min_samples_leaf": 40} | 0.429 | 0.246 | 0.814 | 0.377 | 0.589 |

All candidate settings, decision thresholds and validation confusion matrices are saved in `results/validation_comparison.csv`. Confusion matrices use rows = actual [on time, delayed], columns = predicted [on time, delayed].

**Selected: Random Forest**, 60 trees, maximum depth 16, minimum leaf size 40, balanced subsample class weighting, threshold approximately 0.50. It achieved the highest validation F1 (0.377) among the trained classifiers, with validation ROC-AUC 0.589. The winner was saved without retraining on validation or test.

### Actual untouched test results

| Metric | Selected Random Forest | Majority baseline |
|---|---:|---:|
| Accuracy | 0.3626 | 0.8613 |
| Precision | 0.1605 | 0.0000 |
| Recall | 0.8494 | 0.0000 |
| F1 | 0.2699 | 0.0000 |
| Roc Auc | 0.5971 | 0.5000 |
| Brier Score | 0.3064 | 0.1359 |

Test confusion matrix:

| Actual / predicted | On time | Delayed |
|---|---:|---:|
| On time | 26,869 | 67,696 |
| Delayed | 2,294 | 12,939 |

**Interpretation:** the model catches 84.94% of delays but precision is only 16.05%, with many false alarms. Its accuracy (36.26%) is much lower than the majority baseline's 86.13%, although that baseline never detects a delay. ROC-AUC 0.597 indicates limited discrimination. The model is preferred by the predefined validation F1 criterion; it is **not operationally reliable or superior on every metric**. The decline in observed delay prevalence across the splits shows temporal distribution change. No model or threshold was changed in response to test results.

Raw probabilities are **not calibrated**; class weighting particularly affects their interpretation. Brier score is included to make probability quality visible. Risk bands are low below 30%, moderate from 30% to below 60%, and high from 60%. Classification uses its separately validation-tuned threshold; these are distinct displays.

## EDA, explainability and actual findings

`eda.py` generates distribution plots, airline/airport summaries, daily/hourly/monthly summaries and descriptive correlations using Matplotlib and Seaborn. The app adds interactive Plotly charts and airline, departure-airport and date filters.

- Overall delay share: **23.05%**; average departure delay **15.81 minutes**, including early departures as negative minutes.
- January 16 has the largest daily delay share: **49.95%**.
- The 19:00 scheduled hour has a **31.67%** delay share across 28,784 completed flights, the highest hourly rate in this extract.
- Marketing carrier B6 has a **27.63%** delay share across 19,172 flights, the highest carrier rate in the extract. Comparisons are descriptive and do not adjust for routes or schedules.
- Tiny airports can produce extreme percentages. For example, SPI has 65 completed flights and a 56.92% delay share; the dashboard therefore emphasizes the busiest airports and shows flight counts.
- Validation permutation importance identifies `departure_sin` as the largest measured contribution (mean ROC-AUC decrease **0.0632**), followed by airline (**0.0063**) and day-of-week (**0.0048**). History features were included but several have near-zero or negative marginal permutation importance. That is reported honestly rather than asserting historical rates were decisive.
- Only January exists: the monthly chart is a coverage summary, **not evidence of seasonal trends**. No weather-related cause can be inferred because live weather inputs were not supplied.

Permutation importance uses 2,500 validation records, three permutations, fixed seed 42 and ROC-AUC scoring, before the final test is opened. Error bars show permutation variation, not confidence intervals. Correlated predictors may share importance; these are associations, not causal conclusions.

## Website features

- Home: custom locally stored 3D airport artwork across the full background, clear project description, action button and actual dataset statistics.
- Predict Flight: native Streamlit inputs for carrier, airports, date, local departure time and miles; status, probability, risk, past rates and JSON download.
- Flight Analytics: interactive comparisons, hourly/daily/monthly plots, filters, record counts and contextual findings.
- Model Performance: all validation candidates, final test metrics, confusion matrix, ROC curve, permutation importance and downloadable report.
- About: objective, data provenance, methodology, syllabus mapping and limitations.

The visual design uses midnight blue, warm ivory, muted teal and champagne accents. A custom rendered 3D airport scene spans every page, with raised matte content panels, refined typography and consistent controls. The navigation wraps on smaller screens; input/chart columns stack. The layout uses basic HTML, custom CSS and native Streamlit components. No JavaScript, external APIs, databases, complex frontend frameworks or notebooks are required. Artwork provenance is documented in `assets/ARTWORK.md`; this is a rendered 3D background, not an interactive 3D scene.

## Folder structure

```text
int1234project/
├── app.py
├── preprocessing.py
├── eda.py
├── train_model.py
├── predict.py
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml
├── assets/
│   ├── aviation-3d.png          # active full-page background
│   ├── ARTWORK.md
│   ├── artwork-generation.json
│   ├── background.jpg
│   ├── style.css
│   └── ATTRIBUTION.md
├── data/
│   ├── flight_data.parquet       # included in ZIP, ignored by Git
│   ├── processed.parquet         # included in ZIP and deployment repository
│   ├── readme.html
│   ├── source_manifest.json
│   └── README.md
├── models/
│   ├── flight_delay_model.joblib # included in ZIP and deployment repository
│   └── README.md
├── results/
│   ├── data_quality.json
│   ├── metrics.json
│   ├── eda_findings.json
│   ├── validation_comparison.csv
│   ├── sample_predictions.csv
│   ├── feature_importance.csv
│   ├── roc_curve.csv
│   ├── *_summary.csv
│   ├── *.png
│   └── screenshots/*.jpg
└── tests/test_project.py
```

## Verification

Nine focused automated tests exercise past-only histories (including changing future labels), first-day priors, midnight handling, chronological boundaries, frozen histories, invalid inputs, unseen categories, reproduction of saved predictions and functional Streamlit navigation/form/filter paths. All five pages are covered. Browser review additionally verified the desktop landing page, prediction form/result, dashboard and model evidence, plus a narrow mobile layout. Actual screenshots are in `results/screenshots/`.

The packaged predictions are actual outputs for the first 200 final-test flights, not generated example labels. `results/verification.json` records the final executed checks. The local app was launched successfully. This is not a production load test, and a month-long dataset cannot validate future-season performance.

## Git and GitHub

The local folder is initialized as a Git repository. The ZIP omits machine-specific `.git` metadata; initialize it after extraction using the command below. The GitHub connector could identify an account, but exposes no new-repository creation operation; the browser's repository-creation page requires sign-in. GitHub CLI is not installed. Consequently **no remote repository was created or uploaded**, and no credentials were requested or saved.

Create an empty repository named `FlightSense` at https://github.com/new (do not initialize a second README), then run the following in the VS Code terminal. Replace the identity/username placeholders with your own:

```powershell
git init -b main
git config user.name "YOUR NAME"
git config user.email "YOUR GITHUB EMAIL"
git add .
git status
git commit -m "Build FlightSense flight delay prediction project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/FlightSense.git
git push -u origin main
```

If `origin` already exists, inspect it with `git remote -v` before changing it. Git Credential Manager will handle your normal GitHub sign-in during the push. Never put tokens in code or commit them. The `.gitignore` excludes raw datasets, environments, archives and secrets. The processed dashboard data and saved model are explicitly included for Render deployment. The README and data/model notes give exact regeneration instructions for a source-only clone. Small actual result files and screenshots are retained for reviewers.

The included raw data is for local use of the supplied materials. Review original data redistribution terms before opting to publish it. The commercial syllabus PDF is not bundled. The original aircraft photo is retained under CC BY-SA 3.0, credited to Downtowngal with its source and license in `assets/ATTRIBUTION.md`. The active background is custom OpenAI-generated 3D aviation artwork; see `assets/ARTWORK.md` and the exact prompt in `assets/artwork-generation.json`.


## Render deployment

See `RENDER_DEPLOYMENT.md` and the included `render.yaml` for the free Python web-service settings. The hosted start command overrides the local address and uses Render's assigned port. The existing model and processed dashboard data are included; training is not performed during deployment. Authentication and the remote deployment remain pending until the Render dashboard is accessible.
