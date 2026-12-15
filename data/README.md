# Data provenance and restoration

The supplied `archive.zip` contains `flight_data.parquet`, `flight_data_2018_2024.csv` and `readme.html`. The internal dictionary identifies US DOT Bureau of Transportation Statistics (BTS), TranStats, Marketing Carrier On-Time Performance (Beginning January 2018).

Both provided data representations were inspected: **582,425 rows, 120 fields, January 1–31, 2024 only**. The CSV filename is misleading. Parquet is used because it is approximately 20 MB, compared with a redundant 289 MB CSV. The complete distribution includes the Parquet file, so no further download is needed.

The archive's original hosting/download URL and redistributor license were not supplied. The exact archive SHA-256 and file sizes are recorded in `source_manifest.json`. Do not claim this extract represents every year since 2018 or every US flight. BTS reference portal: https://www.transtats.bts.gov/ . The original data dictionary is preserved locally as `readme.html`.

Raw data is excluded from Git by default. The cleaned `processed.parquet` is included for Render deployment. To use a source-only GitHub clone, copy the user-supplied `archive.zip` into the project root and run:

```powershell
python preprocessing.py --archive archive.zip
python eda.py
python train_model.py
```

Alternatively put the provided `flight_data.parquet` in `data/`. Do not download a different dataset and assume the recorded results still apply. Regenerate all outputs if the data changes. The commercial syllabus PDF is a reference only and is not redistributed in the project or Git history.
