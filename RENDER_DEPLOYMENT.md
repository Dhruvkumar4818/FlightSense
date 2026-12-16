# Deploy FlightSense on Render

Live app: **https://flightsense-dhruv.onrender.com/**

Repository: **https://github.com/Dhruvkumar4818/FlightSense**

The repository includes `render.yaml` for a Python web service on Render's Free plan. The app serves its existing saved model; deployment does not run training or regenerate evaluation results.

## Required repository content

Commit the source, assets, `results/`, `data/processed.parquet` and `models/flight_delay_model.joblib`. The last two files are intentionally allowed through `.gitignore` for deployment. The original 120-column dataset, virtual environment, archives and secrets remain ignored. No credentials belong in the repository.

## Service settings

| Setting | Value |
|---|---|
| Service name | flightsense-dhruv |
| Region | Singapore |
| Type | Web Service |
| Runtime | Python |
| Branch | main |
| Plan | Free |
| Build command | `pip install -r requirements.txt` |
| Start command | `python -m streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true` |
| Python environment variable | `PYTHON_VERSION=3.12.8` |
| Health check | `/_stcore/health` |
| Thread limits | `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` |

The command-line address overrides the local-only address in `.streamlit/config.toml`. Keep Streamlit's normal CORS and XSRF protections enabled. Render supplies HTTPS and the external port.

Create the service from the Git repository using a Blueprint, or enter these settings in New → Web Service. Use the Free plan; do not add a paid database, disk or other paid resource for this project. If free deployment encounters a resource limit, inspect logs before deciding on any upgrade.

The app reads only the seven dashboard fields and stores repeated airline/airport codes as categoricals to reduce hosted memory. It still analyzes all 558,715 cleaned flights. Model inference uses the existing training-only historical tables.

## Verify after deploy

1. Wait until Render reports the service is live and its health check succeeds.
2. Open the assigned `https://...onrender.com` URL.
3. Check all five pages and the background artwork.
4. Submit UA / EWR / ORD, January 27, 2024, 14:30, 719 miles. The saved model gives approximately 64.14% raw delay probability.
5. Confirm analytics filters and model-performance charts work.

Free services can sleep during inactivity, so the first request may take time to wake the service. Official references: https://render.com/docs/web-services , https://render.com/docs/python-version , https://render.com/docs/free .

## Current deployment status

Render reported a successful deployment on **December 16, 2026**. The homepage and `/_stcore/health` returned HTTP 200. The live prediction form displayed **64.1%** for the documented test flight, matching the saved model's rounded output. The model, processed data and source code were checked against the tested local files before launch.

The service was created from the public Git repository. For subsequent source changes, push to `main`, then use **Manual Deploy → Deploy latest commit** in the Render service dashboard. Runtime data and the model are read-only artifacts; no training is run in the service.
