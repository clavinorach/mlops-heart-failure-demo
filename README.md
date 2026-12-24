# Heart Failure Prediction · MLOps

**A reproducible tabular-classification experiment and an independent monitoring demonstration.**

Built for Dicoding's Machine Learning Engineering track by Clavino Ourizqi Rachmadi. The project follows the work beyond model fitting: data preparation, experiment tracking, hyperparameter selection and operational monitoring.

> This is an educational project, not a medical diagnostic tool. The public copy excludes the original dataset, serialized models, experiment databases and credentials.

## From data to evaluation

```mermaid
flowchart LR
    A["Heart dataset (CSV)"] --> B["Encode, stratified split, scale"]
    B --> C["Training partition"]
    B --> D["Held-out test partition"]
    C --> E["Optuna: MLP + validation F1"]
    E --> F["Best hyperparameters (JSON)"]
    C --> G["Final MLP pipeline"]
    F --> G
    G --> H["Held-out evaluation"]
    D --> H
    E --> I["MLflow runs"]
    H --> I
    H --> J["ROC, confusion matrix, model artifact"]
```

| Stage | Implementation |
| --- | --- |
| Data preparation | Pandas, label encoding, stratified 80/20 split, numerical scaling |
| Model | scikit-learn MLP with a StandardScaler pipeline and early stopping |
| Search | Optuna, validation F1 objective, configurable trial count (default 30) |
| Experiments | MLflow records parameters, validation/test metrics and artifacts |

The preprocessing, tuning and final-training code live in [Eksperimen_SML_Clavino](Eksperimen_SML_Clavino/) and [Membangun_model](Membangun_model/). Final training logs accuracy, precision, recall, F1, ROC AUC and generates confusion-matrix and ROC plots. These outputs are generated locally rather than committed to this source-only copy. The original course project has a separate [CI repository](https://github.com/clavinorach/Workflow-CI).

## Monitoring architecture

The monitoring stack can run without downloading or training a model. It demonstrates HTTP observability against a mock inference endpoint.

```mermaid
flowchart LR
    E["Python HTTP probe / exporter"] -->|"POST /predict"| F["FastAPI mock inference"]
    P["Prometheus"] -->|"Scrape /metrics"| E
    G["Grafana dashboard"] -->|"Query"| P
    P -->|"Alert rules"| A["Alertmanager"]
```

The [provisioned dashboard](Monitoring%20dan%20Logging/grafana/provisioning/dashboards/nrahfi_ml_dahsboard.json) defines 13 panels. Request rate, success/error rate, p95 latency, batch size and payload size come from actual HTTP probes. **Accuracy, precision, recall, F1 and confusion-matrix values are static example gauges**, not live model performance. Alert rules cover high error rate, slow requests and a configurable demonstration of low accuracy.

## Run locally

Python 3.11 or 3.12 recommended for the training environment. Obtain [Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) under its dataset terms and place `heart.csv` at `Eksperimen_SML_Clavino/heart_failure_raw.csv`.

From the repository root:

```bash
python -m venv .venv
# Activate .venv: source .venv/bin/activate (Unix)
# or .venv\Scripts\Activate.ps1 (PowerShell)
python -m pip install -r Eksperimen_SML_Clavino/requirements.txt
python Eksperimen_SML_Clavino/preprocessing/automate_clavino.py
python -m pip install -r Membangun_model/requirements.txt
```

Copy the generated `preprocessing/preprocess_dataset/` directory into `Membangun_model/`. Then:

```bash
cd Membangun_model
# Optional: use fewer trials for a quick experiment
python modelling_tuning.py
python modelling.py
mlflow ui --backend-store-uri file:./mlruns
```

MLflow is then available at `http://localhost:5000`. Use the included `best_params.json` to skip tuning for a quick training run. Set `OPTUNA_N_TRIALS` to change the number of new trials.

### Start the independent monitoring demo

Install Docker with Compose, enter `Monitoring dan Logging/`, set `GRAFANA_ADMIN_PASSWORD` to a local password in your shell, and run:

```bash
docker compose up --build
# Stop when finished:
docker compose down
```

| Local service | Address |
| --- | --- |
| FastAPI / OpenAPI | [localhost:8000/docs](http://localhost:8000/docs) |
| Prometheus exporter | [localhost:8001/metrics](http://localhost:8001/metrics) |
| Prometheus | [localhost:9090](http://localhost:9090) |
| Alertmanager | [localhost:9093](http://localhost:9093) |
| Grafana (user: admin) | [localhost:3000](http://localhost:3000) |

Monitoring configuration and dashboard JSON are in [Monitoring dan Logging](Monitoring%20dan%20Logging/). No Grafana screenshot or clinical performance results are included; the actual plots and dashboard are reproducible from the supplied code and configuration.
