# MLOps: Heart Failure Prediction

Course project for Dicoding's machine learning engineering track. It covers preprocessing a tabular dataset, training an MLP classifier, tuning hyperparameters with Optuna, logging experiments with MLflow, and monitoring a sample inference API with Prometheus and Grafana.

## Structure

- `Eksperimen_SML_Clavino/` — dataset preprocessing
- `Membangun_model/` — MLP training and Optuna tuning
- `Monitoring dan Logging/` — FastAPI, Prometheus, Alertmanager, Grafana

The original course project also has a separate [CI workflow](https://github.com/clavinorach/Workflow-CI). This source-only copy excludes datasets, serialized models, experiment databases, and credentials.

## Run the training experiment

Download [Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) and save heart.csv as `Eksperimen_SML_Clavino/heart_failure_raw.csv`. Check the dataset terms before use.

From the repository root:

```bash
python -m venv .venv
# Activate the virtual environment for your OS.
pip install -r Eksperimen_SML_Clavino/requirements.txt
python Eksperimen_SML_Clavino/preprocessing/automate_clavino.py
pip install -r Membangun_model/requirements.txt
```

Copy the generated `preprocessing/preprocess_dataset/` directory into `Membangun_model/`. From that directory run:

```bash
python modelling_tuning.py
python modelling.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Monitoring demo

From `Monitoring dan Logging/`, set the GRAFANA_ADMIN_PASSWORD environment variable and run `docker compose up --build`. Grafana is available at http://localhost:3000 and Prometheus at http://localhost:9090. The API returns a mock prediction; the accuracy and confusion-matrix metrics are configured examples, not live evaluation results. This is a monitoring demonstration, not a deployed clinical model.

The repository is an educational experiment, not a medical diagnostic tool.
