# PropVal Analytics — End-to-End MLOps Pipeline (Assignment 03)

**Author:** Muhammad Abdul Hanan Nadeem (`22F-8762`)  
**GitHub:** [https://github.com/abdulhanan10/propval-mlops-a03](https://github.com/abdulhanan10/propval-mlops-a03)  
**Course:** Machine Learning Operations (MLOps) — Fall 2026  

---

## Repository Structure

```text
propval-mlops-a03/
├── dags/
│   ├── retrain_and_promote_pipeline.py
│   └── batch_scoring_pipeline.py
├── include/
│   └── ml/
│       ├── __init__.py
│       ├── load_data.py
│       ├── preprocess.py
│       ├── train.py
│       └── evaluate.py
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── frontend/
│   └── app.py
├── client/
│   └── test_client.py
├── aws/
│   ├── sagemaker_train.py
│   ├── sagemaker_deploy_and_test.py
│   └── lambda_function.py
├── data/
│   └── .gitkeep
├── artifacts/
│   └── .gitkeep
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Prerequisites & Starter Pipeline

1. Create and activate a Python 3.11+ virtual environment and install pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

2. Generate deterministic 60/20/10/10 California Housing splits (`random_state=42`):

```powershell
python include/ml/load_data.py --output-dir data --seed 42
```

3. Train and evaluate **Champion v1.0** (Ridge baseline):

```powershell
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib --seed 42
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge --seed 42
```

---

## Milestone 1: Apache Airflow Orchestration (Astro CLI)

> **Important Note on `Dockerfile`:** `astro dev init` creates an Astro Runtime `Dockerfile`. Before running `astro dev init`, back up the FastAPI `Dockerfile` (`Copy-Item Dockerfile Dockerfile.fastapi`), initialize Astro, and restore `Dockerfile` after stopping Astro (`Copy-Item Dockerfile.fastapi Dockerfile`).

1. Initialize Astro in the repository root and mount `data/` and `artifacts/` so DAG outputs persist to your host folder:

```powershell
Copy-Item Dockerfile Dockerfile.fastapi
astro dev init --force
```

2. Create `docker-compose.override.yml` (gitignored if temporary) so Astro containers share `./data` and `./artifacts` with the host:

```yaml
services:
  scheduler:
    volumes:
      - ./data:/usr/local/airflow/data
      - ./artifacts:/usr/local/airflow/artifacts
  webserver:
    volumes:
      - ./data:/usr/local/airflow/data
      - ./artifacts:/usr/local/airflow/artifacts
  triggerer:
    volumes:
      - ./data:/usr/local/airflow/data
      - ./artifacts:/usr/local/airflow/artifacts
```

3. Start the local Airflow stack and open `http://localhost:8080`:

```powershell
astro dev start
```

4. Verify zero DAG import errors, then trigger:
   - `retrain_and_promote_pipeline` (`@daily`) — trains `RandomForestRegressor` and `HistGradientBoostingRegressor` in parallel and promotes the winner if `R² >= 0.78` and `ΔR² >= 0.005`.
   - `batch_scoring_pipeline` (`0 */6 * * *`) — runs batch scoring and outputs `artifacts/predictions/batch_<run_id>.csv` and `artifacts/batch_stats.json`.
   - **Failure Recovery Test:** Temporarily rename `data/incoming_scoring.csv`, trigger `batch_scoring_pipeline` to capture retry logs, restore the file, and run again cleanly.

---

## Milestone 2: FastAPI Serving, Streamlit Frontend & Docker

1. Start the FastAPI inference server:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

2. In a second terminal, launch the slim Streamlit frontend:

```powershell
streamlit run frontend/app.py --server.port 8501
```

3. Open Swagger UI (`http://127.0.0.1:8000/docs`) and the Streamlit UI (`http://localhost:8501`).
4. Run the automated verification client:

```powershell
python client/test_client.py --base-url http://127.0.0.1:8000
```

5. Build and test the lean non-root FastAPI container locally (using the FastAPI `Dockerfile`):

```powershell
docker build -t propval-api:1.0.0 .
docker run --rm -p 8000:8000 --env-file .env propval-api:1.0.0
```

---

## Milestone 3: AWS Free Tier Deployment

1. **Amazon SageMaker AI (`aws/sagemaker_train.py`, `aws/sagemaker_deploy_and_test.py`)**:
   - Run training inside SageMaker Studio/Notebook (`ml.t3.medium`) or Training Job using `aws/sagemaker_train.py`, or deploy the promoted artifact as a Serverless Endpoint (`1024 MB`, `max_concurrency=2`):

```powershell
python aws/sagemaker_deploy_and_test.py deploy --role-arn <YOUR_SAGEMAKER_ROLE_ARN> --endpoint-name propval-serverless-endpoint --region us-east-1
python aws/sagemaker_deploy_and_test.py invoke --endpoint-name propval-serverless-endpoint --region us-east-1
```

2. **Amazon EC2 (`t3.micro`, Ubuntu 24.04 LTS)**:
   - Open inbound TCP `22` (your IP) and TCP `8000`.
   - SSH in, install Docker, clone `https://github.com/abdulhanan10/propval-mlops-a03.git`, generate/copy `artifacts/champion/`, build `propval-api:1.0.0`, and run in SageMaker mode:

```bash
docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-serverless-endpoint \
  -e AWS_REGION=us-east-1 \
  propval-api:1.0.0
```

   - Verify from your local laptop:

```powershell
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```

3. **AWS Lambda Proxy (`aws/lambda_function.py`)**:
   - Create a Python 3.12/3.13 Lambda function, paste `aws/lambda_function.py`, set `EC2_API_URL=http://<EC2_PUBLIC_IP>:8000`, enable a Function URL (`AuthType=NONE`), and test valid + invalid requests with `curl`.
4. **Mandatory Teardown**:

```powershell
python aws/sagemaker_deploy_and_test.py teardown --endpoint-name propval-serverless-endpoint --region us-east-1
```

   - Also disable/delete the Lambda Function URL and stop/terminate the EC2 instance in the AWS Console.
