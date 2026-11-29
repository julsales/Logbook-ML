# Airflow com o que as DAGs do repositório chamam (treino em scikit-learn e MLflow).
FROM apache/airflow:2.10.4-python3.12
COPY src/mlflow/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
