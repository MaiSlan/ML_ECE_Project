# Image commune du DAG Airflow et du serveur MLflow. Version exacte, pour des
# constructions identiques ; "slim" = sans les fournisseurs (AWS, Google...).
FROM apache/airflow:slim-3.4.0-python3.11

# Index CPU : les wheels de PyPI contiennent CUDA (plusieurs Go). --no-deps : les
# dépendances sont installées ensuite, avec les contraintes d'Airflow.
RUN pip install --no-cache-dir --no-deps \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.6" "torchvision>=0.21"

# Répéter apache-airflow==... empêche pip d'en changer la version.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" \
    -r /tmp/requirements.txt \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.11.txt" \
    && pip check

# Un volume vide reprend le propriétaire du dossier de l'image : ici, airflow.
USER root
RUN mkdir -p /opt/fer2013/run/processed /opt/fer2013/run/models \
        /opt/fer2013/run/evaluation /opt/fer2013/run/resumes \
        /opt/airflow/etat /mlflow \
    && chown -R airflow:0 /opt/fer2013 /opt/airflow/etat /mlflow
USER airflow
