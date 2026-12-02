# Image commune du DAG Airflow et du serveur MLflow.
#
# Version : 3.4.0 est la version stable d'Apache Airflow au 2 décembre 2026, et
# elle supporte Python 3.11, la version utilisée par l'équipe. L'étiquette exacte
# est fixée pour que chaque construction donne le même Airflow. La variante
# "slim" contient Airflow sans les nombreux fournisseurs (AWS, Google...) dont le
# projet ne se sert pas.
FROM apache/airflow:slim-3.4.0-python3.11

# 1. torch et torchvision depuis l'index CPU officiel : les wheels Linux de PyPI
#    contiennent les bibliothèques CUDA (plusieurs Go). --no-deps : leurs
#    dépendances sont installées à l'étape 2, avec les contraintes d'Airflow.
RUN pip install --no-cache-dir --no-deps \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.6" "torchvision>=0.21"

# 2. Le reste de requirements.txt, avec le fichier de contraintes officiel de
#    cette version d'Airflow. Répéter apache-airflow==... empêche pip de changer
#    la version d'Airflow pour satisfaire une autre bibliothèque.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" \
    -r /tmp/requirements.txt \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.11.txt" \
    && pip check

# Points de montage des volumes : un volume nommé vide reprend le propriétaire du
# dossier de l'image. Créés ici, ils sont accessibles à l'utilisateur airflow.
USER root
RUN mkdir -p /opt/fer2013/run/processed /opt/fer2013/run/models \
        /opt/fer2013/run/evaluation /opt/fer2013/run/resumes \
        /opt/airflow/etat /mlflow \
    && chown -R airflow:0 /opt/fer2013 /opt/airflow/etat /mlflow
USER airflow
