import os
import time
import mlflow
from azureml.core import Workspace
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from feature_engineering import load_and_preprocess_data
import sys

def monitor_model(run_id, max_iterations=1):
    # Fetch Azure ML workspace using authentication
    ws = Workspace.from_config()

    # Set the tracking URI for MLflow
    mlflow.set_tracking_uri(ws.get_mlflow_tracking_uri())

    # Set the path to the model artifact
    model_path = f"runs:/{run_id}/model"

    for iteration in range(1, max_iterations + 1):

        # Load the trained model from MLflow
        print(f"Iteration {iteration}: Loading model from {model_path}...")
        model = mlflow.sklearn.load_model(model_path)
        print(f"Iteration {iteration}: Model loaded.")

        # Load and preprocess the test data
        print(f"Iteration {iteration}: Loading and preprocessing test data...")
        _, X_test, _, y_test, _ = load_and_preprocess_data()
        print(f"Iteration {iteration}: Test data loaded and preprocessed.")

        # Make predictions on the test set
        print(f"Iteration {iteration}: Making predictions on test data...")
        y_pred = model.predict(X_test)

        # Calculate metrics
        print(f"Iteration {iteration}: Calculating metrics...")
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")
        conf_matrix = confusion_matrix(y_test, y_pred)

        # Check if it's a binary or multiclass problem
        if len(set(y_test)) > 2:
            # Multiclass problem, use 'ovr' strategy
            roc_auc = roc_auc_score(y_test, model.predict_proba(X_test), multi_class='ovr')
        else:
            # Binary problem, use normal roc_auc_score
            roc_auc = roc_auc_score(y_test, y_pred)
        print(f"Iteration {iteration}: Metrics calculated.")

        # Log metrics without saving a classification report
        with mlflow.start_run(run_id=run_id, nested=True):
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1", f1)
            mlflow.log_metric("roc_auc", roc_auc)

        print(f"Iteration {iteration}: Model metrics logged for run ID {run_id}.")

        # Wait for one year before the next iteration (approximately)
        time.sleep(365 * 24 * 60 * 60)  # 365 days * 24 hours * 60 minutes * 60 seconds

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python monitoring_script.py <run_id>")
        sys.exit(1)

    run_id = sys.argv[1]
    max_iterations = 1  # You can adjust this based on your needs

    # Monitor the model once a year
    monitor_model(run_id, max_iterations)
