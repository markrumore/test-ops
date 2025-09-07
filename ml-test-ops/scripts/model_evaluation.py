import mlflow
import mlflow.sklearn
from sklearn.metrics import classification_report
from feature_engineering import load_and_preprocess_data
from azureml.core import Workspace
import os
import glob

def load_latest_local_model(experiment_name="test_ops_v5", model_name="model"):
    # Get the most recent run in the experiment
    latest_run = mlflow.search_runs(experiment_names=[experiment_name], order_by=["start_time DESC"], max_results=1).iloc[0]
    latest_run_id = latest_run.run_id

    # Build the model path for the latest run
    model_path = os.path.join("mlruns", experiment_name, latest_run_id, "artifacts", model_name)

    # Load the model from MLflow using the latest run_id and model_name
    model = mlflow.sklearn.load_model(model_path)

    return model, latest_run_id, experiment_name

def evaluate_model(model, X, y):
    # Make predictions on the data
    y_pred = model.predict(X)

    # Generate a classification report
    class_report = classification_report(y, y_pred)
    return class_report

def main():
    # Get the default Azure ML workspace
    ws = Workspace.from_config()

    # Set the tracking URI for MLflow
    mlflow.set_tracking_uri(ws.get_mlflow_tracking_uri())

    # Load and preprocess the data (without the 'mode' argument)
    X_train_scaled, X_eval_scaled, y_train, y_eval, _ = load_and_preprocess_data()

    # Load the latest model from the local mlruns directory
    model, run_id, experiment_name = load_latest_local_model()

    if model:
        # Start a new run for evaluation with the same run_id
        with mlflow.start_run(run_id=run_id):
            # Evaluate the model and get the classification report
            class_report = evaluate_model(model, X_eval_scaled, y_eval)

            # Save the classification report to a file
            report_file_path = "/tmp/classification_report.txt"
            with open(report_file_path, "w", encoding="utf-8") as f:
                f.write(class_report)

            # Create 'artifacts' directory if it doesn't exist
            artifacts_dir = "artifacts"
            os.makedirs(artifacts_dir, exist_ok=True)

            # Log the classification report file as an artifact in the 'artifacts' directory
            mlflow.log_artifact(report_file_path, artifacts_dir)
            print("Model evaluation completed.")
            print("Classification Report:\n", class_report)
    else:
        print("No models found in local mlruns directory.")

if __name__ == "__main__":
    main()
