import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from feature_engineering import load_and_preprocess_data
from azureml.core import Workspace
import os
import sys

def train_model(experiment_name):
    # Get the default Azure ML workspace
    ws = Workspace.from_config()

    # Set the tracking URI for Azure ML
    mlflow.set_tracking_uri(ws.get_mlflow_tracking_uri())

    # Check if the experiment exists, create it if not
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name)

    # Set the experiment name
    mlflow.set_experiment(experiment_name)

    # Load and preprocess the data
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data()

    # Train a RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Log metrics and model with MLflow
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"Run ID: {run_id}")

        # Log parameters
        mlflow.log_param("n_estimators", 100)

        # Log metrics
        accuracy = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", accuracy)

        # Log the model to Azure ML
        mlflow.sklearn.log_model(model, "model")

        # Log an empty artifact to ensure 'artifacts' directory is created locally
        local_artifacts_dir = os.path.join("mlruns", experiment_name, run_id, "artifacts")
        os.makedirs(local_artifacts_dir, exist_ok=True)
        with open(os.path.join(local_artifacts_dir, "dummy.txt"), "w") as f:
            f.write("This is a dummy file.")
        mlflow.log_artifact(os.path.join(local_artifacts_dir, "dummy.txt"), "artifacts")

        # Log the model to local mlruns directory with the same run_id
        local_mlruns_dir = "mlruns"
        mlflow.sklearn.save_model(model, os.path.join(local_mlruns_dir, experiment_name, run_id, "model"))
        print(f"Model trained and logged. Accuracy: {accuracy:.2f}")

        return run_id

if __name__ == "__main__":
    # Pass experiment name as a command line argument
    if len(sys.argv) != 2:
        print("Usage: python train_model.py <experiment_name>")
        sys.exit(1)

    experiment_name = sys.argv[1]
    
    # Train the model
    train_run_id = train_model(experiment_name)
    print(f"Training Run ID: {train_run_id}")
