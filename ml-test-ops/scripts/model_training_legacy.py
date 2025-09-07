import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from feature_engineering import load_and_preprocess_data
from azureml.core import Workspace

def train_model():

    mlflow.set_experiment("test_ops_v1")

    # Load and preprocess the data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()

    # Train a RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Log metrics and model with MLflow
    with mlflow.start_run():
        # Log parameters
        mlflow.log_param("n_estimators", 100)

        # Log metrics
        accuracy = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", accuracy)

        # Log the model
        mlflow.sklearn.log_model(model, "model")

    print(f"Model trained and logged. Accuracy: {accuracy:.2f}")

if __name__ == "__main__":
    # Get the default Azure ML workspace
    ws = Workspace.from_config()

    # Set the tracking URI for MLflow
    mlflow.set_tracking_uri(ws.get_mlflow_tracking_uri())

    # Train the model
    train_model()
