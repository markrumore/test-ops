# experiment_tracking.py
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris
import pandas as pd

# Load Iris dataset
iris = load_iris()
data = pd.DataFrame(data=iris.data, columns=iris.feature_names)
data['target'] = iris.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    data.drop('target', axis=1), data['target'], test_size=0.2, random_state=42
)

# Train a RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Log metrics and artifacts with MLflow
with mlflow.start_run():
    # Log parameters
    mlflow.log_param("n_estimators", 100)

    # Log metrics
    accuracy = accuracy_score(y_test, y_pred)
    mlflow.log_metric("accuracy", accuracy)

    # Log confusion matrix as an artifact
    confusion_matrix = pd.crosstab(index=y_test, columns=y_pred, rownames=['Actual'], colnames=['Predicted'])
    mlflow.log_artifact(pd.DataFrame(confusion_matrix).to_csv(), artifact_path="confusion_matrix.csv")

    # Log the model
    mlflow.sklearn.log_model(model, "model")

print(f"Experiment tracked. Accuracy: {accuracy:.2f}")

