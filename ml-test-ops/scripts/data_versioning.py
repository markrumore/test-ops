# data_versioning.py
import os
import mlflow
from datetime import datetime
from preprocessing import load_and_preprocess_data

def version_data():
    # Load and preprocess the data
    X_train, _, _, _ = load_and_preprocess_data()

    # Get the dataset file path
    dataset_file_path = "data/iris.csv"  # Adjust the path based on your actual dataset location

    # Get metadata about the dataset
    dataset_info = {
        'file_name': os.path.basename(dataset_file_path),
        'creation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        # Add more metadata as needed
    }

    # Log dataset information with MLflow
    with mlflow.start_run():
        mlflow.log_params(dataset_info)

    print(f"Dataset versioned. Info: {dataset_info}")

if __name__ == "__main__":
    version_data()

