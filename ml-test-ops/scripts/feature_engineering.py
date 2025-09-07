# feature_engineering.py
import numpy as np
import pandas as pd
from preprocessing import load_and_preprocess_data

def perform_feature_engineering(X_train_scaled, X_test_scaled, iris):
    # Perform feature engineering (example: adding a new feature)
    # Use column indices directly for NumPy arrays
    sepal_length_index = 0  # Replace with the correct index for 'sepal length (cm)'
    sepal_width_index = 1  # Replace with the correct index for 'sepal width (cm)'

    X_train_scaled = np.column_stack((X_train_scaled, X_train_scaled[:, sepal_length_index] * X_train_scaled[:, sepal_width_index]))
    X_test_scaled = np.column_stack((X_test_scaled, X_test_scaled[:, sepal_length_index] * X_test_scaled[:, sepal_width_index]))

    # Convert NumPy arrays back to pandas DataFrames for easier inspection
    X_train_df = pd.DataFrame(X_train_scaled, columns=np.append(iris.feature_names, 'new_feature'))
    X_test_df = pd.DataFrame(X_test_scaled, columns=np.append(iris.feature_names, 'new_feature'))

    return X_train_df, X_test_df

if __name__ == "__main__":
    # Load and preprocess data
    X_train_scaled, X_test_scaled, y_train, y_test, iris = load_and_preprocess_data()

    # Perform feature engineering
    X_train_df, X_test_df = perform_feature_engineering(X_train_scaled, X_test_scaled, iris)

    # Print the first few rows of the augmented data
    print("Augmented Training Data:")
    print(X_train_df.head())

    print("\nAugmented Testing Data:")
    print(X_test_df.head())
