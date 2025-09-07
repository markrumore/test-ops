# preprocessing.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def load_and_preprocess_data():
    # Load Iris dataset
    iris = load_iris()
    data = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    data['target'] = iris.target

    # Split the data into features and target
    X = data.drop('target', axis=1)
    y = data['target']

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the features using StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, iris # Include iris in the return

if __name__ == "__main__":
    # If you run this script independently, load and preprocess the data
    X_train, X_test, y_train, y_test, iris = load_and_preprocess_data()  # Include iris in the return

    # Optionally, save the preprocessed data
    X_train_df = pd.DataFrame(X_train, columns=iris.feature_names)
    X_test_df = pd.DataFrame(X_test, columns=iris.feature_names)

    X_train_df.to_csv("data/X_train.csv", index=False)
    X_test_df.to_csv("data/X_test.csv", index=False)

    y_train.to_csv("data/y_train.csv", index=False, header=True)
    y_test.to_csv("data/y_test.csv", index=False, header=True)
