# utils.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(file_path):
    """Load data from a CSV file."""
    return pd.read_csv(file_path)

def save_data(data, file_path):
    """Save data to a CSV file."""
    data.to_csv(file_path, index=False)

def plot_confusion_matrix(confusion_matrix):
    """Plot a confusion matrix using Seaborn."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix, annot=True, fmt='g', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

