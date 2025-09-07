import subprocess
import re

def parse_scripts_for_dependencies(script_path):
    with open(script_path, 'r') as script_file:
        script_content = script_file.read()

    # Use regular expression to find import statements
    import_statements = re.findall(r'\bimport\s+(\S+)', script_content)
    from_statements = re.findall(r'\bfrom\s+(\S+)\s+import', script_content)

    # Combine import and from statements
    all_libraries = set(import_statements + from_statements)

    return all_libraries

def install_dependencies(dependencies):
    for dep in dependencies:
        try:
            subprocess.run(['conda', 'install', '-n', 'my_ml_project', '-y', dep], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Failed to install {dep}: {e}")

def create_conda_environment(dependencies):
    subprocess.run(['conda', 'create', '--name', 'my_ml_project', 'python=3.8', '-y'], check=True)
    install_dependencies(dependencies)
    subprocess.run(['conda', 'env', 'export', '--name', 'my_ml_project', '--file', 'environment.yml'], check=True)

def main():
    # List of corrected dependencies
    corrected_dependencies = [
        'datetime',
        'flask',
        'scikit-learn',
        'preprocessing',
        'time',
        'scikit-learn',
        'scikit-learn',
        'feature_engineering',
        'train_test_split',
        'os',
        'mlflow',
        'mlflow',
        'scikit-learn',
        'scikit-learn',
        'StandardScaler',
        'matplotlib',
        'add_total_length_feature',
        'load_iris',
        'scikit-learn',
    ]

    # List of script files to analyze
    script_files = [
        'scripts/preprocessing.py',
        'scripts/feature_engineering.py',
        'scripts/model_training.py',
        'scripts/model_evaluation.py',
        'scripts/monitoring.py',
        'scripts/deployment.py',
        'scripts/data_versioning.py',
        'scripts/experiment_tracking.py',
        'scripts/utils.py'
    ]

    all_dependencies = set(corrected_dependencies)

    # Parse each script and collect dependencies
    for script_file in script_files:
        dependencies = parse_scripts_for_dependencies(script_file)
        all_dependencies.update(dependencies)

    # Create the Conda environment and export it to environment.yml
    create_conda_environment(all_dependencies)

    print("Environment 'my_ml_project' created. To activate, use:\n")
    print("$ conda activate my_ml_project")

if __name__ == "__main__":
    main()
