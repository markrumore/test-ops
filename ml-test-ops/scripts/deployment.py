# deployment.py
import mlflow.pyfunc
from flask import Flask, request, jsonify

app = Flask(__name__)

# Set the path to the trained model
model_path = "runs:/<RUN_ID>/model"  # Replace <RUN_ID> with the actual run ID

# Load the model at the start of the application
loaded_model = mlflow.sklearn.load_model(model_path)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Parse the JSON input
        data = request.get_json()

        # Perform any necessary preprocessing on the input data
        # For simplicity, assume the input data matches the model's requirements

        # Make predictions using the loaded model
        predictions = loaded_model.predict(data['features'])

        # Return the predictions as JSON
        return jsonify(predictions.tolist())
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)

