from flask import Flask, render_template, request, jsonify
from src.predict import FraudPredictor

app = Flask(__name__)

try:
    predictor = FraudPredictor()
except FileNotFoundError:
    predictor = None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if predictor is None:
        return jsonify(
            {
                "error": "Model not found. Please train the model first using: python src/train.py --data data/insurance_claims.csv"
            }
        ), 400

    try:
        data = request.get_json()
        result = predictor.predict_single(data)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True)
