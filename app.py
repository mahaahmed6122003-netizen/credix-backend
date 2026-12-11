from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__)
CORS(app)  # Allows the CREDIX website to call this API.

MODEL_PATH = os.path.join(os.path.dirname(__file__), "credix_model.pkl")
model = joblib.load(MODEL_PATH)

FEATURES = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

@app.get("/")
def home():
    return jsonify({"status": "ok", "message": "CREDIX ML API is running"})

@app.get("/health")
def health():
    return jsonify({"status": "healthy", "model": "RandomForestClassifier"})

@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    missing = [name for name in FEATURES if name not in payload]
    if missing:
        return jsonify({"error": "Missing required fields", "fields": missing}), 400

    try:
        row = {name: payload[name] for name in FEATURES}
        for name in FEATURES:
            if name in ("education", "self_employed"):
                continue
            row[name] = float(row[name])
        if row["education"] not in ("Graduate", "Not Graduate"):
            raise ValueError("education must be Graduate or Not Graduate")
        if row["self_employed"] not in ("Yes", "No"):
            raise ValueError("self_employed must be Yes or No")
        frame = pd.DataFrame([row], columns=FEATURES)
        predicted = str(model.predict(frame)[0])

        result = predicted.strip().title()
        if result not in ("Approved", "Rejected"):
            # Handles models trained with encoded 0/1 labels if ever used.
            result = "Approved" if predicted in ("1", "True", "true") else "Rejected"

        confidence = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(frame)[0]
            classes = [str(c).strip().title() for c in model.classes_]
            if result in classes:
                confidence = round(float(probabilities[classes.index(result)]) * 100, 2)

        response = {
            "prediction": result,
            "model": "RandomForestClassifier",
        }
        if confidence is not None:
            response["confidence"] = confidence
        return jsonify(response)

    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check the submitted values."}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
