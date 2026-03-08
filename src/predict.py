import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from config import MODEL_PATH


class FraudPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Please run train.py first."
            )
        self.model = joblib.load(model_path)

    def predict_single(self, payload: dict) -> dict:
        # Add missing columns expected by the trained model
        required_defaults = {
            "auto_model": "Unknown",
            "insured_zip": 0,
            "policy_bind_date_year": 2014,
            "policy_bind_date_day": 1,
            "policy_bind_date_month": 1,
            "incident_date_year": 2015,
            "incident_location": "Unknown",
        }

        for col, default_value in required_defaults.items():
            if col not in payload:
                payload[col] = default_value
            if "incident_month" in payload:
                payload["incident_date_month"] = payload["incident_month"]

            if "incident_day" in payload:
                payload["incident_date_day"] = payload["incident_day"]

        df = pd.DataFrame([payload])

        # Final safety check in case model still expects any of these
        for col, default_value in required_defaults.items():
            if col not in df.columns:
                df[col] = default_value

        probability = float(self.model.predict_proba(df)[0][1])
        prediction = int(self.model.predict(df)[0])
        label = "Fraud Risk" if prediction == 1 else "Low Risk"

        return {
            "prediction": prediction,
            "label": label,
            "fraud_probability": round(probability * 100, 2),
        }