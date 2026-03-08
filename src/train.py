import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier

from config import (
    TARGET_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    LEAKAGE_COLUMNS,
    MODEL_PATH,
    METRICS_PATH,
    COMPARISON_CSV_PATH,
    COMPARISON_PLOT_PATH,
)


class FraudDetectionTrainer:
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.preprocessor = None
        self.models = {}
        self.results = []

    def load_data(self) -> None:
        self.df = pd.read_csv(self.data_path)
        self.df.columns = [col.strip() for col in self.df.columns]
        print(f"Loaded dataset shape: {self.df.shape}")

    def clean_data(self) -> None:
        if TARGET_COLUMN not in self.df.columns:
            raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

        existing_leakage_cols = [col for col in LEAKAGE_COLUMNS if col in self.df.columns]
        self.df = self.df.drop(columns=existing_leakage_cols, errors="ignore")

        duplicate_cols = [
            col for col in ["policy_number"] if col in self.df.columns
        ]
        self.df = self.df.drop(columns=duplicate_cols, errors="ignore")

        self.df = self.df.replace("?", np.nan)
        self.df[TARGET_COLUMN] = self.df[TARGET_COLUMN].map({"Y": 1, "N": 0})

        date_cols = [col for col in ["policy_bind_date", "incident_date"] if col in self.df.columns]
        for col in date_cols:
            self.df[col] = pd.to_datetime(self.df[col], errors="coerce")
            self.df[f"{col}_year"] = self.df[col].dt.year
            self.df[f"{col}_month"] = self.df[col].dt.month
            self.df[f"{col}_day"] = self.df[col].dt.day
        self.df = self.df.drop(columns=date_cols, errors="ignore")

        if "incident_hour_of_the_day" in self.df.columns:
            self.df["incident_hour_of_the_day"] = pd.to_numeric(
                self.df["incident_hour_of_the_day"], errors="coerce"
            )

        print("Data cleaning completed.")

    def split_data(self) -> None:
        X = self.df.drop(columns=[TARGET_COLUMN])
        y = self.df[TARGET_COLUMN]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        print("Train-test split completed.")

    def build_preprocessor(self) -> None:
        numeric_features = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = self.X_train.select_dtypes(exclude=[np.number]).columns.tolist()

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features),
            ]
        )
        print("Preprocessor built.")

    def define_models(self) -> None:
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "KNN": KNeighborsClassifier(n_neighbors=7),
            "SVM": SVC(probability=True, class_weight="balanced", kernel="rbf", C=1.5),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_split=8, random_state=RANDOM_STATE, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_split=5,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            ),
            "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_split=5,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            ),
        }
        print("Models defined.")

    def train_and_evaluate(self) -> tuple[str, Pipeline]:
        best_name = None
        best_pipeline = None
        best_score = -1

        for model_name, model in self.models.items():
            print(f"\nTraining: {model_name}")
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", self.preprocessor),
                    ("model", model),
                ]
            )
            pipeline.fit(self.X_train, self.y_train)

            y_pred = pipeline.predict(self.X_test)
            if hasattr(pipeline.named_steps["model"], "predict_proba"):
                y_prob = pipeline.predict_proba(self.X_test)[:, 1]
            else:
                y_prob = None

            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, zero_division=0)
            recall = recall_score(self.y_test, y_pred, zero_division=0)
            f1 = f1_score(self.y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(self.y_test, y_prob) if y_prob is not None else np.nan

            self.results.append(
                {
                    "Model": model_name,
                    "Accuracy": round(accuracy, 4),
                    "Precision": round(precision, 4),
                    "Recall": round(recall, 4),
                    "F1 Score": round(f1, 4),
                    "ROC-AUC": round(float(roc_auc), 4) if not np.isnan(roc_auc) else None,
                    "Confusion Matrix": confusion_matrix(self.y_test, y_pred).tolist(),
                    "Classification Report": classification_report(self.y_test, y_pred, output_dict=True),
                }
            )

            # Best model selection prefers F1, then accuracy.
            selection_score = (f1 * 0.7) + (accuracy * 0.3)
            if selection_score > best_score:
                best_score = selection_score
                best_name = model_name
                best_pipeline = pipeline

            print(f"Accuracy: {accuracy:.4f} | F1: {f1:.4f} | ROC-AUC: {roc_auc if y_prob is not None else 'N/A'}")

        return best_name, best_pipeline

    def save_outputs(self, best_name: str, best_pipeline: Pipeline) -> None:
        result_df = pd.DataFrame(
            [
                {
                    "Model": row["Model"],
                    "Accuracy": row["Accuracy"],
                    "Precision": row["Precision"],
                    "Recall": row["Recall"],
                    "F1 Score": row["F1 Score"],
                    "ROC-AUC": row["ROC-AUC"],
                }
                for row in self.results
            ]
        ).sort_values(by=["F1 Score", "Accuracy"], ascending=False)

        result_df.to_csv(COMPARISON_CSV_PATH, index=False)
        joblib.dump(best_pipeline, MODEL_PATH)

        metrics_payload = {
            "best_model": best_name,
            "all_results": self.results,
        }
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

        plt.figure(figsize=(10, 6))
        plt.bar(result_df["Model"], result_df["Accuracy"])
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Accuracy")
        plt.title("Model Accuracy Comparison")
        plt.tight_layout()
        plt.savefig(COMPARISON_PLOT_PATH, dpi=200)
        plt.close()

        print(f"Best model saved: {best_name}")
        print(f"Model path: {MODEL_PATH}")
        print(f"Comparison CSV: {COMPARISON_CSV_PATH}")



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to CSV dataset")
    args = parser.parse_args()

    trainer = FraudDetectionTrainer(args.data)
    trainer.load_data()
    trainer.clean_data()
    trainer.split_data()
    trainer.build_preprocessor()
    trainer.define_models()
    best_name, best_pipeline = trainer.train_and_evaluate()
    trainer.save_outputs(best_name, best_pipeline)


if __name__ == "__main__":
    main()
