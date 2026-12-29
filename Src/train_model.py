import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score


def train_and_save_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "flights_processed.parquet")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load processed dataset
    pdf = pd.read_parquet(data_path)

    cat_cols = ["Airline", "Origin_Airport", "Destination_Airport", "Time_of_Day", "Weather"]
    num_cols = [
        "Scheduled_Departure_Hour", "Day_of_Week", "Month", "Is_Weekend", "Peak_Hour",
        "Temperature_C", "Humidity_pct", "Wind_Speed_kmh", "Visibility_km", "Rainfall_mm",
        "Origin_Congestion_Index", "Previous_Flight_Delay_Minutes", "Turnaround_Risk_Index"
    ]

    X = pdf[cat_cols + num_cols]
    y = pdf["Is_Delayed"]

    # 2. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Preprocessing + Random Forest Pipeline
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])

    clf = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
    ])

    # 4. Train & Evaluate
    print("Training Random Forest Delay Prediction Model...")
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]

    print(f"Accuracy : {accuracy_score(y_test, preds) * 100:.2f}%")
    print(f"ROC-AUC  : {roc_auc_score(y_test, probs):.4f}")
    print(f"F1-Score : {f1_score(y_test, preds):.4f}")

    # 5. Save trained model
    model_path = os.path.join(models_dir, "flight_delay_model.pkl")
    joblib.dump(clf, model_path)
    print(f"✅ Model saved successfully at: {model_path}")


if __name__ == "__main__":
    train_and_save_model()
