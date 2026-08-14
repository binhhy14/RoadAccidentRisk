import pickle
from flask import Flask, jsonify, render_template, request
import numpy as np
import pandas as pd

from FE import feature_engineering

app = Flask(__name__)

MODEL_PATH = "accident_risk_model.pkl"
with open(MODEL_PATH, "rb") as f:
    artifacts = pickle.load(f)


def preprocess_data(raw_df):
    df = raw_df.copy()
    df = feature_engineering(df)

    freq_maps = artifacts.get("frequency_maps", {})
    freq_cols = [
        "road_type",
        "lighting",
        "weather",
        "time_of_day",
        "holiday",
        "school_season",
    ]
    for col in freq_cols:
        if col in df.columns:
            mapping = freq_maps.get(col, {})
            df[f"{col}_freq"] = df[col].map(mapping).fillna(0)

    iqr_bounds = artifacts.get("iqr_bounds", {})
    for col, (lower_bound, upper_bound) in iqr_bounds.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

    cat_cols = artifacts.get(
        "cat_cols", ["road_type", "lighting", "weather", "time_of_day"]
    )
    encoder = artifacts.get("encoder")
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)

    df[cat_cols] = encoder.transform(df[cat_cols])

    if "speed_category" in df.columns:
        df["speed_category"] = df["speed_category"].astype(float)

    feature_columns = artifacts["feature_columns"]
    return df[feature_columns]


def predict_batch(raw_json_data):
    if isinstance(raw_json_data, dict):
        df_raw = pd.DataFrame([raw_json_data])
        is_single = True
    elif isinstance(raw_json_data, list):
        df_raw = pd.DataFrame(raw_json_data)
        is_single = False
    else:
        raise ValueError("Payload must be a JSON object or array.")

    df_proc = preprocess_data(df_raw)

    xgb_model = artifacts["xgboost"]
    lgb_model = artifacts["lightgbm"]
    cat_model = artifacts["catboost"]

    xgb_preds = xgb_model.predict(df_proc)
    lgb_preds = lgb_model.predict(df_proc)
    cat_preds = cat_model.predict(df_proc)

    best_weights = artifacts["best_weights"]
    w_xgb = float(best_weights["XGBoost"])
    w_lgb = float(best_weights["LightGBM"])
    w_cat = float(best_weights["CatBoost"])

    final_preds = w_xgb * xgb_preds + w_lgb * lgb_preds + w_cat * cat_preds

    results = []
    for i in range(len(df_raw)):
        res = {"accident_risk": round(float(final_preds[i]), 6)}
        results.append(res)

    return results[0] if is_single else results


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "No data provided"}), 400

        result = predict_batch(data)
        return jsonify({"success": True, "result": result}), 200

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)