import pickle
import numpy as np
import pandas as pd

from flask import Flask, request, jsonify, render_template


app = Flask(__name__)

with open("best_model.pkl", "rb") as f:
    artifacts = pickle.load(f)

model_artifact = {
    "model": best_model,
    "encoder": encoder,
    "features": X.columns.tolist(),
    "target": target
}
def preprocess_single_sample(raw_data):
    df = pd.DataFrame([raw_data])

    print("\n================ RAW INPUT ================")
    print(df)
    print("===========================================\n")


@app.route("/", methods = ["GET"])
