# src/predict.py
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import os

def load_sklearn_model(path):
    return joblib.load(path)

def load_ann(path):
    return load_model(path)

def predict_with_model(model, X):
    # X: DataFrame or 2D-array
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:,1]
    else:
        pred = model.predict(X)
        # keras model returns probabilities sometimes
        try:
            pred = pred.ravel()
        except:
            pass
        return pred
