import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# ----------------------------
# Load saved objects
# ----------------------------
with open("models/stress_model.sav", "rb") as f:
    model = pickle.load(f)

with open("models/stress_scaler.sav", "rb") as f:
    scaler = pickle.load(f)

with open("models/feature_names.sav", "rb") as f:
    feature_names = pickle.load(f)

with open("models/stress_label_encoder.sav", "rb") as f:
    le = pickle.load(f)

# ----------------------------
# Test: Print loaded objects
# ----------------------------
print("Model:", model)
print("Scaler:", scaler)
print("Feature names:", feature_names)
print("Label classes:", le.classes_)