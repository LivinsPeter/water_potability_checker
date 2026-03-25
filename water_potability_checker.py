import joblib

model = joblib.load("water_quality_model.pkl")
scaler = joblib.load("scaler.pkl")
import numpy as np

sample = np.array([[7.0, 200, 20000, 7.0, 300, 500, 15, 70, 4]])
sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)

print(prediction)