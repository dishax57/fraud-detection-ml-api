from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load model
model = joblib.load('models/best_model.pkl')


@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


from pydantic import BaseModel
from typing import List

class Transaction(BaseModel):
    data: List[float]

@app.post("/predict")
def predict(input_data: Transaction):
    data = np.array(input_data.data).reshape(1, -1)
    prediction = model.predict(data)

    return {
        "prediction": int(prediction[0]),
        "result": "Fraud" if prediction[0] == 1 else "Not Fraud"
    }
    data = np.array(data).reshape(1, -1)
    prediction = model.predict(data)

    return {
        "prediction": int(prediction[0]),
        "result": "Fraud" if prediction[0] == 1 else "Not Fraud"
    }