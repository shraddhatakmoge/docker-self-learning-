from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

from src.components.model_predict import load_model, model_predict

app = FastAPI()

model = load_model("models/model.pkl")


class HouseData(BaseModel):
    CRIM: float
    ZN: float
    INDUS: float
    CHAS: int
    NOX: float
    RM: float
    AGE: float
    DIS: float
    RAD: int
    TAX: float
    PTRATIO: float
    B: float
    LSTAT: float


@app.get("/")
def home():
    return {"message": "API is running"}


@app.post("/predict")
def predict(data: HouseData):

    input_df = pd.DataFrame([data.model_dump()])

    prediction = model_predict(model, input_df)

    return {
        "prediction": float(prediction[0])
    }