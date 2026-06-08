
from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session
from fastapi import FastAPI, Request, Form
import numpy as np
import pandas as pd
from fastapi.staticfiles import StaticFiles
from src.api.schema import FraudInput
from src.api.utils import load_model, load_scaler
from src.services.dashboard_service import DashboardService
from src.database.session import get_db
from src.services.prediction_service import PredictionService
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request


app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0"
)
app.mount(
    "/static",
    StaticFiles(directory="src/static"),
    name="static"
)
templates = Jinja2Templates(directory="src/templates")
model = load_model()
scaler = load_scaler()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )
@app.get(
    "/dashboard",
    response_class=HTMLResponse
)
def dashboard(
    request: Request,
    db: Session = Depends(get_db)
):

    stats = (
        DashboardService
        .get_dashboard_stats(db)
    )

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "request": request,
            "stats": stats
        }
    )
@app.post("/predict-form", response_class=HTMLResponse)
def predict_form(
    request: Request,
    db: Session = Depends(get_db),

    Time: float = Form(...),
    Amount: float = Form(...),

    V1: float = Form(...),
    V2: float = Form(...),
    V3: float = Form(...),
    V4: float = Form(...),
    V5: float = Form(...),
    V6: float = Form(...),
    V7: float = Form(...),
    V8: float = Form(...),
    V9: float = Form(...),
    V10: float = Form(...),
    V11: float = Form(...),
    V12: float = Form(...),
    V13: float = Form(...),
    V14: float = Form(...),
    V15: float = Form(...),
    V16: float = Form(...),
    V17: float = Form(...),
    V18: float = Form(...),
    V19: float = Form(...),
    V20: float = Form(...),
    V21: float = Form(...),
    V22: float = Form(...),
    V23: float = Form(...),
    V24: float = Form(...),
    V25: float = Form(...),
    V26: float = Form(...),
    V27: float = Form(...),
    V28: float = Form(...)
):

    input_data = np.array([[
        Time,
        V1, V2, V3, V4,
        V5, V6, V7, V8,
        V9, V10, V11, V12,
        V13, V14, V15, V16,
        V17, V18, V19, V20,
        V21, V22, V23, V24,
        V25, V26, V27, V28,
        Amount
    ]])

    df = pd.DataFrame(
        input_data,
        columns=[
            "Time","V1","V2","V3","V4","V5","V6","V7",
            "V8","V9","V10","V11","V12","V13","V14",
            "V15","V16","V17","V18","V19","V20",
            "V21","V22","V23","V24","V25","V26",
            "V27","V28","Amount"
        ]
    )

    df["Amount"] = scaler.transform(
        df[["Amount"]]
    )

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    prediction_text = (
        "Fraud"
        if prediction == 1
        else "Not Fraud"
    )

    PredictionService.save_prediction(
        db=db,
        transaction_time=Time,
        amount=Amount,
        prediction=prediction_text,
        probability=float(probability)
    )

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "request": request,
            "prediction": prediction_text,
            "probability": round(probability * 100, 2)
        }
    )
@app.post("/predict")
def predict_fraud(
    data: FraudInput,
    db: Session = Depends(get_db)
):

    input_data = np.array([[
        data.Time,
        data.V1, data.V2, data.V3, data.V4,
        data.V5, data.V6, data.V7, data.V8,
        data.V9, data.V10, data.V11, data.V12,
        data.V13, data.V14, data.V15, data.V16,
        data.V17, data.V18, data.V19, data.V20,
        data.V21, data.V22, data.V23, data.V24,
        data.V25, data.V26, data.V27, data.V28,
        data.Amount
    ]])

    df = pd.DataFrame(
        input_data,
        columns=[
            "Time","V1","V2","V3","V4","V5","V6","V7",
            "V8","V9","V10","V11","V12","V13","V14",
            "V15","V16","V17","V18","V19","V20",
            "V21","V22","V23","V24","V25","V26",
            "V27","V28","Amount"
        ]
    )

    df["Amount"] = scaler.transform(
        df[["Amount"]]
    )

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    prediction_text = (
        "Fraud"
        if prediction == 1
        else "Not Fraud"
    )

    PredictionService.save_prediction(
        db=db,
        transaction_time=data.Time,
        amount=data.Amount,
        prediction=prediction_text,
        probability=float(probability)
    )

    return {
        "prediction": prediction_text,
        "fraud_probability": float(probability)
    }