from contextlib import asynccontextmanager
import io
import json
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd

from economics import evaluate_retention
from features import build_features
from predictor import predict_churn
from schemas import (
    BatchCustomerItem,
    BatchPredictionResponse,
    ChurnAssessment,
    CustomerInput,
    PortfolioSummary,
    PredictionResponse,
    QuadrantBreakdownItem,
    SegmentationAndAction,
    ValueAssessment,
)


# Paths for project folder, artifacts folder, and config file
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CONFIG_FILE = ARTIFACTS_DIR / "model_config.json"


# Runs once when the FastAPI app starts and cleans up when it stops
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Check that model_config.json exists before starting
    if not CONFIG_FILE.exists():
        raise RuntimeError(f"Missing model_config.json at {CONFIG_FILE}")

    # Load model configuration, thresholds, CLV settings, and retention playbook
    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        config = json.load(file)

    # Load all trained model pipelines listed in model_config.json
    loaded_models: Dict[str, Any] = {}
    for model_name, model_info in config.get("available_models", {}).items():
        pkl_path = BASE_DIR / model_info.get("artifact_path", f"artifacts/{model_name}_pipeline.pkl")
        if not pkl_path.exists():
            pkl_path = ARTIFACTS_DIR / f"{model_name}_pipeline.pkl"
        if not pkl_path.exists():
            raise RuntimeError(f"Missing model file for '{model_name}' at {pkl_path}")

        loaded_models[model_name] = joblib.load(pkl_path)

    if not loaded_models:
        raise RuntimeError("No models found in model_config.json")

    # Save config and loaded pipelines in app.state so routes can reuse them
    app.state.config = config
    app.state.models = loaded_models

    yield

    # Clear loaded models on shutdown
    app.state.models.clear()


# Create FastAPI app with startup/shutdown lifespan handler
app = FastAPI(
    title="BSAC Project 08 - Churn & CLV Retention API",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend apps (such as Streamlit or web UIs) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_nested_prediction(
    customer_id: str,
    model_name: str,
    prob: float,
    monthly_revenue: float,
    retention_info: Dict[str, Any],
    config: Dict[str, Any],
) -> PredictionResponse:
    churn_prob = float(prob)
    thresholds_cfg = config.get("thresholds", {})
    raw_threshold = retention_info.get(
        "decision_threshold",
        retention_info.get(
            "risk_threshold",
            thresholds_cfg.get(model_name, config.get("decision_threshold", 0.5)),
        ),
    )
    threshold = float(raw_threshold)

    will_churn_flag = retention_info.get("will_churn")
    if will_churn_flag in ("Yes", "No"):
        will_churn = will_churn_flag
    elif "is_high_risk" in retention_info:
        will_churn = "Yes" if bool(retention_info["is_high_risk"]) else "No"
    else:
        will_churn = "Yes" if churn_prob >= threshold else "No"

    risk_tier = retention_info.get(
        "risk_tier",
        "High-Risk" if will_churn == "Yes" else "Low-Risk",
    )

    clv_cfg = config.get("clv", {})
    margin_rate = float(clv_cfg.get("contribution_margin", clv_cfg.get("margin", 0.6)))
    monthly_contribution = float(
        retention_info.get("monthly_contribution", monthly_revenue * margin_rate)
    )
    horizon_months = int(
        retention_info.get("clv_horizon_months", clv_cfg.get("horizon_months", 24))
    )
    estimated_clv = float(
        retention_info.get("estimated_clv", retention_info.get("baseline_clv", 0.0))
    )

    clv_cutoff = retention_info.get("clv_cutoff", clv_cfg.get("clv_cutoff"))
    if "value_tier" in retention_info and retention_info["value_tier"] in ("High-Value", "Low-Value"):
        value_tier = retention_info["value_tier"]
    elif clv_cutoff is not None:
        value_tier = "High-Value" if estimated_clv >= float(clv_cutoff) else "Low-Value"
    else:
        value_tier = "High-Value"

    quadrant = str(
        retention_info.get(
            "segment_quadrant",
            retention_info.get("quadrant", f"{value_tier} / {risk_tier}"),
        )
    )
    recommended_action = str(
        retention_info.get("recommended_action", "Monitor Passively")
    )
    intervention_cost = float(retention_info.get("intervention_cost", 0.0))
    assumed_save_rate = float(retention_info.get("assumed_save_rate", 0.0))

    if "expected_retained_value" in retention_info:
        expected_retained_value = float(retention_info["expected_retained_value"])
    elif "post_intervention_clv" in retention_info:
        expected_retained_value = max(
            0.0, float(retention_info["post_intervention_clv"]) - estimated_clv
        )
    else:
        expected_retained_value = round(estimated_clv * assumed_save_rate, 2)

    expected_net_benefit = float(
        retention_info.get(
            "expected_net_benefit",
            expected_retained_value - intervention_cost,
        )
    )
    is_justified = retention_info.get(
        "is_economically_justified",
        "Yes" if expected_net_benefit > 0 else "No",
    )

    return PredictionResponse(
        customer_id=customer_id,
        model_used=model_name,
        churn_assessment=ChurnAssessment(
            churn_probability=round(churn_prob, 4),
            decision_threshold=round(threshold, 4),
            will_churn=will_churn,
            risk_tier=risk_tier,
        ),
        value_assessment=ValueAssessment(
            monthly_revenue=round(float(monthly_revenue), 2),
            monthly_contribution=round(monthly_contribution, 2),
            clv_horizon_months=max(1, horizon_months),
            estimated_clv=round(estimated_clv, 2),
            value_tier=value_tier,
        ),
        segmentation_and_action=SegmentationAndAction(
            segment_quadrant=quadrant,
            recommended_action=recommended_action,
            intervention_cost=round(max(0.0, intervention_cost), 2),
            assumed_save_rate=round(min(max(assumed_save_rate, 0.0), 1.0), 4),
            expected_retained_value=round(max(0.0, expected_retained_value), 2),
            expected_net_benefit=round(expected_net_benefit, 2),
            is_economically_justified="Yes" if is_justified == "Yes" else "No",
        ),
    )


# Helper function that runs feature engineering, prediction, and retention math on a DataFrame
def score_customers(
    df: pd.DataFrame,
    model_name: str,
    config: dict,
    models: dict,
) -> list[PredictionResponse]:
    if model_name not in models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model_name}'. Choose from: {list(models.keys())}",
        )

    if "customerID" in df.columns:
        ids = df["customerID"].astype(str).tolist()
    else:
        ids = [f"CUST-{i + 1:04d}" for i in range(len(df))]

    features_df = build_features(df)

    expected_cols = config["features"]["model_input_columns"]
    missing_cols = [col for col in expected_cols if col not in features_df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required feature columns: {missing_cols}",
        )

    model_input = features_df[expected_cols]
    pipeline = models[model_name]
    probabilities = predict_churn(pipeline, model_input)

    outputs: list[PredictionResponse] = []
    for index, prob in enumerate(probabilities):
        monthly_bill = float(features_df.iloc[index]["MonthlyCharges"])
        retention_info = evaluate_retention(
            churn_prob=float(prob),
            monthly_charges=monthly_bill,
            model_tier=model_name,
            config=config,
        )
        outputs.append(
            _build_nested_prediction(
                customer_id=ids[index],
                model_name=model_name,
                prob=float(prob),
                monthly_revenue=monthly_bill,
                retention_info=retention_info,
                config=config,
            )
        )

    return outputs


# Home endpoint returning a welcome message and currently loaded model keys
@app.get("/")
def home():
    models = getattr(app.state, "models", {})
    return {
        "message": "welcome to the Customer Churn & CLV Retention API",
        "loaded_models": list(models.keys()),
    }


# Simple health check to verify the API and models are ready
@app.get("/health")
def health():
    config = getattr(app.state, "config", {})
    models = getattr(app.state, "models", {})
    return {
        "status": "ok",
        "loaded_models": list(models.keys()),
        "default_model": config.get("active_model", "advanced"),
    }


# Returns saved model benchmark metrics, thresholds, and active model info
@app.get("/model-comparison")
def model_comparison():
    config = app.state.config
    return {
        "metadata": config.get("model_metadata", {}),
        "active_model": config.get("active_model", "advanced"),
        "available_models": config.get("available_models", {}),
        "thresholds": config.get("thresholds", {}),
    }


# Predicts churn and retention ROI for a single customer JSON payload
@app.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerInput):
    model_tier = customer.model_tier
    if model_tier not in app.state.models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model_tier}'. Choose from: {list(app.state.models.keys())}",
        )

    raw_df = pd.DataFrame([customer.model_dump()])
    features_df = build_features(raw_df)

    expected_cols = app.state.config["features"]["model_input_columns"]
    missing_cols = [col for col in expected_cols if col not in features_df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required feature columns: {missing_cols}",
        )

    model_input = features_df[expected_cols]
    pipeline = app.state.models[model_tier]
    churn_prob = float(predict_churn(pipeline, model_input)[0])

    monthly_revenue = float(features_df.iloc[0]["MonthlyCharges"])
    retention_info = evaluate_retention(
        churn_prob=churn_prob,
        monthly_charges=monthly_revenue,
        model_tier=model_tier,
        config=app.state.config,
    )

    return _build_nested_prediction(
        customer_id=customer.customerID or "CUST-001",
        model_name=model_tier,
        prob=churn_prob,
        monthly_revenue=monthly_revenue,
        retention_info=retention_info,
        config=app.state.config,
    )


QUADRANT_ORDER = [
    "High-Value / High-Risk",
    "High-Value / Low-Risk",
    "Low-Value / High-Risk",
    "Low-Value / Low-Risk",
]
REQUIRED_RAW_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


# Predicts churn and retention ROI for multiple customers from an uploaded CSV file
@app.post("/batch-predict", response_model=BatchPredictionResponse)
async def predict_batch(
    file: UploadFile = File(...),
    model_tier: str = Query(default="advanced", pattern="^(baseline|advanced)$"),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Could not read CSV file: {err}") from err

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    missing_fields = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_fields:
        raise HTTPException(
            status_code=422,
            detail={
                "message": f"Missing required field(s): {', '.join(missing_fields)}",
                "missing_fields": missing_fields,
            },
        )

    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].map(
            lambda val: "Yes"
            if val in (1, "1", "Yes", "yes", True)
            else ("No" if val in (0, "0", "No", "no", False) else val)
        )

    results = score_customers(df, model_tier, app.state.config, app.state.models)
    total_customers = len(results)

    churners = [item for item in results if item.churn_assessment.will_churn == "Yes"]
    predicted_churners_count = len(churners)
    overall_churn_rate_pct = (
        round((predicted_churners_count / total_customers) * 100, 2) if total_customers else 0.0
    )

    total_portfolio_clv = round(
        sum(item.value_assessment.estimated_clv for item in results), 2
    )
    total_clv_at_risk = round(
        sum(item.value_assessment.estimated_clv for item in churners), 2
    )
    customers_justified_for_outreach = sum(
        1 for item in results if item.segmentation_and_action.expected_net_benefit > 0
    )
    total_intervention_cost = round(
        sum(item.segmentation_and_action.intervention_cost for item in results), 2
    )
    total_expected_retained_value = round(
        sum(item.segmentation_and_action.expected_retained_value for item in results), 2
    )
    total_expected_net_benefit = round(
        sum(item.segmentation_and_action.expected_net_benefit for item in results), 2
    )

    portfolio_summary = PortfolioSummary(
        total_customers_evaluated=total_customers,
        predicted_churners_count=predicted_churners_count,
        overall_churn_rate_pct=overall_churn_rate_pct,
        total_portfolio_clv=total_portfolio_clv,
        total_clv_at_risk=total_clv_at_risk,
        customers_justified_for_outreach=customers_justified_for_outreach,
        total_intervention_cost=total_intervention_cost,
        total_expected_retained_value=total_expected_retained_value,
        total_expected_net_benefit=total_expected_net_benefit,
    )

    playbook = app.state.config.get("retention_playbook", {})
    quadrant_breakdown: list[QuadrantBreakdownItem] = []

    all_quadrants = list(
        dict.fromkeys(
            QUADRANT_ORDER + [item.segmentation_and_action.segment_quadrant for item in results]
        )
    )
    for quad in all_quadrants:
        group = [
            item for item in results if item.segmentation_and_action.segment_quadrant == quad
        ]
        count = len(group)
        avg_prob = (
            round(sum(item.churn_assessment.churn_probability for item in group) / count, 4)
            if count
            else 0.0
        )
        quad_clv = round(sum(item.value_assessment.estimated_clv for item in group), 2)
        quad_cost = round(
            sum(item.segmentation_and_action.intervention_cost for item in group), 2
        )
        quad_benefit = round(
            sum(item.segmentation_and_action.expected_net_benefit for item in group), 2
        )

        action = (
            group[0].segmentation_and_action.recommended_action
            if group
            else str(
                playbook.get(quad, {}).get(
                    "recommended_action", "No Intervention (Monitor Passively)"
                )
            )
        )

        quadrant_breakdown.append(
            QuadrantBreakdownItem(
                segment_quadrant=quad,
                customer_count=count,
                avg_churn_probability=avg_prob,
                total_clv=quad_clv,
                recommended_action=action,
                total_intervention_cost=quad_cost,
                expected_net_benefit=quad_benefit,
            )
        )

    customers = [
        BatchCustomerItem(
            customer_id=item.customer_id,
            churn_probability=item.churn_assessment.churn_probability,
            will_churn=item.churn_assessment.will_churn,
            estimated_clv=item.value_assessment.estimated_clv,
            segment_quadrant=item.segmentation_and_action.segment_quadrant,
            recommended_action=item.segmentation_and_action.recommended_action,
            expected_net_benefit=item.segmentation_and_action.expected_net_benefit,
        )
        for item in results
    ]

    return BatchPredictionResponse(
        portfolio_summary=portfolio_summary,
        quadrant_breakdown=quadrant_breakdown,
        customers=customers,
    )
