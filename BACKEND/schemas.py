import math
from typing import Annotated, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# Reusable constrained field types for raw Telco schema rules and outputs
YesNoFlag = Annotated[
    Literal["Yes", "No"],
    Field(description="Must be 'Yes' or 'No'"),
]

PhoneAddonFlag = Annotated[
    Literal["Yes", "No", "No phone service"],
    Field(description="Must be 'Yes', 'No', or 'No phone service'"),
]

InternetAddonFlag = Annotated[
    Literal["Yes", "No", "No internet service"],
    Field(description="Must be 'Yes', 'No', or 'No internet service'"),
]

TenureMonths = Annotated[
    int,
    Field(ge=0, le=120, description="Tenure in months (0 to 120)"),
]

MonthlyChargeAmount = Annotated[
    float,
    Field(ge=0.0, description="Monthly charge amount (non-negative)"),
]

ProbabilityValue = Annotated[
    float,
    Field(ge=0.0, le=1.0, description="Probability between 0.0 and 1.0"),
]

PercentageValue = Annotated[
    float,
    Field(ge=0.0, le=100.0, description="Percentage value between 0.0 and 100.0"),
]

CurrencyAmount = Annotated[
    float,
    Field(description="Dollar amount in USD"),
]

NonNegativeCurrency = Annotated[
    float,
    Field(ge=0.0, description="Non-negative dollar amount in USD"),
]

PositiveInt = Annotated[
    int,
    Field(gt=0, description="Positive integer count/horizon"),
]

CountValue = Annotated[
    int,
    Field(ge=0, description="Non-negative count"),
]

NonEmptyText = Annotated[
    str,
    Field(min_length=1, description="Non-empty string"),
]

RiskTierType = Annotated[
    Literal["High-Risk", "Low-Risk"],
    Field(description="Customer churn risk tier"),
]

ValueTierType = Annotated[
    Literal["High-Value", "Low-Value"],
    Field(description="Customer CLV tier"),
]


# 1. Request schema for single-customer prediction (/predict)
class CustomerInput(BaseModel):
    customerID: Annotated[
        Optional[str],
        Field(default="CUST-001", min_length=1, max_length=64, description="Customer ID"),
    ]
    model_tier: Annotated[
        Literal["baseline", "advanced"],
        Field(default="advanced", description="Model pipeline to run: 'baseline' or 'advanced'"),
    ]

    gender: Annotated[
        Literal["Male", "Female"],
        Field(description="Customer gender ('Male' or 'Female')"),
    ]
    SeniorCitizen: Annotated[
        str | int,
        Field(description="Senior citizen flag: 0/1 or 'No'/'Yes'"),
    ]
    Partner: YesNoFlag
    Dependents: YesNoFlag

    tenure: TenureMonths
    Contract: Annotated[
        Literal["Month-to-month", "One year", "Two year"],
        Field(description="Contract term type"),
    ]
    PaperlessBilling: YesNoFlag
    PaymentMethod: Annotated[
        Literal[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        Field(description="Customer payment method"),
    ]
    MonthlyCharges: MonthlyChargeAmount
    TotalCharges: Annotated[
        Optional[float | str],
        Field(default=None, description="Cumulative charges (blank/None allowed for new customers)"),
    ]

    PhoneService: YesNoFlag
    MultipleLines: PhoneAddonFlag
    InternetService: Annotated[
        Literal["DSL", "Fiber optic", "No"],
        Field(description="Internet service type"),
    ]
    OnlineSecurity: InternetAddonFlag
    OnlineBackup: InternetAddonFlag
    DeviceProtection: InternetAddonFlag
    TechSupport: InternetAddonFlag
    StreamingTV: InternetAddonFlag
    StreamingMovies: InternetAddonFlag

    @field_validator("customerID", mode="before")
    @classmethod
    def clean_customer_id(cls, value):
        if value is None:
            return "CUST-001"
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("customerID cannot be empty or whitespace")
        return cleaned

    @field_validator("SeniorCitizen", mode="before")
    @classmethod
    def normalize_senior_citizen(cls, value):
        if isinstance(value, bool):
            raise ValueError("SeniorCitizen must be 0, 1, 'Yes', or 'No' (boolean not allowed)")
        if value in (1, "1"):
            return "Yes"
        if value in (0, "0"):
            return "No"
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "yes":
                return "Yes"
            if lowered == "no":
                return "No"
        raise ValueError("SeniorCitizen must be 0, 1, 'Yes', or 'No'")

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def normalize_total_charges(cls, value):
        if value is None:
            return None
        if isinstance(value, str):
            trimmed = value.strip()
            if trimmed == "" or trimmed.lower() in {"na", "nan", "none", "null"}:
                return None
            try:
                amount = float(trimmed)
            except ValueError as err:
                raise ValueError("TotalCharges must be a valid number or blank") from err
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            amount = float(value)
        else:
            raise ValueError("TotalCharges must be a number, string, or None")

        if math.isnan(amount) or math.isinf(amount):
            return None
        if amount < 0.0:
            raise ValueError("TotalCharges cannot be negative")
        return amount


# 2. Nested sub-schemas and response schema for single-customer prediction (/predict)
class ChurnAssessment(BaseModel):
    churn_probability: ProbabilityValue
    decision_threshold: ProbabilityValue
    will_churn: YesNoFlag
    risk_tier: RiskTierType


class ValueAssessment(BaseModel):
    monthly_revenue: NonNegativeCurrency
    monthly_contribution: NonNegativeCurrency
    clv_horizon_months: PositiveInt
    estimated_clv: NonNegativeCurrency
    value_tier: ValueTierType


class SegmentationAndAction(BaseModel):
    segment_quadrant: NonEmptyText
    recommended_action: NonEmptyText
    intervention_cost: NonNegativeCurrency
    assumed_save_rate: ProbabilityValue
    expected_retained_value: NonNegativeCurrency
    expected_net_benefit: CurrencyAmount
    is_economically_justified: YesNoFlag

    @field_validator("segment_quadrant", "recommended_action", mode="before")
    @classmethod
    def strip_non_empty(cls, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Field must be a non-empty string")
        return value.strip()


class PredictionResponse(BaseModel):
    customer_id: NonEmptyText
    model_used: Annotated[Literal["baseline", "advanced"], Field()]
    churn_assessment: Annotated[ChurnAssessment, Field()]
    value_assessment: Annotated[ValueAssessment, Field()]
    segmentation_and_action: Annotated[SegmentationAndAction, Field()]

    @field_validator("customer_id", mode="before")
    @classmethod
    def clean_response_customer_id(cls, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("customer_id cannot be empty or whitespace")
        return value.strip()


# 3. Portfolio-level summary schema for CSV batch predictions (/batch-predict)
class PortfolioSummary(BaseModel):
    total_customers_evaluated: CountValue
    predicted_churners_count: CountValue
    overall_churn_rate_pct: PercentageValue
    total_portfolio_clv: CurrencyAmount
    total_clv_at_risk: CurrencyAmount
    customers_justified_for_outreach: CountValue
    total_intervention_cost: NonNegativeCurrency
    total_expected_retained_value: CurrencyAmount
    total_expected_net_benefit: CurrencyAmount


# 4. Segment quadrant breakdown row schema for batch predictions
class QuadrantBreakdownItem(BaseModel):
    segment_quadrant: NonEmptyText
    customer_count: CountValue
    avg_churn_probability: ProbabilityValue
    total_clv: CurrencyAmount
    recommended_action: NonEmptyText
    total_intervention_cost: NonNegativeCurrency
    expected_net_benefit: CurrencyAmount


# 5. Per-customer item schema inside batch predictions
class BatchCustomerItem(BaseModel):
    customer_id: NonEmptyText
    churn_probability: ProbabilityValue
    will_churn: YesNoFlag
    estimated_clv: CurrencyAmount
    segment_quadrant: NonEmptyText
    recommended_action: NonEmptyText
    expected_net_benefit: CurrencyAmount


# 6. Top-level response schema for CSV batch predictions (/batch-predict)
class BatchPredictionResponse(BaseModel):
    portfolio_summary: Annotated[PortfolioSummary, Field()]
    quadrant_breakdown: Annotated[List[QuadrantBreakdownItem], Field()]
    customers: Annotated[List[BatchCustomerItem], Field()]
