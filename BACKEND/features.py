import numpy as np
import pandas as pd

# 19 cleaned raw feature columns (excluding customerID and target Churn)
RAW_FEATURE_COLS = [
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

# 6 add-on service columns summed into total_addon_services
ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# All 24 columns expected before the pipeline's ColumnTransformer (24 -> 35 encoded features)
MODEL_FEATURE_COLS = RAW_FEATURE_COLS + [
    "avg_monthly_spend",
    "charge_diff_ratio",
    "total_addon_services",
    "is_month_to_month",
    "is_electronic_check",
]


# Helper to convert SeniorCitizen values (0/1 or Yes/No) into consistent "Yes"/"No" strings
def _clean_senior_series(series: pd.Series) -> pd.Series:
    def map_val(val):
        if isinstance(val, bool):
            return "Yes" if val else "No"
        if val in (1, "1"):
            return "Yes"
        if val in (0, "0"):
            return "No"
        if isinstance(val, str):
            lowered = val.strip().lower()
            if lowered == "yes":
                return "Yes"
            if lowered == "no":
                return "No"
        return val

    return series.map(map_val)


# Builds all 24 cleaned + custom-engineered features from raw customer DataFrame
def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    # Work on a copy so caller DataFrames are not mutated unexpectedly
    df = raw_df.copy()

    # 1. Clean numeric fields (TotalCharges may have blanks/spaces in Telco CSVs)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 2. Clean SeniorCitizen and trim whitespace on string columns
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = _clean_senior_series(df["SeniorCitizen"])

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # Restore NaN where TotalCharges was missing/blank so imputer handles it cleanly
    df.loc[raw_df["TotalCharges"].isna() if "TotalCharges" in raw_df.columns else False, "TotalCharges"] = np.nan
    if "TotalCharges" in raw_df.columns and raw_df["TotalCharges"].dtype == object:
        blank_mask = raw_df["TotalCharges"].astype(str).str.strip().isin(["", "nan", "NaN", "None", "null"])
        df.loc[blank_mask, "TotalCharges"] = np.nan

    # 3. Engineered feature 1: average monthly spend over tenure (fallback to MonthlyCharges if tenure == 0)
    safe_tenure = df["tenure"].replace(0, np.nan)
    avg_spend = df["TotalCharges"] / safe_tenure
    df["avg_monthly_spend"] = avg_spend.fillna(df["MonthlyCharges"])

    # 4. Engineered feature 2: relative difference between current monthly charge and average spend
    denom = df["avg_monthly_spend"].abs() + 1e-6
    df["charge_diff_ratio"] = (df["MonthlyCharges"] - df["avg_monthly_spend"]) / denom

    # 5. Engineered feature 3: count of active add-on services ("Yes")
    addon_matrix = pd.DataFrame(
        {col: (df[col] == "Yes").astype(int) for col in ADDON_SERVICE_COLS if col in df.columns},
        index=df.index,
    )
    df["total_addon_services"] = addon_matrix.sum(axis=1) if not addon_matrix.empty else 0

    # 6. Engineered feature 4: binary flag for month-to-month contract
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)

    # 7. Engineered feature 5: binary flag for electronic check payment method
    df["is_electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)

    # Return only the 24 model feature columns in deterministic order(19+5(custom data))
    return df[MODEL_FEATURE_COLS]
