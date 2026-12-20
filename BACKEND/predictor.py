import numpy as np
import pandas as pd


# Takes a loaded Scikit-Learn pipeline and the 24-column feature DataFrame,
# and returns a 1D array of churn probabilities (between 0.0 and 1.0)
def predict_churn(pipeline, features_df: pd.DataFrame) -> np.ndarray:
    # Return an empty float array if there are no customer rows to score
    if features_df is None or features_df.empty:
        return np.array([], dtype=float)

    # Run the full pipeline (ColumnTransformer 24 -> 35 features + classifier)
    # Index [:, 1] selects the probability of class 1 ("Yes" / churn)
    churn_probs = pipeline.predict_proba(features_df)[:, 1]

    # Convert to float array and clamp values strictly between 0.0 and 1.0
    safe_probs = np.clip(np.asarray(churn_probs, dtype=float), 0.0, 1.0)
    return safe_probs
