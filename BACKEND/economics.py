from typing import Any, Dict


# Computes discounted contribution CLV over the configured horizon
def calculate_clv(
    monthly_charges: float,
    churn_prob: float,
    clv_settings: Dict[str, Any],
) -> float:
    # Read CLV parameters from config (with defaults if any key is missing)
    months_horizon = int(clv_settings.get("horizon_months", 24))
    gross_margin = float(clv_settings.get("gross_margin_rate", 0.65))
    servicing_cost = float(clv_settings.get("monthly_servicing_cost", 5.0))
    annual_discount = float(clv_settings.get("annual_discount_rate", 0.10))
    prob_horizon = float(clv_settings.get("probability_horizon_months", 12))

    # Convert annual discount rate to monthly discount rate
    monthly_discount = (1.0 + annual_discount) ** (1.0 / 12.0) - 1.0

    # Clamp churn probability to [0.0, 1.0] and convert to monthly churn rate
    safe_prob = min(max(float(churn_prob), 0.0), 1.0)
    monthly_churn = 1.0 - ((1.0 - safe_prob) ** (1.0 / prob_horizon))
    monthly_churn = min(max(monthly_churn, 0.0), 1.0)

    # Monthly net contribution margin after subtracting servicing cost
    monthly_margin = (float(monthly_charges) * gross_margin) - servicing_cost

    # Sum discounted expected cash flows across each month
    clv_total = 0.0
    for month_num in range(1, months_horizon + 1):
        discount_factor = ((1.0 - monthly_churn) / (1.0 + monthly_discount)) ** month_num
        clv_total += monthly_margin * discount_factor

    return round(float(clv_total), 2)


# Evaluates risk status, CLV quadrant, recommended action, and expected net benefit
def evaluate_retention(
    churn_prob: float,
    monthly_charges: float,
    model_tier: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    # 1. Get threshold for the selected model ("baseline" or "advanced") and CLV cutoff
    model_details = config.get("available_models", {}).get(model_tier, {})
    risk_threshold = float(
        model_details.get("optimal_threshold", config.get("thresholds", {}).get("risk_cutoff", 0.315))
    )
    clv_cutoff = float(config.get("thresholds", {}).get("clv_cutoff", 530.19))

    # 2. Check high-risk flag and calculate baseline CLV
    is_high_risk = bool(churn_prob >= risk_threshold)
    clv_settings = config.get("clv_assumptions", {})
    baseline_clv = calculate_clv(
        monthly_charges=monthly_charges,
        churn_prob=churn_prob,
        clv_settings=clv_settings,
    )
    is_high_value = bool(baseline_clv >= clv_cutoff)

    # 3. Determine quadrant label (Value / Risk)
    value_tag = "High-Value" if is_high_value else "Low-Value"
    risk_tag = "High-Risk" if is_high_risk else "Low-Risk"
    quadrant = f"{value_tag} / {risk_tag}"

    # 4. Look up retention playbook rule for this quadrant
    playbook = config.get("retention_playbook", {})
    rule = playbook.get(
        quadrant,
        {
            "recommended_action": "No Intervention (Monitor Passively)",
            "contact_cost": 0.0,
            "offer_cost": 0.0,
            "assumed_save_rate": 0.0,
        },
    )

    contact_cost = float(rule.get("contact_cost", 0.0))
    offer_cost = float(rule.get("offer_cost", 0.0))
    save_rate = float(rule.get("assumed_save_rate", 0.0))
    intervention_cost = round(contact_cost + offer_cost, 2)

    # 5. Estimate post-intervention CLV after applying assumed save rate to churn risk
    new_churn_prob = max(0.0, churn_prob * (1.0 - save_rate))
    post_intervention_clv = calculate_clv(
        monthly_charges=monthly_charges,
        churn_prob=new_churn_prob,
        clv_settings=clv_settings,
    )

    # 6. Expected net benefit = CLV gain minus cost of retention action
    clv_gain = post_intervention_clv - baseline_clv
    expected_net_benefit = round(clv_gain - intervention_cost, 2)

    return {
        "churn_probability": round(float(churn_prob), 4),
        "risk_threshold": round(risk_threshold, 4),
        "is_high_risk": is_high_risk,
        "baseline_clv": baseline_clv,
        "post_intervention_clv": post_intervention_clv,
        "clv_cutoff": round(clv_cutoff, 2),
        "quadrant": quadrant,
        "recommended_action": str(rule.get("recommended_action", "Monitor Passively")),
        "intervention_cost": intervention_cost,
        "expected_net_benefit": expected_net_benefit,
    }
