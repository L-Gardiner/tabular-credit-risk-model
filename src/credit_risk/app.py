"""Streamlit demo: a borrower form that returns a default probability and band.

Run with ``make run-app``. Requires a trained artifact (``make train``).
"""

from __future__ import annotations

import streamlit as st

from credit_risk import __version__
from credit_risk.config import MODEL_VERSION
from credit_risk.data import CODE_MAPS
from credit_risk.predict import PredictionRequest, load_model, predict

st.set_page_config(page_title="Credit risk demo", page_icon=":bank:")
st.title("Credit-risk default predictor")
st.caption(f"app v{__version__} · model v{MODEL_VERSION}")
st.info(
    "Public-benchmark demo on the UCI German Credit dataset. **Not a real "
    "credit-decision system** — see the README limitations.",
    icon=":material/warning:",
)

try:
    model = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()


def _opts(feature: str) -> list[str]:
    return list(CODE_MAPS[feature].values())


with st.form("borrower"):
    st.subheader("Loan & applicant details")
    col1, col2 = st.columns(2)
    with col1:
        duration_months = st.number_input("Duration (months)", 1, 120, 24)
        credit_amount = st.number_input("Credit amount (DM)", 1.0, 100_000.0, 3500.0, step=100.0)
        installment_rate = st.slider("Installment rate (% disposable income)", 1, 4, 2)
        age_years = st.number_input("Age (years)", 18, 120, 35)
        existing_credits = st.slider("Existing credits at bank", 1, 10, 1)
        num_dependents = st.slider("Number of dependents", 1, 10, 1)
        residence_since = st.slider("Years at residence (banded)", 1, 4, 2)
        checking_status = st.selectbox("Checking account", _opts("checking_status"))
        credit_history = st.selectbox("Credit history", _opts("credit_history"))
        purpose = st.selectbox("Purpose", _opts("purpose"))
    with col2:
        savings_status = st.selectbox("Savings", _opts("savings_status"))
        employment_since = st.selectbox("Employment since", _opts("employment_since"))
        personal_status_sex = st.selectbox("Personal status", _opts("personal_status_sex"))
        other_debtors = st.selectbox("Other debtors", _opts("other_debtors"))
        property_type = st.selectbox("Property", _opts("property_type"))
        other_installment_plans = st.selectbox(
            "Other installment plans", _opts("other_installment_plans")
        )
        housing = st.selectbox("Housing", _opts("housing"))
        job = st.selectbox("Job", _opts("job"))
        telephone = st.selectbox("Telephone", _opts("telephone"))
        foreign_worker = st.selectbox("Foreign worker", _opts("foreign_worker"))
    submitted = st.form_submit_button("Predict")

if submitted:
    # Build a dict and validate, so the form widgets' `str`/`int` values are
    # coerced/checked against the schema in one place.
    payload = {
        "duration_months": duration_months,
        "credit_amount": credit_amount,
        "installment_rate": installment_rate,
        "residence_since": residence_since,
        "age_years": age_years,
        "existing_credits": existing_credits,
        "num_dependents": num_dependents,
        "checking_status": checking_status,
        "credit_history": credit_history,
        "purpose": purpose,
        "savings_status": savings_status,
        "employment_since": employment_since,
        "personal_status_sex": personal_status_sex,
        "other_debtors": other_debtors,
        "property_type": property_type,
        "other_installment_plans": other_installment_plans,
        "housing": housing,
        "job": job,
        "telephone": telephone,
        "foreign_worker": foreign_worker,
    }
    result = predict(PredictionRequest.model_validate(payload), model=model)
    band_color = {"low": "green", "medium": "orange", "high": "red"}[result.risk_band]
    st.metric("Probability of default", f"{result.default_probability:.1%}")
    st.markdown(f"**Risk band:** :{band_color}[{result.risk_band.upper()}]")
    st.caption(
        f"Predicted class {result.prediction} at threshold {result.threshold:.2f} "
        f"(1 = likely default)."
    )
