"""Data loading, decoding, validation and splitting for the German Credit dataset.

The raw dataset (`german.data`) uses coded categorical values (``A11``, ``A34`` ...).
We decode those into concise human-readable labels so that the feature schema,
EDA, API and Streamlit demo are all self-documenting. Raw data is never committed;
:func:`download` fetches it on demand (see ``data/README.md``).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Literal, cast

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

TARGET = "default"

# Column order of the raw space-separated `german.data` file (20 features + target).
RAW_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_since",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property_type",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "telephone",
    "foreign_worker",
    "credit_risk",  # raw target: 1 = good, 2 = bad
]

# Map each coded categorical value to a concise, readable label.
CODE_MAPS: dict[str, dict[str, str]] = {
    "checking_status": {
        "A11": "<0 DM",
        "A12": "0-200 DM",
        "A13": ">=200 DM",
        "A14": "no account",
    },
    "credit_history": {
        "A30": "none/paid",
        "A31": "all paid (this bank)",
        "A32": "existing paid",
        "A33": "past delay",
        "A34": "critical/other",
    },
    "purpose": {
        "A40": "car (new)",
        "A41": "car (used)",
        "A42": "furniture/equipment",
        "A43": "radio/tv",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A48": "retraining",
        "A49": "business",
        "A410": "other",
    },
    "savings_status": {
        "A61": "<100 DM",
        "A62": "100-500 DM",
        "A63": "500-1000 DM",
        "A64": ">=1000 DM",
        "A65": "unknown/none",
    },
    "employment_since": {
        "A71": "unemployed",
        "A72": "<1 yr",
        "A73": "1-4 yrs",
        "A74": "4-7 yrs",
        "A75": ">=7 yrs",
    },
    "personal_status_sex": {
        "A91": "male div/sep",
        "A92": "female div/sep/mar",
        "A93": "male single",
        "A94": "male mar/wid",
        "A95": "female single",
    },
    "other_debtors": {
        "A101": "none",
        "A102": "co-applicant",
        "A103": "guarantor",
    },
    "property_type": {
        "A121": "real estate",
        "A122": "life insurance",
        "A123": "car/other",
        "A124": "unknown/none",
    },
    "other_installment_plans": {
        "A141": "bank",
        "A142": "stores",
        "A143": "none",
    },
    "housing": {
        "A151": "rent",
        "A152": "own",
        "A153": "for free",
    },
    "job": {
        "A171": "unemployed/unskilled non-res",
        "A172": "unskilled resident",
        "A173": "skilled",
        "A174": "management/self-employed",
    },
    "telephone": {
        "A191": "none",
        "A192": "yes",
    },
    "foreign_worker": {
        "A201": "yes",
        "A202": "no",
    },
}

CATEGORICAL_FEATURES = list(CODE_MAPS.keys())
NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age_years",
    "existing_credits",
    "num_dependents",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class BorrowerFeatures(BaseModel):
    """Validated input schema for one loan application.

    Categorical fields use ``Literal`` types so invalid categories are rejected at
    the API boundary and surface clearly in the OpenAPI docs.
    """

    duration_months: int = Field(..., gt=0, le=120, description="Loan duration in months.")
    credit_amount: float = Field(..., gt=0, description="Requested credit amount (DM).")
    installment_rate: int = Field(
        ..., ge=1, le=4, description="Installment as % of disposable income."
    )
    residence_since: int = Field(
        ..., ge=1, le=4, description="Years at current residence (banded 1-4)."
    )
    age_years: int = Field(..., ge=18, le=120, description="Applicant age in years.")
    existing_credits: int = Field(..., ge=1, le=10, description="Existing credits at this bank.")
    num_dependents: int = Field(
        ..., ge=1, le=10, description="People liable to provide maintenance for."
    )

    checking_status: Literal["<0 DM", "0-200 DM", ">=200 DM", "no account"]
    credit_history: Literal[
        "none/paid", "all paid (this bank)", "existing paid", "past delay", "critical/other"
    ]
    purpose: Literal[
        "car (new)",
        "car (used)",
        "furniture/equipment",
        "radio/tv",
        "domestic appliances",
        "repairs",
        "education",
        "retraining",
        "business",
        "other",
    ]
    savings_status: Literal["<100 DM", "100-500 DM", "500-1000 DM", ">=1000 DM", "unknown/none"]
    employment_since: Literal["unemployed", "<1 yr", "1-4 yrs", "4-7 yrs", ">=7 yrs"]
    personal_status_sex: Literal[
        "male div/sep", "female div/sep/mar", "male single", "male mar/wid", "female single"
    ]
    other_debtors: Literal["none", "co-applicant", "guarantor"]
    property_type: Literal["real estate", "life insurance", "car/other", "unknown/none"]
    other_installment_plans: Literal["bank", "stores", "none"]
    housing: Literal["rent", "own", "for free"]
    job: Literal[
        "unemployed/unskilled non-res", "unskilled resident", "skilled", "management/self-employed"
    ]
    telephone: Literal["none", "yes"]
    foreign_worker: Literal["yes", "no"]

    def to_frame(self) -> pd.DataFrame:
        """Return a single-row DataFrame with columns in canonical feature order."""
        frame = pd.DataFrame([self.model_dump()])
        return cast("pd.DataFrame", frame[FEATURE_COLUMNS])


def download(dest: str | Path = "data/raw/german.data") -> Path:
    """Download the raw German Credit data file if not already present."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, dest)  # noqa: S310 - fixed, trusted UCI URL
    return dest


def load_raw(path: str | Path = "data/raw/german.data") -> pd.DataFrame:
    """Load and decode the dataset into a tidy, human-readable DataFrame.

    Downloads the file on first use. The returned frame has decoded categorical
    labels, the numeric features, and a binary ``default`` target (1 = bad credit).
    """
    path = download(path)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)

    for column, mapping in CODE_MAPS.items():
        df[column] = cast("pd.Series", df[column]).map(mapping)

    # Raw target: 1 = good, 2 = bad -> model target: 1 = default (bad), 0 = good.
    df[TARGET] = (df["credit_risk"] == 2).astype(int)
    df = df.drop(columns=["credit_risk"])
    return cast("pd.DataFrame", df[FEATURE_COLUMNS + [TARGET]])


class Splits(BaseModel):
    """Container for stratified train/validation/test feature/target splits."""

    model_config = {"arbitrary_types_allowed": True}

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def make_splits(df: pd.DataFrame, random_state: int = 42) -> Splits:
    """Stratified 60/20/20 train/validation/test split with a fixed seed."""
    x = df[FEATURE_COLUMNS]
    y = df[TARGET]

    x_train, x_tmp, y_train, y_tmp = train_test_split(
        x, y, test_size=0.4, stratify=y, random_state=random_state
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=random_state
    )
    return Splits(
        X_train=cast("pd.DataFrame", x_train),
        X_val=cast("pd.DataFrame", x_val),
        X_test=cast("pd.DataFrame", x_test),
        y_train=cast("pd.Series", y_train),
        y_val=cast("pd.Series", y_val),
        y_test=cast("pd.Series", y_test),
    )
