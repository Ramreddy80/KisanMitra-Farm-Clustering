"""
KisanMitra - Member 3: Farm / Agricultural Condition Clustering Module

Provides `predict_cluster(input_data)` to classify soil and weather inputs
into one of 7 K-Means agricultural condition clusters trained on the Kaggle
Crop Recommendation dataset.

Note: Clusters represent measured soil-and-weather condition profiles only,
not individual farms or geographic regions.
"""

from pathlib import Path
from typing import Any, Dict, List, Union

import joblib
import pandas as pd

FEATURE_COLS: List[str] = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

# Training-set medians used as a fallback if any input feature is missing/NaN
TRAINING_MEDIANS: Dict[str, float] = {
    "N": 37.0,
    "P": 51.0,
    "K": 32.0,
    "temperature": 25.599,
    "humidity": 80.473,
    "ph": 6.425,
    "rainfall": 94.868,
}

# Measured cluster profiles (k=7, KMeans random_state=42, n_init=20)
CLUSTER_PROFILES: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "Warm Low-Rainfall Neutral-pH Conditions",
        "averages": {
            "N": 28.15,
            "P": 56.98,
            "K": 22.57,
            "temperature": 28.90,
            "humidity": 70.69,
            "ph": 7.11,
            "rainfall": 61.91,
        },
        "explanation": (
            "Characterized by low nitrogen (avg 28.15), moderate phosphorus (avg 56.98), "
            "low potassium (avg 22.57), warm temperatures (avg 28.90 C), moderate-high "
            "humidity (avg 70.69%), neutral-to-slightly-alkaline soil pH (avg 7.11), and "
            "the lowest rainfall among all clusters (avg 61.91 mm). Represents a "
            "soil-and-weather condition profile rather than a specific farm or region."
        ),
    },
    1: {
        "name": "High-Rainfall Humid Nitrogen-Rich Conditions",
        "averages": {
            "N": 78.59,
            "P": 44.60,
            "K": 38.53,
            "temperature": 25.99,
            "humidity": 77.21,
            "ph": 6.65,
            "rainfall": 195.38,
        },
        "explanation": (
            "Characterized by high nitrogen (avg 78.59), moderate phosphorus (avg 44.60) "
            "and potassium (avg 38.53), warm temperatures (avg 25.99 C), high humidity "
            "(avg 77.21%), near-neutral soil pH (avg 6.65), and the highest rainfall among "
            "all clusters (avg 195.38 mm). Represents a soil-and-weather condition "
            "profile rather than a specific farm or region."
        ),
    },
    2: {
        "name": "High-Nitrogen Humid Moderate-Rainfall Conditions",
        "averages": {
            "N": 99.20,
            "P": 42.06,
            "K": 38.06,
            "temperature": 25.66,
            "humidity": 80.03,
            "ph": 6.42,
            "rainfall": 71.17,
        },
        "explanation": (
            "Characterized by the highest nitrogen levels (avg 99.20), moderate "
            "phosphorus (avg 42.06) and potassium (avg 38.06), warm temperatures "
            "(avg 25.66 C), high humidity (avg 80.03%), slightly acidic soil pH "
            "(avg 6.42), and low-to-moderate rainfall (avg 71.17 mm). Represents a "
            "soil-and-weather condition profile rather than a specific farm or region."
        ),
    },
    3: {
        "name": "Very High Phosphorus-Potassium Humid Conditions",
        "averages": {
            "N": 21.99,
            "P": 133.38,
            "K": 200.00,
            "temperature": 23.24,
            "humidity": 87.10,
            "ph": 5.98,
            "rainfall": 91.13,
        },
        "explanation": (
            "Characterized by low nitrogen (avg 21.99) paired with very high phosphorus "
            "(avg 133.38) and very high potassium (avg 200.00), mild-warm temperatures "
            "(avg 23.24 C), very high humidity (avg 87.10%), moderately acidic soil pH "
            "(avg 5.98), and moderate rainfall (avg 91.13 mm). Represents a "
            "soil-and-weather condition profile rather than a specific farm or region."
        ),
    },
    4: {
        "name": "Very Humid Low-NPK High-Moisture Conditions",
        "averages": {
            "N": 20.05,
            "P": 17.92,
            "K": 27.77,
            "temperature": 23.66,
            "humidity": 92.29,
            "ph": 6.44,
            "rainfall": 131.46,
        },
        "explanation": (
            "Characterized by the lowest nitrogen (avg 20.05) and lowest phosphorus "
            "(avg 17.92), low potassium (avg 27.77), mild-warm temperatures (avg 23.66 C), "
            "the highest humidity among all clusters (avg 92.29%), slightly acidic soil "
            "pH (avg 6.44), and moderately high rainfall (avg 131.46 mm). Represents a "
            "soil-and-weather condition profile rather than a specific farm or region."
        ),
    },
    5: {
        "name": "Cool Dry Low-Humidity Moderate-PK Conditions",
        "averages": {
            "N": 29.52,
            "P": 67.62,
            "K": 47.04,
            "temperature": 19.53,
            "humidity": 22.07,
            "ph": 6.50,
            "rainfall": 96.50,
        },
        "explanation": (
            "Characterized by low nitrogen (avg 29.52), moderately high phosphorus "
            "(avg 67.62) and moderate potassium (avg 47.04), the coolest temperatures "
            "(avg 19.53 C), the lowest humidity among all clusters (avg 22.07%), "
            "near-neutral soil pH (avg 6.50), and moderate rainfall (avg 96.50 mm). "
            "Represents a soil-and-weather condition profile rather than a specific farm "
            "or region."
        ),
    },
    6: {
        "name": "Hot Acidic Moderate-Humidity Conditions",
        "averages": {
            "N": 20.26,
            "P": 45.55,
            "K": 24.50,
            "temperature": 29.82,
            "humidity": 49.94,
            "ph": 5.42,
            "rainfall": 102.79,
        },
        "explanation": (
            "Characterized by low nitrogen (avg 20.26), moderate phosphorus (avg 45.55), "
            "low potassium (avg 24.50), the warmest temperatures (avg 29.82 C), "
            "moderate-low humidity (avg 49.94%), the most acidic soil pH (avg 5.42), "
            "and moderate rainfall (avg 102.79 mm). Represents a soil-and-weather "
            "condition profile rather than a specific farm or region."
        ),
    },
}

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL_PATH = _PROJECT_ROOT / "models" / "cluster_model.pkl"
_DEFAULT_SCALER_PATH = _PROJECT_ROOT / "models" / "cluster_scaler.pkl"

_KEY_ALIASES = {
    "n": "N",
    "p": "P",
    "k": "K",
    "temperature": "temperature",
    "temp": "temperature",
    "humidity": "humidity",
    "ph": "ph",
    "rainfall": "rainfall",
}


def _load_artifacts(
    model_path: Path = _DEFAULT_MODEL_PATH,
    scaler_path: Path = _DEFAULT_SCALER_PATH,
):
    if not scaler_path.exists():
        raise FileNotFoundError(f"Saved scaler not found at {scaler_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Saved K-Means model not found at {model_path}")
    scaler = joblib.load(scaler_path)
    model = joblib.load(model_path)
    return scaler, model


def _prepare_dataframe(input_data: Union[Dict[str, Any], pd.DataFrame]) -> pd.DataFrame:
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        if input_data.empty:
            raise ValueError("Input DataFrame is empty.")
        df = input_data.copy()
    else:
        raise TypeError(
            "input_data must be a dictionary or a pandas DataFrame."
        )

    # Normalize column aliases (e.g., 'pH' -> 'ph', 'n' -> 'N')
    rename_map = {}
    for col in df.columns:
        canonical = _KEY_ALIASES.get(str(col).strip().lower())
        if canonical and canonical not in df.columns:
            rename_map[col] = canonical
    if rename_map:
        df = df.rename(columns=rename_map)

    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature(s): {missing_cols}")

    df_features = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    df_features = df_features.fillna(TRAINING_MEDIANS)
    return df_features


def predict_cluster(
    input_data: Union[Dict[str, Any], pd.DataFrame],
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Predict the agricultural condition cluster for soil and weather input data.

    Parameters
    ----------
    input_data : dict or pd.DataFrame
        Soil and weather measurements containing N, P, K, temperature,
        humidity, ph (or pH), and rainfall.

    Returns
    -------
    dict or list of dict
        For a single dictionary or single-row DataFrame, returns a dictionary with:
        - 'cluster_id': int
        - 'cluster_profile': str
        - 'explanation': str
        - 'cluster_averages': dict of measured cluster feature averages
        For a multi-row DataFrame, returns a list of such dictionaries.
    """
    is_single_dict = isinstance(input_data, dict)
    df_prepared = _prepare_dataframe(input_data)
    scaler, model = _load_artifacts()

    X_scaled = scaler.transform(df_prepared)
    cluster_ids = model.predict(X_scaled)

    results: List[Dict[str, Any]] = []
    for cid in cluster_ids:
        cid_int = int(cid)
        profile = CLUSTER_PROFILES[cid_int]
        results.append(
            {
                "cluster_id": cid_int,
                "cluster_profile": profile["name"],
                "explanation": profile["explanation"],
                "cluster_averages": profile["averages"],
            }
        )

    if is_single_dict or len(results) == 1:
        return results[0]
    return results
