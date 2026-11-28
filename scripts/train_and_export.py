"""Train the Flight Price RandomForestRegressor and export artifacts for web & parity tests.

Reproduces the preprocessing and encoding pipeline from
`flight_prediction_shan_singh (1).py` on `data/Data_Train.xlsx`.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "data" / "Data_Train.xlsx"
TEST_PATH = ROOT_DIR / "data" / "Test_set (1).xlsx"
MODEL_PKL_PATH = ROOT_DIR / "models" / "rf_flight.pkl"
MODEL_JSON_PATH = ROOT_DIR / "public" / "model" / "flight_model.json"
PARITY_CASES_PATH = ROOT_DIR / "tests" / "parity_cases.json"

STOP_MAPPING: dict[str, int] = {
    "non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
    "4 stops": 4,
}


def preprocess_duration(value: str) -> str:
    """Normalize duration string so both hours ('h') and minutes ('m') are present."""
    text = str(value).strip()
    if "h" not in text:
        text = f"0h {text}"
    elif "m" not in text:
        text = f"{text} 0m"
    return text


def prepare_training_dataframe(train_path: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Load, clean, and encode `Data_Train.xlsx` following the reference ML script."""
    raw_df = pd.read_excel(train_path, engine="openpyxl").dropna().copy()

    # Preserve original unique values before encoding for UI metadata
    airlines_raw = sorted(raw_df["Airline"].astype(str).unique().tolist())
    sources_raw = raw_df["Source"].astype(str).unique().tolist()
    destinations_raw = sorted(raw_df["Destination"].astype(str).unique().tolist())

    data = raw_df.copy()

    # 1. Extract Journey day/month and Dep/Arrival hours/minutes
    data["Dep_Time_dt"] = pd.to_datetime(data["Dep_Time"], format="mixed")
    data["Arrival_Time_dt"] = pd.to_datetime(data["Arrival_Time"], format="mixed")
    data["Date_of_Journey_dt"] = pd.to_datetime(
        data["Date_of_Journey"], format="%d/%m/%Y", dayfirst=True
    )

    data["Journey_day"] = data["Date_of_Journey_dt"].dt.day.astype(int)
    data["Journey_month"] = data["Date_of_Journey_dt"].dt.month.astype(int)

    data["Dep_Time_hour"] = data["Dep_Time_dt"].dt.hour.astype(int)
    data["Dep_Time_minute"] = data["Dep_Time_dt"].dt.minute.astype(int)
    data["Arrival_Time_hour"] = data["Arrival_Time_dt"].dt.hour.astype(int)
    data["Arrival_Time_minute"] = data["Arrival_Time_dt"].dt.minute.astype(int)

    # 2. Duration hours and minutes
    normalized_duration = data["Duration"].astype(str).apply(preprocess_duration)
    data["Duration_hours"] = normalized_duration.apply(lambda x: int(x.split(" ")[0][:-1]))
    data["Duration_mins"] = normalized_duration.apply(lambda x: int(x.split(" ")[1][:-1]))

    # 3. One-hot encoding for Source (preserving exact unique order)
    source_columns: list[str] = []
    for sub_category in sources_raw:
        col_name = f"Source_{sub_category}"
        source_columns.append(col_name)
        data[col_name] = (data["Source"] == sub_category).astype(int)

    # 4. Target-guided ordinal encoding for Airline
    airlines_ordered = data.groupby("Airline")["Price"].mean().sort_values().index.tolist()
    dict_airlines = {str(key): idx for idx, key in enumerate(airlines_ordered)}
    data["Airline"] = data["Airline"].map(dict_airlines).astype(int)

    # 5. Merge 'New Delhi' -> 'Delhi' and target-guided ordinal encoding for Destination
    data["Destination"] = data["Destination"].replace("New Delhi", "Delhi")
    dest_ordered = data.groupby("Destination")["Price"].mean().sort_values().index.tolist()
    dict_dest = {str(key): idx for idx, key in enumerate(dest_ordered)}
    data["Destination"] = data["Destination"].map(dict_dest).astype(int)

    # 6. Manual ordinal encoding for Total_Stops
    data["Total_Stops"] = data["Total_Stops"].map(STOP_MAPPING).astype(int)

    # 7. Outlier handling (Price >= 35000 replaced by median)
    price_median = float(data["Price"].median())
    data["Price"] = np.where(data["Price"] >= 35000, price_median, data["Price"]).astype(float)

    feature_columns = [
        "Airline",
        "Destination",
        "Total_Stops",
        "Journey_day",
        "Journey_month",
        "Dep_Time_hour",
        "Dep_Time_minute",
        "Arrival_Time_hour",
        "Arrival_Time_minute",
        "Duration_hours",
        "Duration_mins",
        *source_columns,
    ]

    X = data[feature_columns]
    y = data["Price"]

    # Observed routes for UI hints
    route_counts = (
        raw_df.assign(DestinationNorm=raw_df["Destination"].replace("New Delhi", "Delhi"))
        .groupby(["Source", "DestinationNorm"])
        .size()
    )
    observed_routes = [
        {"source": str(src), "destination": str(dst), "count": int(cnt)}
        for (src, dst), cnt in route_counts.items()
    ]
    routes_by_source: dict[str, list[str]] = {
        str(src): sorted(group["Destination"].astype(str).unique().tolist())
        for src, group in raw_df.groupby("Source")
    }

    airline_counts = raw_df["Airline"].value_counts().to_dict()
    airline_avg_prices = (
        raw_df.assign(PriceClean=data["Price"])
        .groupby("Airline")["PriceClean"]
        .mean()
        .round(0)
        .astype(int)
        .to_dict()
    )

    metadata: dict[str, Any] = {
        "airlines": airlines_raw,
        "airlineStats": {
            name: {
                "count": int(airline_counts.get(name, 0)),
                "avgPrice": int(airline_avg_prices.get(name, 0)),
            }
            for name in airlines_raw
        },
        "sources": sorted(sources_raw),
        "destinations": destinations_raw,
        "stops": ["non-stop", "1 stop", "2 stops", "3 stops", "4 stops"],
        "destinationAliases": {"New Delhi": "Delhi"},
        "encodings": {
            "airlines": dict_airlines,
            "destinations": dict_dest,
            "stops": STOP_MAPPING,
            "sourceOrder": sources_raw,
        },
        "featureColumns": feature_columns,
        "observedRoutes": observed_routes,
        "routesBySource": routes_by_source,
        "datasetRows": int(len(raw_df)),
        "currency": "INR",
    }

    return X, y, metadata


def export_compact_trees(model: RandomForestRegressor) -> list[dict[str, list[Any]]]:
    """Serialize scikit-learn DecisionTreeRegressor estimators into compact flat arrays.

    Format per tree:
      - f: feature index (-2 for leaf)
      - t: split threshold (rounded to 4 decimals) or leaf prediction value (rounded to 2 decimals)
      - l: left child index (-1 for leaf)
      - r: right child index (-1 for leaf)
    """
    trees: list[dict[str, list[Any]]] = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        features = tree.feature.tolist()
        children_left = tree.children_left.tolist()
        children_right = tree.children_right.tolist()
        thresholds = tree.threshold.tolist()
        values = tree.value[:, 0, 0].tolist()

        t_or_v: list[float] = []
        for idx, feat in enumerate(features):
            if feat == -2:
                t_or_v.append(round(float(values[idx]), 2))
            else:
                t_or_v.append(round(float(thresholds[idx]), 4))

        trees.append(
            {
                "f": features,
                "t": t_or_v,
                "l": children_left,
                "r": children_right,
            }
        )
    return trees


def build_parity_cases(
    test_path: Path, model: RandomForestRegressor, metadata: dict[str, Any], limit: int = 15
) -> list[dict[str, Any]]:
    """Build deterministic parity cases from Test_set (1).xlsx comparing sklearn vs JSON."""
    test_df = pd.read_excel(test_path, engine="openpyxl").dropna().copy()
    # Select diverse airlines and stops
    selected = test_df.drop_duplicates(subset=["Airline", "Total_Stops"]).head(limit)

    cases: list[dict[str, Any]] = []
    dict_airlines = metadata["encodings"]["airlines"]
    dict_dest = metadata["encodings"]["destinations"]
    source_order = metadata["encodings"]["sourceOrder"]

    for _, row in selected.iterrows():
        airline = str(row["Airline"])
        source = str(row["Source"])
        destination = str(row["Destination"])
        stops = str(row["Total_Stops"])

        if airline not in dict_airlines or stops not in STOP_MAPPING:
            continue

        journey_dt = pd.to_datetime(row["Date_of_Journey"], format="%d/%m/%Y", dayfirst=True)
        dep_dt = pd.to_datetime(row["Dep_Time"], format="mixed")
        arr_dt = pd.to_datetime(row["Arrival_Time"], format="mixed")
        dur_str = preprocess_duration(str(row["Duration"]))
        dur_h = int(dur_str.split(" ")[0][:-1])
        dur_m = int(dur_str.split(" ")[1][:-1])

        dest_norm = "Delhi" if destination == "New Delhi" else destination
        vector = [
            dict_airlines[airline],
            dict_dest[dest_norm],
            STOP_MAPPING[stops],
            int(journey_dt.day),
            int(journey_dt.month),
            int(dep_dt.hour),
            int(dep_dt.minute),
            int(arr_dt.hour),
            int(arr_dt.minute),
            dur_h,
            dur_m,
            *[1 if source == s else 0 for s in source_order],
        ]
        pred = float(model.predict(pd.DataFrame([vector], columns=metadata["featureColumns"]))[0])

        cases.append(
            {
                "input": {
                    "airline": airline,
                    "source": source,
                    "destination": destination,
                    "totalStops": stops,
                    "journeyDay": int(journey_dt.day),
                    "journeyMonth": int(journey_dt.month),
                    "depHour": int(dep_dt.hour),
                    "depMinute": int(dep_dt.minute),
                    "arrivalHour": int(arr_dt.hour),
                    "arrivalMinute": int(arr_dt.minute),
                    "durationHours": dur_h,
                    "durationMins": dur_m,
                },
                "sklearnPrediction": round(pred, 2),
            }
        )
    return cases


def main() -> None:
    """Run training, pickle dump, JSON export, and parity case generation."""
    X, y, metadata = prepare_training_dataframe(TRAIN_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # Regularized RandomForestRegressor: outperforms default depth=None on R2/MAE/RMSE
    # while keeping the static web JSON payload compact (~1.9 MB uncompressed).
    model = RandomForestRegressor(
        n_estimators=80,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = float(metrics.r2_score(y_test, y_pred))
    mae = float(metrics.mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(metrics.mean_squared_error(y_test, y_pred)))
    mape = float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100.0)

    MODEL_PKL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PKL_PATH.open("wb") as f:
        pickle.dump(model, f)

    artifact = {
        "version": 1,
        "modelType": "RandomForestRegressor",
        "hyperparameters": {
            "nEstimators": 80,
            "maxDepth": 12,
            "minSamplesLeaf": 3,
            "randomState": 42,
        },
        "metrics": {
            "r2": round(r2, 4),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape": round(mape, 2),
            "trainSamples": int(len(X_train)),
            "testSamples": int(len(X_test)),
        },
        **metadata,
        "trees": export_compact_trees(model),
    }

    MODEL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(artifact, f, separators=(",", ":"), ensure_ascii=False)

    parity_cases = build_parity_cases(TEST_PATH, model, metadata)
    PARITY_CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PARITY_CASES_PATH.open("w", encoding="utf-8") as f:
        json.dump(parity_cases, f, indent=2, ensure_ascii=False)

    json_size_mb = MODEL_JSON_PATH.stat().st_size / (1024 * 1024)
    pkl_size_mb = MODEL_PKL_PATH.stat().st_size / (1024 * 1024)
    print(f"Trained RandomForestRegressor -> R2={r2:.4f}, MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")
    print(f"Saved pickle: {MODEL_PKL_PATH} ({pkl_size_mb:.2f} MB)")
    print(f"Saved web JSON: {MODEL_JSON_PATH} ({json_size_mb:.2f} MB)")
    print(f"Saved {len(parity_cases)} parity cases: {PARITY_CASES_PATH}")


if __name__ == "__main__":
    main()
