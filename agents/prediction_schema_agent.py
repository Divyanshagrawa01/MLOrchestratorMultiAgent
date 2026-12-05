
import json
import os
import pandas as pd


def prediction_schema_generator(state):

    df = state["df"]
    analysis = state["analysis_result"]

    target = analysis.target_column
    features = analysis.feature_columns

    # Validate target
    if not target:
        raise ValueError("Target column not identified.")

    if target not in df.columns:
        raise ValueError(f"Invalid target column: {target}")

    if not features:
        raise ValueError("No features selected.")

    if target in features:
        raise ValueError("Target cannot be an input feature.")

    # Validate selected features
    invalid_features = [
        col for col in features
        if col not in df.columns
    ]

    if invalid_features:
        raise ValueError(
            f"Invalid features: {invalid_features}"
        )

    schema = {
        "problem_type": analysis.problem_type,
        "target_column": target,
        "features": []
    }

    for column in features:

        series = df[column]

        feature = {
            "name": column,
            "required": True
        }

        # Numeric column detection
        if pd.api.types.is_numeric_dtype(series):

            feature["type"] = "numeric"

            feature["min"] = (
                float(series.min())
                if series.notna().any() else None
            )

            feature["max"] = (
                float(series.max())
                if series.notna().any() else None
            )

        else:

            feature["type"] = "categorical"

            feature["allowed_values"] = (
                series.dropna()
                .astype(str)
                .unique()
                .tolist()
            )

        schema["features"].append(feature)

    # Save schema
    os.makedirs("artifacts", exist_ok=True)

    output_path = os.path.abspath(
        "artifacts/prediction_schema.json"
    )

    with open(output_path, "w") as file:
        json.dump(schema, file, indent=4)

    print("\n========== PREDICTION SCHEMA ==========")

    print(json.dumps(schema, indent=4))

    print("\nSchema saved at:", output_path)

    return {
        "prediction_schema": schema
    }
