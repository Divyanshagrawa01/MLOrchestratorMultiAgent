
import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluation_agent(preprocessing_result, training_result):

    print("\n========== EVALUATION AGENT ==========")

    # 1. Get RAW test data
    X_test = preprocessing_result["X_test_raw"]
    y_test = preprocessing_result["y_test"]

    problem_type = preprocessing_result["problem_type"]

    # Complete fitted pipelines
    trained_models = training_result["trained_models"]

    if not trained_models:
        raise ValueError("No successfully trained models available.")

    # 2. Create reports directory
    os.makedirs("reports", exist_ok=True)

    evaluation_results = []

    best_model_name = None
    best_score = None

    # 3. Evaluate each complete pipeline
    for model_name, pipeline in trained_models.items():

        print(f"\nEvaluating: {model_name}")

        try:

            # Pipeline handles preprocessing automatically
            y_pred = pipeline.predict(X_test)

            # Classification evaluation
            if problem_type == "classification":

                metrics = {
                    "accuracy": float(
                        accuracy_score(y_test, y_pred)
                    ),

                    "precision": float(
                        precision_score(
                            y_test, y_pred,
                            average="weighted",
                            zero_division=0
                        )
                    ),

                    "recall": float(
                        recall_score(
                            y_test, y_pred,
                            average="weighted",
                            zero_division=0
                        )
                    ),

                    "f1_score": float(
                        f1_score(
                            y_test, y_pred,
                            average="weighted",
                            zero_division=0
                        )
                    )
                }

                metrics["confusion_matrix"] = (
                    confusion_matrix(y_test, y_pred).tolist()
                )

                metrics["classification_report"] = (
                    classification_report(
                        y_test,
                        y_pred,
                        output_dict=True,
                        zero_division=0
                    )
                )

                # Higher F1 is better
                current_score = metrics["f1_score"]

                is_better = (
                    best_score is None
                    or current_score > best_score
                )

            # Regression evaluation
            elif problem_type == "regression":

                mse = mean_squared_error(y_test, y_pred)

                metrics = {
                    "mae": float(
                        mean_absolute_error(y_test, y_pred)
                    ),

                    "mse": float(mse),

                    "rmse": float(np.sqrt(mse)),

                    "r2_score": float(
                        r2_score(y_test, y_pred)
                    )
                }

                # Lower RMSE is better
                current_score = metrics["rmse"]

                is_better = (
                    best_score is None
                    or current_score < best_score
                )

            else:
                raise ValueError("Unsupported problem type.")

            # Store results
            evaluation_results.append({
                "model_name": model_name,
                "status": "success",
                "metrics": metrics
            })

            print("Metrics:", metrics)

            # Update best model
            if is_better:
                best_score = current_score
                best_model_name = model_name

        except Exception as e:

            print(f"Evaluation failed for {model_name}: {e}")

            evaluation_results.append({
                "model_name": model_name,
                "status": "failed",
                "error": str(e)
            })

    if best_model_name is None:
        raise RuntimeError("All model evaluations failed.")

    # 4. Prepare final report
    final_result = {
        "problem_type": problem_type,

        "selection_metric": (
            "f1_score" if problem_type == "classification"
            else "rmse"
        ),

        "best_model": best_model_name,
        "best_score": float(best_score),
        "results": evaluation_results
    }

    # 5. Save JSON report
    with open("reports/evaluation_report.json", "w") as file:
        json.dump(final_result, file, indent=4)

    # 6. Save comparison CSV
    comparison = []

    metric_columns = (
        ["accuracy", "precision", "recall", "f1_score"]
        if problem_type == "classification"
        else ["mae", "mse", "rmse", "r2_score"]
    )

    for result in evaluation_results:

        if result["status"] == "success":

            comparison.append({
                "model_name": result["model_name"],
                **{
                    key: result["metrics"][key]
                    for key in metric_columns
                }
            })

    pd.DataFrame(comparison).to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    print("\n========== BEST MODEL ==========")
    print("Model:", best_model_name)
    print("Score:", best_score)

    return final_result
