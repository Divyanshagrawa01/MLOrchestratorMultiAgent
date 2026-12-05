
import os
import time
import joblib

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    KFold,
    cross_val_score,
    ParameterGrid
)

from sklearn.base import clone


# =====================================================
# 1. HYPERPARAMETER SEARCH SPACES
# =====================================================

PARAMETER_GRIDS = {

    "logistic_regression": {
        "model__C": [0.01, 0.1, 1, 10, 100]
    },

    "random_forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [5, 10, 20, None],
        "model__min_samples_split": [2, 5, 10]
    },

    "decision_tree": {
        "model__max_depth": [5, 10, 20, None],
        "model__min_samples_split": [2, 5, 10]
    },

    "svm": {
        "model__C": [0.1, 1, 10, 100],
        "model__kernel": ["linear", "rbf"],
        "model__gamma": ["scale", "auto"]
    },

    "knn": {
        "model__n_neighbors": [3, 5, 7, 9],
        "model__weights": ["uniform", "distance"]
    },

    "linear_regression": {
        "model__fit_intercept": [True, False]
    },

    "random_forest_regressor": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [5, 10, 20, None],
        "model__min_samples_split": [2, 5, 10]
    },

    "decision_tree_regressor": {
        "model__max_depth": [5, 10, 20, None],
        "model__min_samples_split": [2, 5, 10]
    },

    "svr": {
        "model__C": [0.1, 1, 10, 100],
        "model__epsilon": [0.01, 0.1, 0.5],
        "model__kernel": ["linear", "rbf"]
    },

    "knn_regressor": {
        "model__n_neighbors": [3, 5, 7, 9],
        "model__weights": ["uniform", "distance"]
    }
}


# =====================================================
# 2. OPTIMIZATION AGENT
# =====================================================

def optimization_agent(
    preprocessing_result,
    training_result,
    evaluation_result
):

    print("\n========== OPTIMIZATION AGENT ==========")

    # 1. Get RAW training data
    X_train = preprocessing_result["X_train_raw"]
    y_train = preprocessing_result["y_train"]

    problem_type = preprocessing_result["problem_type"]

    best_model_name = evaluation_result["best_model"]

    trained_models = training_result["trained_models"]

    # 2. Validate best model
    if best_model_name not in trained_models:
        raise ValueError(
            "Best model was not successfully trained."
        )

    # This must be the COMPLETE Pipeline
    base_pipeline = trained_models[best_model_name]

    if "preprocessor" not in base_pipeline.named_steps:
        raise ValueError("Pipeline does not contain a preprocessor.")

    if "model" not in base_pipeline.named_steps:
        raise ValueError("Pipeline does not contain a model step.")

    # 3. Get hyperparameter search space
    param_grid = PARAMETER_GRIDS.get(best_model_name)

    if not param_grid:
        raise ValueError(
            f"No optimization configuration for {best_model_name}"
        )

    # 4. Configure cross-validation
    if problem_type == "classification":

        class_counts = y_train.value_counts()

        print("\nClass Distribution:")
        print(class_counts)

        min_class_count = class_counts.min()

        if min_class_count < 2:
            raise ValueError(
                "At least one class needs 2 samples for cross-validation."
            )

        n_splits = min(5, min_class_count)

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        scoring = "f1_weighted"

    else:

        n_splits = min(5, len(y_train))

        if n_splits < 2:
            raise ValueError(
                "Not enough samples for cross-validation."
            )

        cv = KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        scoring = "neg_root_mean_squared_error"

    # 5. Adjust KNN search space
    if "model__n_neighbors" in param_grid:

        max_neighbors = (
            len(y_train) - len(y_train) // n_splits
        )

        param_grid = param_grid.copy()

        param_grid["model__n_neighbors"] = [
            k for k in param_grid["model__n_neighbors"]
            if k <= max_neighbors
        ]

        if not param_grid["model__n_neighbors"]:
            param_grid["model__n_neighbors"] = [1]

    # 6. Calculate baseline CV performance
    print("\nCalculating baseline CV performance...")

    baseline_scores = cross_val_score(
        clone(base_pipeline),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    baseline_score = float(baseline_scores.mean())

    print("Baseline CV Score:", baseline_score)

    # 7. Calculate search combinations
    total_combinations = len(
        list(ParameterGrid(param_grid))
    )

    # 8. Configure Randomized Search
    search = RandomizedSearchCV(
        estimator=clone(base_pipeline),
        param_distributions=param_grid,
        n_iter=min(10, total_combinations),
        scoring=scoring,
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True
    )

    # 9. Run optimization
    print("\nRunning hyperparameter optimization...")

    start_time = time.time()

    search.fit(X_train, y_train)

    optimization_time = time.time() - start_time

    optimized_pipeline = search.best_estimator_

    optimized_score = float(search.best_score_)

    # 10. Select final Pipeline
    if optimized_score >= baseline_score:

        final_pipeline = optimized_pipeline
        final_score = optimized_score

        optimization_improved = (
            optimized_score > baseline_score
        )

    else:

        # Refit baseline Pipeline on all training data
        final_pipeline = clone(base_pipeline)
        final_pipeline.fit(X_train, y_train)

        final_score = baseline_score
        optimization_improved = False

    # 11. Save complete Pipeline
    os.makedirs("models", exist_ok=True)

    model_path = (
        f"models/{best_model_name}_optimized_pipeline.joblib"
    )

    joblib.dump(final_pipeline, model_path)

    # 12. Return results
    result = {

        "model_name": best_model_name,

        "best_parameters": search.best_params_,

        "baseline_cv_score": baseline_score,

        "optimized_cv_score": optimized_score,

        "final_cv_score": final_score,

        "optimization_improved": optimization_improved,

        "optimization_time": round(
            optimization_time, 4
        ),

        "model_path": model_path,

        "optimized_model": final_pipeline
    }

    # 13. Print results
    print("\n========== OPTIMIZATION RESULTS ==========")

    print("Model:", best_model_name)

    print("Baseline CV Score:", baseline_score)

    print("Optimized CV Score:", optimized_score)

    print("Final CV Score:", final_score)

    print("Best Parameters:", search.best_params_)

    print("Improvement:", optimization_improved)

    print("Optimization Time:", round(optimization_time, 4), "seconds")

    print("Saved Pipeline:", model_path)

    return result
