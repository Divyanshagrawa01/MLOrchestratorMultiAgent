from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


MODEL_REGISTRY = {

    # Classification
    "logistic_regression": LogisticRegression(
        max_iter=1000
    ),

    "decision_tree": DecisionTreeClassifier(
        random_state=42
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "svm": SVC(),

    "knn": KNeighborsClassifier(
        n_neighbors=5,
        algorithm="brute"
    ),

    # Regression
    "linear_regression": LinearRegression(),

    "decision_tree_regressor": DecisionTreeRegressor(
        random_state=42
    ),

    "random_forest_regressor": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "svr": SVR(),

    "knn_regressor": KNeighborsRegressor(
        n_neighbors=5,
        algorithm="brute"
    )
}


def get_selected_models(model_names):

    models = {}

    for name in model_names:

        if name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {name}")

        # Return a fresh instance for each experiment
        from sklearn.base import clone

        models[name] = clone(MODEL_REGISTRY[name])

    return models
