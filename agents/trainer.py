
import os
import time
import joblib

from sklearn.pipeline import Pipeline
from sklearn.base import clone


def model_training_agent(preprocessing_result, selected_models):

    print("\n========== MODEL TRAINING AGENT ==========")

    X_train_raw = preprocessing_result["X_train_raw"]
    y_train = preprocessing_result["y_train"]

    preprocessor = preprocessing_result["preprocessor"]

    os.makedirs("models", exist_ok=True)

    trained_models = {}
    training_results = []

    for model_name, model in selected_models.items():

        print(f"\nTraining: {model_name}")
        start_time = time.time()

        try:

            # Create complete ML pipeline
            pipeline = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("model", clone(model))
            ])

            # Train complete pipeline
            pipeline.fit(X_train_raw, y_train)

            training_time = time.time() - start_time

            # Save complete pipeline
            model_path = f"models/{model_name}.joblib"

            joblib.dump(pipeline, model_path)

            # Store complete pipeline
            trained_models[model_name] = pipeline

            training_results.append({
                "model_name": model_name,
                "status": "success",
                "training_time": round(training_time, 4),
                "model_path": model_path,
                "error": None
            })

            print(f"{model_name} trained successfully!")
            print(f"Saved: {model_path}")
            print(f"Training Time: {training_time:.4f} seconds")

        except Exception as e:

            training_time = time.time() - start_time

            training_results.append({
                "model_name": model_name,
                "status": "failed",
                "training_time": round(training_time, 4),
                "model_path": None,
                "error": str(e)
            })

            print(f"Training failed: {e}")

    return {
        "trained_models": trained_models,
        "training_results": training_results
    }
