from workflow.graph import ml_workflow
import json


if __name__ == "__main__":

    initial_state = {
        "file_path": "data/student_study_habits_ai_impact.csv",
        "status": "running"
    }

    result = ml_workflow.invoke(initial_state)

    print("\n========== WORKFLOW RESULT ==========")

    print("Status:", result.get("status"))

    if result.get("error"):
        print("Error:", result["error"])

    else:
        print(
            "Problem Type:",
            result["analysis_result"].problem_type
        )

        print(
            "Selected Models:",
            result["selection_result"]["selected_models"]
        )

        print(
            "Best Model:",
            result["evaluation_result"]["best_model"]
        )

        print(
            "Optimization:",
            result["optimization_result"]
            ["optimization_improved"]
        )

        print(json.dumps(
            result["prediction_schema"],
             indent=4
        ))

















# from utils.data_loader import load_dataset, analyze_dataset
# from utils.model_registry import get_selected_models

# from agents.data_analyst import data_analyst_agent
# from agents.preprocessing import preprocessing_agent
# from agents.model_selector import model_selection_agent
# from agents.trainer import model_training_agent
# from agents.evaluator import evaluation_agent
# from agents.optimizer import optimization_agent

# # STEP 1: Load dataset
# df = load_dataset("data/dataset.csv")

# if df is not None:

#     # STEP 2: Dataset analysis
#     dataset_report = analyze_dataset(df)

#     # STEP 3: Data Analyst Agent
#     analysis_result = data_analyst_agent(
#         df, dataset_report
#     )

#     # STEP 4: Preprocessing Agent
#     preprocessing_result = preprocessing_agent(
#         df, analysis_result
#     )

#     # STEP 5: Model Selection Agent
#     selection_result = model_selection_agent(
#         preprocessing_result
#     )

#     selected_models = get_selected_models(
#         selection_result["selected_models"]
#     )

#     # STEP 6: Training Agent
#     training_result = model_training_agent(
#         preprocessing_result, selected_models
#     )

#     # STEP 7: Evaluation Agent
#     evaluation_result = evaluation_agent(
#         preprocessing_result, training_result
#     )

#     # STEP 8: Optimization Agent
#     optimization_result = optimization_agent(
#         preprocessing_result,
#         training_result,
#         evaluation_result
#     )

#     # STEP 9: Display final results
#     print("\n========== FINAL OPTIMIZATION REPORT ==========")

#     print("Model:", optimization_result["model_name"])

#     print("Best Parameters:")
#     print(optimization_result["best_parameters"])

#     print("Baseline CV Score:",
#           optimization_result["baseline_cv_score"])

#     print("Optimized CV Score:",
#           optimization_result["optimized_cv_score"])

#     print("Improved:",
#           optimization_result["optimization_improved"])

#     print("Saved Model:",
#           optimization_result["model_path"])