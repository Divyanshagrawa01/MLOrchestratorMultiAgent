from typing import TypedDict, Any

class MLAgentState(TypedDict, total=False):

    # Dataset
    file_path: str
    df: Any
    dataset_report: dict

    # Agent outputs
    analysis_result: Any
    preprocessing_result: dict
    selection_result: Any

    # Training and evaluation
    selected_models: dict
    training_result: dict
    evaluation_result: dict
    optimization_result: dict

    # Workflow status
    status: str
    error: str

    prediction_schema: dict
