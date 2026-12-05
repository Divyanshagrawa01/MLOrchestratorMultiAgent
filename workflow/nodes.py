from utils.data_loader import load_dataset, analyze_dataset

from agents.data_analyst import data_analyst_agent
from agents.preprocessing import preprocessing_agent
from agents.model_selector import model_selection_agent
from agents.trainer import model_training_agent
from agents.evaluator import evaluation_agent
from agents.optimizer import optimization_agent
from agents.prediction_schema_agent import prediction_schema_generator

from utils.model_registry import get_selected_models


def load_dataset_node(state):

    df = load_dataset(state["file_path"])

    if df is None:
        return {
            "status": "failed",
            "error": "Could not load dataset."
        }

    report = analyze_dataset(df)

    return {
        "df": df,
        "dataset_report": report,
        "status": "running"
    }


def data_analyst_node(state):

    result = data_analyst_agent(
        state["df"],
        state["dataset_report"]
    )

    return {
        "analysis_result": result
    }


def preprocessing_node(state):

    result = preprocessing_agent(
        state["df"],
        state["analysis_result"]
    )

    return {
        "preprocessing_result": result
    }


def model_selection_node(state):

    result = model_selection_agent(
        state["preprocessing_result"]
    )

    selected_models = get_selected_models(
        result["selected_models"]
    )

    return {
        "selection_result": result,
        "selected_models": selected_models
    }


def training_node(state):

    result = model_training_agent(
        state["preprocessing_result"],
        state["selected_models"]
    )

    return {
        "training_result": result
    }



def evaluation_node(state):

    result = evaluation_agent(
        state["preprocessing_result"],
        state["training_result"]
    )

    return {
        "evaluation_result": result
    }



def optimization_node(state):

    result = optimization_agent(
        state["preprocessing_result"],
        state["training_result"],
        state["evaluation_result"]
    )

    return {
        "optimization_result": result,
        "status": "completed"
    }


def prediction_schema_node(state):

    result = prediction_schema_generator(state)

    return result