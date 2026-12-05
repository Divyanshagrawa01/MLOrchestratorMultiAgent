from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()


# 1. Define available algorithms

CLASSIFICATION_MODELS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "svm",
    "knn"
]

REGRESSION_MODELS = [
    "linear_regression",
    "decision_tree_regressor",
    "random_forest_regressor",
    "svr",
    "knn_regressor"
]


# 2. Define structured output

class ModelSelection(BaseModel):

    selected_models: list[str] = Field(
        description="Selected algorithm IDs from the allowed list"
    )

    reasoning: str = Field(
        description="Explain why these algorithms are suitable"
    )


# 3. Initialize LLM

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
    temperature=0,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.getenv("OPENAI_API_KEY")
)

selector_llm = llm.with_structured_output(ModelSelection)


# 4. Model Selection Agent

def model_selection_agent(preprocessing_result):

    problem_type = preprocessing_result["problem_type"]

    X_train = preprocessing_result["X_train_raw"]
    y_train = preprocessing_result["y_train"]

    n_samples, n_features = X_train.shape

    if problem_type == "classification":
        available_models = CLASSIFICATION_MODELS

        class_distribution = (
            y_train.value_counts(normalize=True).round(3).to_dict()
        )

    elif problem_type == "regression":
        available_models = REGRESSION_MODELS
        class_distribution = None

    else:
        raise ValueError("Unsupported problem type.")

    dataset_info = {
        "problem_type": problem_type,
        "training_samples": n_samples,
        "features_after_preprocessing": n_features,
        "sparse_matrix": hasattr(X_train, "toarray"),
        "available_algorithms": available_models,
        "class_distribution": class_distribution
    }

    prompt = f"""
    You are an expert Machine Learning Model Selection Agent.

    Analyze the following dataset information:

    {dataset_info}

    Your task:
    1. Select suitable ML algorithms.
    2. Consider dataset size and feature dimensions.
    3. Consider whether the matrix is sparse.
    4. Consider class distribution for classification.
    5. Select between 2 and 5 algorithms.

    Rules:
    - Select ONLY algorithms from available_algorithms.
    - Return algorithm IDs exactly as provided.
    - Do not invent algorithms.
    - Prefer a mix of simple baseline and more complex models.
    - Do not select algorithms unsuitable for the problem type.
    """

    result = selector_llm.invoke(prompt)

    # 5. Validate LLM recommendations

    selected_models = list(dict.fromkeys(
        model for model in result.selected_models
        if model in available_models
    ))

    if not selected_models:
        selected_models = available_models[:3]

    return {
        "selected_models": selected_models,
        "reasoning": result.reasoning,
        "problem_type": problem_type
    }
