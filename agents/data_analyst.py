from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
import json

load_dotenv()


# 1. Define the expected output structure


class DataAnalysis(BaseModel):

    problem_type: Literal["classification", "regression", "unknown"]

    target_column: Optional[str] = None

    feature_columns: list[str] = Field(
        description="Columns used as input features"
    )

    excluded_columns: list[str] = Field(
        default_factory=list,
        description="Identifiers, irrelevant columns, or columns excluded from training"
    )

    reasoning: str

    preprocessing_recommendations: list[str]

    recommended_algorithms: list[str]

    potential_issues: list[str]



# 2. Initialize LLM

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)


# 3. Create structured LLM

analyst_llm = llm.with_structured_output(DataAnalysis)


# 4. Data Analyst Agent

def data_analyst_agent(df, dataset_report):

    sample_data = df.head(5).to_dict(orient="records")

    dataset_information = {
        "columns": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "shape": df.shape,
        "missing_values": dataset_report["missing_values"],
        "numerical_columns": dataset_report["numerical_columns"],
        "categorical_columns": dataset_report["categorical_columns"],
        "sample_data": sample_data
    }

    prompt = f"""
    You are an expert Machine Learning Data Analyst.

    Analyze the following dataset and prepare an ML analysis report.

    Dataset information:

    {json.dumps(dataset_information, default=str, indent=2)}

    Your responsibilities:

    1. Determine whether this is a classification or regression problem.
    2. Identify the most likely target column.
    3. Identify the remaining input feature columns.
    4. Explain your reasoning.
    5. Recommend preprocessing techniques.
    6. Recommend suitable ML algorithms.
    7. Identify potential dataset issues.

    Important rules:

    - Do not invent columns.
    - Do not assume every dataset has a target column.
    - If the target cannot be identified confidently,
      use null for target_column and unknown for problem_type.
    - Do not include the target column in feature_columns.
    - Consider data leakage and identifier columns.
    - Return only information supported by the dataset.
    - Identify columns that should be excluded from model training,
  such as IDs, unique identifiers, and irrelevant columns.
- Return these columns in excluded_columns.
- Every selected feature must exist in the dataset.
- Never include target_column in feature_columns.
- If the target is unknown, do not claim that the dataset
  is ready for supervised model training.
    """

    result = analyst_llm.invoke(prompt)

    return result
