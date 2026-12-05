from langgraph.graph import StateGraph, START, END

from workflow.state import MLAgentState

from workflow.nodes import (
    load_dataset_node,
    data_analyst_node,
    preprocessing_node,
    model_selection_node,
    training_node,
    evaluation_node,
    optimization_node,
    prediction_schema_node
)


# Create graph
builder = StateGraph(MLAgentState)


# Register nodes
builder.add_node("load_dataset", load_dataset_node)
builder.add_node("data_analyst", data_analyst_node)
builder.add_node("preprocessing", preprocessing_node)
builder.add_node("model_selection", model_selection_node)
builder.add_node("training", training_node)
builder.add_node("evaluation", evaluation_node)
builder.add_node("optimization", optimization_node)
builder.add_node(
    "prediction_schema",
     prediction_schema_node
)


# Connect nodes
builder.add_edge(START, "load_dataset")
builder.add_edge("load_dataset", "data_analyst")
builder.add_edge("data_analyst", "preprocessing")
builder.add_edge("preprocessing", "model_selection")
builder.add_edge("model_selection", "training")
builder.add_edge("training", "evaluation")
builder.add_edge("evaluation", "optimization")
builder.add_edge(
    "optimization",
    "prediction_schema"
)

builder.add_edge(
    "prediction_schema",
    END
)


# Compile graph
ml_workflow = builder.compile()
