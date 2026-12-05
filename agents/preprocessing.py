
from sklearn.model_selection import train_test_split

from utils.preprocessing_utils import build_preprocessor


def preprocessing_agent(df, analysis_result):

    print("\n========== PREPROCESSING AGENT ==========")

    # 1. Get information from Data Analyst Agent
    target_column = analysis_result.target_column
    feature_columns = analysis_result.feature_columns
    problem_type = analysis_result.problem_type

    # 2. Validate analysis
    if target_column not in df.columns:
        raise ValueError("Invalid target column.")

    if problem_type not in ["classification", "regression"]:
        raise ValueError("Unknown ML problem type.")

    if not feature_columns:
        raise ValueError("No feature columns identified.")

    if target_column in feature_columns:
        raise ValueError("Target column cannot be an input feature.")

    if not set(feature_columns).issubset(df.columns):
        raise ValueError("Some feature columns do not exist.")

    # 3. Select features and target
    data = df[feature_columns + [target_column]].copy()

    # 4. Remove rows with missing target
    data = data.dropna(subset=[target_column])

    # 5. Remove duplicate records
    data = data.drop_duplicates()

    # 6. Clean SMS spam labels
    if (
        problem_type == "classification"
        and target_column.lower() == "category"
    ):

        data[target_column] = (
            data[target_column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        valid_labels = ["ham", "spam"]

        invalid_rows = ~data[target_column].isin(valid_labels)

        if invalid_rows.any():

            print(
                f"Removing {invalid_rows.sum()} invalid target labels."
            )

            data = data.loc[~invalid_rows].copy()

        print("\nCleaned target distribution:")
        print(data[target_column].value_counts())

    # 7. Separate features and target
    X = data[feature_columns]
    y = data[target_column]

    # 8. Validate target distribution
    if problem_type == "classification":

        class_counts = y.value_counts()

        if len(class_counts) < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if class_counts.min() < 2:
            raise ValueError(
                "At least one target class has fewer than 2 samples."
            )

    # 9. Build preprocessing transformer
    preprocessor, column_information = build_preprocessor(
        X, feature_columns
    )

    # 10. Split dataset
    stratify = y if problem_type == "classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    print("\nPreprocessing completed!")

    print("\nColumn Information:")
    print(column_information)

    print("\nTraining Shape:", X_train.shape)
    print("Testing Shape:", X_test.shape)

    print("\nTraining Target Distribution:")
    print(y_train.value_counts())

    print("\nTesting Target Distribution:")
    print(y_test.value_counts())

    # 11. Return results
    return {
        "preprocessor": preprocessor,

        "X_train_raw": X_train,
        "X_test_raw": X_test,

        "y_train": y_train,
        "y_test": y_test,

        "column_information": column_information,
        "feature_columns": feature_columns,
        "target_column": target_column,
        "problem_type": problem_type
    }
