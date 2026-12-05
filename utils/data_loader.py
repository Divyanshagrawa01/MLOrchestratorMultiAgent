import pandas as pd

def load_dataset(file_path):
    """Load CSV dataset."""

    try:
        df = pd.read_csv(file_path)
        print("Dataset loaded successfully!")

        return df

    except Exception as e:
        print("Error loading dataset:", e)
        return None

def analyze_dataset(df):
    """Analyze dataset structure and quality."""

    if df is None or df.empty:
        raise ValueError("Dataset is empty or not loaded.")

    print("\n========== DATASET OVERVIEW ==========")

    print("Shape:", df.shape)

    print("\n========== COLUMN INFORMATION ==========")

    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")

    print(df.isnull().sum())

    print("\n========== DUPLICATE ROWS ==========")

    print(df.duplicated().sum())

    print("\n========== NUMERICAL COLUMNS ==========")

    numerical_columns = df.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    print(numerical_columns)

    print("\n========== CATEGORICAL COLUMNS ==========")

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    print(categorical_columns)

    print("\n========== STATISTICAL SUMMARY ==========")

    print(df.describe(include="all"))

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum())
    }