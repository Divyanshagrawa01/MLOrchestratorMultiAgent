import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


def to_1d(x):
    return np.asarray(x).ravel()


def detect_text_columns(df, feature_columns):
    """
    Identify columns containing free-form text.
    """

    text_columns = []

    for col in feature_columns:

        if df[col].dtype == "object":

            values = df[col].dropna().astype(str)

            if len(values) == 0:
                continue

            avg_length = values.str.len().mean()
            unique_ratio = values.nunique() / len(values)

            if avg_length > 50 or (
                avg_length > 20 and unique_ratio > 0.5
            ):
                text_columns.append(col)

    return text_columns


def build_preprocessor(df, feature_columns):

    text_columns = detect_text_columns(df, feature_columns)

    numerical_columns = [
        col for col in feature_columns
        if col not in text_columns
        and df[col].dtype.kind in "iuf"
    ]

    categorical_columns = [
        col for col in feature_columns
        if col not in text_columns
        and col not in numerical_columns
    ]

    transformers = []

    # Numerical preprocessing
    if numerical_columns:

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    # Categorical preprocessing
    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    # Text preprocessing
    for col in text_columns:

        text_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="constant",
                fill_value=""
            )),
            ("to_1d", FunctionTransformer(to_1d, validate=False)),
            ("tfidf", TfidfVectorizer(max_features=5000))
        ])

        transformers.append(
            (f"text_{col}", text_pipeline, [col])
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    column_information = {
        "numerical": numerical_columns,
        "categorical": categorical_columns,
        "text": text_columns
    }

    return preprocessor, column_information
