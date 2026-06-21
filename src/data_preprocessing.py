import pandas as pd


def load_and_preprocess_data(file_path):

    df = pd.read_csv(file_path)

    # Fix TotalCharges datatype
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Fill missing values
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    # Remove identifier column
    df = df.drop(columns=["customerID"])

    # Encode target column
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return df