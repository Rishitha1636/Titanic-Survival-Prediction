"""
data_preprocessing.py

Purpose:
--------
1. Load Titanic dataset
2. Handle missing values
3. Perform feature engineering
4. Remove unnecessary columns
5. Save cleaned dataset

Output:
-------
data/processed/cleaned_titanic.csv
"""

import pandas as pd
import os


def load_data(file_path):
    """
    Load Titanic dataset
    """
    df = pd.read_csv(file_path)

    print("=" * 50)
    print("Dataset Loaded Successfully")
    print("=" * 50)
    print(f"Shape: {df.shape}")

    return df


def handle_missing_values(df):
    """
    Handle missing values
    """

    print("\nMissing Values Before Cleaning:")
    print(df.isnull().sum())

    # Fill Age with median
    if "Age" in df.columns:
        df["Age"] = df["Age"].fillna(
            df["Age"].median()
        )

    # Fill Embarked with mode
    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].fillna(
            df["Embarked"].mode()[0]
        )

    # Drop Cabin
    if "Cabin" in df.columns:
        df.drop(
            columns=["Cabin"],
            inplace=True
        )

    print("\nMissing Values After Cleaning:")
    print(df.isnull().sum())

    return df


def create_family_size(df):
    """
    Create FamilySize feature
    """

    df["FamilySize"] = (
        df["SibSp"]
        + df["Parch"]
        + 1
    )

    return df


def create_is_alone(df):
    """
    Create IsAlone feature
    """

    df["IsAlone"] = (
        df["FamilySize"] == 1
    ).astype(int)

    return df


def extract_title(df):
    """
    Extract title from passenger name
    """

    df["Title"] = df["Name"].str.extract(
        r" ([A-Za-z]+)\.",
        expand=False
    )

    # Group rare titles

    rare_titles = [
        "Lady",
        "Countess",
        "Capt",
        "Col",
        "Don",
        "Dr",
        "Major",
        "Rev",
        "Sir",
        "Jonkheer",
        "Dona"
    ]

    df["Title"] = df["Title"].replace(
        rare_titles,
        "Rare"
    )

    df["Title"] = df["Title"].replace({
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs"
    })

    return df


def remove_unnecessary_columns(df):
    """
    Remove columns that are not useful
    """

    columns_to_drop = [
        "PassengerId",
        "Name",
        "Ticket"
    ]

    existing_columns = [
        col
        for col in columns_to_drop
        if col in df.columns
    ]

    df.drop(
        columns=existing_columns,
        inplace=True
    )

    return df


def save_cleaned_data(df, output_path):
    """
    Save cleaned dataset
    """

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 50)
    print("Cleaned Dataset Saved Successfully")
    print("=" * 50)
    print(f"Location: {output_path}")
    print(f"Final Shape: {df.shape}")


def preprocess_data(input_file, output_file):
    """
    Complete preprocessing pipeline
    """

    df = load_data(input_file)

    df = handle_missing_values(df)

    df = create_family_size(df)

    df = create_is_alone(df)

    df = extract_title(df)

    df = remove_unnecessary_columns(df)

    save_cleaned_data(df, output_file)

    return df


if __name__ == "__main__":

    INPUT_FILE = "data/raw/Titanic-Dataset.csv"

    OUTPUT_FILE = (
        "data/processed/cleaned_titanic.csv"
    )

    cleaned_df = preprocess_data(
        INPUT_FILE,
        OUTPUT_FILE
    )

    print("\nFirst 5 Rows:")
    print(cleaned_df.head())