"""
feature_engineering.py

Purpose:
--------
Create new features from cleaned Titanic dataset

Input:
------
data/processed/cleaned_titanic.csv

Output:
-------
data/processed/featured_titanic.csv
"""

import pandas as pd
import os


def load_data(file_path):
    """
    Load cleaned dataset
    """

    df = pd.read_csv(file_path)

    print("=" * 50)
    print("Dataset Loaded Successfully")
    print("=" * 50)
    print(f"Shape: {df.shape}")

    return df


def create_family_size(df):
    """
    FamilySize = SibSp + Parch + 1
    """

    df["FamilySize"] = (
        df["SibSp"]
        + df["Parch"]
        + 1
    )

    return df


def create_is_alone(df):
    """
    IsAlone Feature

    1 -> Passenger is alone
    0 -> Passenger has family
    """

    df["IsAlone"] = (
        df["FamilySize"] == 1
    ).astype(int)

    return df


def create_age_group(df):
    """
    Create AgeGroup feature
    """

    bins = [0, 12, 18, 35, 60, 100]

    labels = [
        "Child",
        "Teen",
        "Young Adult",
        "Adult",
        "Senior"
    ]

    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=bins,
        labels=labels
    )

    return df


def create_fare_group(df):
    """
    Create FareGroup feature
    """

    bins = [0, 10, 30, 100, 600]

    labels = [
        "Low",
        "Medium",
        "High",
        "Luxury"
    ]

    df["FareGroup"] = pd.cut(
        df["Fare"],
        bins=bins,
        labels=labels
    )

    return df


def create_title_feature(df):
    """
    Extract title from Name
    Only runs if Name column exists
    """

    if "Name" in df.columns:

        df["Title"] = df["Name"].str.extract(
            r" ([A-Za-z]+)\.",
            expand=False
        )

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


def create_ticket_group(df):
    """
    Create TicketGroup feature

    Number of passengers
    sharing same ticket
    """

    if "Ticket" in df.columns:

        df["TicketGroup"] = (
            df.groupby("Ticket")["Ticket"]
            .transform("count")
        )

    return df


def save_dataset(df, output_path):
    """
    Save engineered dataset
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
    print("Feature Engineered Dataset Saved")
    print("=" * 50)
    print(f"Location: {output_path}")
    print(f"Shape: {df.shape}")


def engineer_features(input_file, output_file):
    """
    Complete Feature Engineering Pipeline
    """

    df = load_data(input_file)

    df = create_family_size(df)

    df = create_is_alone(df)

    df = create_age_group(df)

    df = create_fare_group(df)

    df = create_title_feature(df)

    df = create_ticket_group(df)

    save_dataset(
        df,
        output_file
    )

    return df


if __name__ == "__main__":

    INPUT_FILE = (
        "data/processed/cleaned_titanic.csv"
    )

    OUTPUT_FILE = (
        "data/processed/featured_titanic.csv"
    )

    featured_df = engineer_features(
        INPUT_FILE,
        OUTPUT_FILE
    )

    print("\nFirst 5 Rows:")
    print(featured_df.head())