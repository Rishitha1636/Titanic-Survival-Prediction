import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/raw/Titanic-Dataset.csv")

# Fill missing Embarked values
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Extract Title from Name
df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

# Group rare titles
df["Title"] = df["Title"].replace(
    ["Lady", "Countess", "Capt", "Col", "Don", "Dr",
     "Major", "Rev", "Sir", "Jonkheer", "Dona"],
    "Rare"
)

df["Title"] = df["Title"].replace({
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs"
})

# Create encoders
label_encoders = {}

for col in ["Sex", "Embarked", "Title"]:
    le = LabelEncoder()
    le.fit(df[col])
    label_encoders[col] = le

# Save encoders
joblib.dump(label_encoders, "models/label_encoders.pkl")

print("label_encoders.pkl created successfully!")