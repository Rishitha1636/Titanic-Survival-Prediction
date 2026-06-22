# 🚢 Titanic Survival Prediction using Machine Learning

## 📌 Project Overview

This project predicts whether a passenger survived the Titanic disaster using Machine Learning algorithms. The project follows a complete Data Science workflow including data preprocessing, exploratory data analysis (EDA), feature engineering, model training, evaluation, testing, and deployment through a Streamlit web application.

The objective is to build a predictive model that can determine the survival probability of a passenger based on demographic and travel-related information.

---

## 🎯 Objectives

* Understand and analyze the Titanic dataset.
* Perform data cleaning and preprocessing.
* Engineer meaningful features to improve prediction accuracy.
* Train and compare multiple machine learning models.
* Evaluate model performance using standard metrics.
* Deploy the model through an interactive Streamlit application.

---

## 📊 Dataset Information

Dataset: Titanic Dataset

Target Variable:

* Survived

  * 0 → Did Not Survive
  * 1 → Survived

Features:

| Feature  | Description                |
| -------- | -------------------------- |
| Pclass   | Passenger Class            |
| Sex      | Gender                     |
| Age      | Passenger Age              |
| SibSp    | Number of Siblings/Spouses |
| Parch    | Number of Parents/Children |
| Fare     | Ticket Fare                |
| Embarked | Port of Embarkation        |

Feature Engineered Columns:

* FamilySize
* IsAlone
* Title
* AgeGroup
* FareGroup

---

## 🛠 Technologies Used

### Programming Language

* Python

### Data Analysis

* Pandas
* NumPy

### Visualization

* Matplotlib
* Seaborn
* Plotly

### Machine Learning

* Scikit-Learn
* Random Forest
* Logistic Regression

### Deployment

* Streamlit

### Model Storage

* Joblib

### Testing

* Pytest

---

## 📂 Project Structure

```text
Titanic-Survival-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model.pkl
│   ├── random_forest.pkl
│   ├── logistic_regression.pkl
│   └── label_encoders.pkl
│
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   └── 04_Model_Experiments.ipynb
│
├── reports/
│   ├── figures/
│   ├── model_metrics.csv
│   ├── model_comparison.csv
│   └── project_report.pdf
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── prediction.py
│   ├── generate_figures.py
│   └── utils.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   └── test_prediction.py
│
├── streamlit_app/
│   ├── prediction_ui.py
│   └── style.css
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone <repository-url>
cd Titanic-Survival-Prediction
```

### Create Virtual Environment

```bash
python -m venv venv
```

Activate environment:

Windows

```bash
venv\Scripts\activate
```

Linux/Mac

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Project

### Step 1: Data Preprocessing

```bash
python src/data_preprocessing.py
```

### Step 2: Feature Engineering

```bash
python src/feature_engineering.py
```

### Step 3: Train Models

```bash
python src/model_training.py
```

### Step 4: Evaluate Models

```bash
python src/model_evaluation.py
```

### Step 5: Generate Figures

```bash
python src/generate_figures.py
```

### Step 6: Launch Streamlit App

```bash
streamlit run app.py
```

---

## 📈 Exploratory Data Analysis

The following visualizations were created:

* Survival Distribution
* Survival by Gender
* Survival by Passenger Class
* Age Distribution
* Fare Distribution
* Correlation Heatmap

Generated figures are stored in:

```text
reports/figures/
```

---

## 🤖 Machine Learning Models

The following models were trained and compared:

### Logistic Regression

A baseline classification model.

### Random Forest

An ensemble model combining multiple decision trees.

---

## 📊 Evaluation Metrics

The following metrics were used:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score

Generated outputs:

```text
reports/model_metrics.csv
reports/model_comparison.csv
```

---

## 🧪 Testing

Run all tests:

### Preprocessing Tests

```bash
python tests/test_preprocessing.py
```

### Feature Engineering Tests

```bash
python tests/test_feature_engineering.py
```

### Prediction Tests

```bash
python tests/test_prediction.py
```

---

## 🌐 Streamlit Application Features

* Passenger information input form
* Real-time survival prediction
* Survival probability estimation
* User-friendly interface
* Interactive dashboard

---

## 📷 Screenshots

Add screenshots of:

* Streamlit Home Page
* Prediction Results
* EDA Visualizations
* Feature Importance Graph

Inside:

```text
reports/figures/
```

---

## 🔮 Future Enhancements

* XGBoost Integration
* SHAP Explainability
* Hyperparameter Tuning
* Cloud Deployment
* Docker Support
* Interactive Analytics Dashboard

---

## 📝 Conclusion

This project demonstrates a complete Machine Learning workflow using the Titanic dataset. Through data preprocessing, feature engineering, model training, evaluation, and deployment, a robust prediction system was developed capable of estimating passenger survival probability.

The Random Forest model achieved the best performance and was selected as the final deployed model.

---

## 👨‍💻 Author

Developed as a Data Science and Machine Learning portfolio project.

Feel free to fork, improve, and contribute to the project.
