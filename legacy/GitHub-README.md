# 📉 Telecom Customer Churn Prediction

An end-to-end machine learning pipeline that predicts customer churn for a telecom company — covering exploratory data analysis, feature engineering, model training, evaluation, and deployment as a web application. The goal is to flag customers at high risk of leaving so the business can act with proactive retention strategies before revenue is lost.

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Model-Random%20Forest-2E8B57" alt="Model">
  <img src="https://img.shields.io/badge/Accuracy-79%25-brightgreen" alt="Accuracy">
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/status-active-success" alt="Status">
</p>

---

## 📖 Overview

This project builds a complete machine learning pipeline to predict customer churn in a telecom company. It includes exploratory data analysis, feature engineering, model training and evaluation, and deployment as a working web application — taking the project from raw data all the way to a usable prediction tool.

---

## ❓ Problem Statement

Customer churn leads to significant revenue loss for subscription-based businesses. By predicting which customers are likely to churn, telecom companies can:

- Improve retention strategies
- Reduce customer acquisition costs
- Increase customer lifetime value

---

## 🗂️ Dataset

**Telco Customer Churn Dataset**

Contains customer information including:
- Demographics
- Account details
- Services subscribed
- Monthly and total charges
- Churn status

---

## 🧠 Machine Learning Approach

1. Data cleaning and preprocessing
2. Exploratory data analysis (EDA)
3. Feature encoding
4. Train-test split
5. Model training using Random Forest
6. Performance evaluation
7. Model deployment

---

## 📊 Model Performance

| Metric              | Value                          |
|----------------------|---------------------------------|
| Algorithm            | Random Forest Classifier       |
| Accuracy             | 79% |
| Recall (churners)    | 46% |
| Evaluation Metrics   | Accuracy, Precision, Recall, F1-score, Confusion Matrix |

---

## 💡 Key Business Insights

- Month-to-month contract customers have the highest churn rate
- Higher monthly charges correlate with increased churn risk
- Customers with shorter tenure are more likely to churn
- Long-term contracts significantly reduce churn
- Customers without add-on services churn more often

---

## 📈 Exploratory Data Analysis

Saved plots are available in [`outputs/plots/`](outputs/plots/), including:

- Churn distribution
- Monthly charges vs. churn
- Tenure vs. churn
- Contract type vs. churn
- Feature importance

---

## 🛠️ Technologies Used

| Category         | Tools                                   |
|--------------------|-------------------------------------------|
| Language          | Python                                    |
| Data Handling     | Pandas, NumPy                             |
| Machine Learning  | Scikit-learn                              |
| Deployment        | Streamlit                                 |
| Visualization     | Matplotlib, Seaborn                       |

---

## 🗺️ Future Improvements

- [ ] Hyperparameter tuning
- [ ] Model comparison (XGBoost, Logistic Regression)
- [ ] Customer segmentation
- [ ] Real-time data integration
- [ ] Dashboard with business KPIs

---

## 👤 Author

**Nihal**
B.Tech IT Student · Aspiring Data Science Intern

---
