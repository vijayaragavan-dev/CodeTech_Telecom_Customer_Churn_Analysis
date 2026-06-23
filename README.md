# 📡 Telecom Customer Churn Analysis Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Internship](https://img.shields.io/badge/CodeTech-Internship-blueviolet)

---

## Internship Information

| Field              | Details                         |
| ------------------ | ------------------------------- |
| Internship Program | Machine Learning Internship     |
| Organization       | CodeTech IT Solutions Pvt. Ltd. |
| Intern Name        | Vijayaragavan U                 |
| Intern ID          | CITS4915                        |
| Duration           | 4 Weeks                         |
| Internship Period  | 18 June 2026 – 16 July 2026     |
| Domain             | Machine Learning                |
| Project            | Telecom Customer Churn Analysis |
| Project Type       | Telecom Analytics               |

---

## 📖 Project Overview

Customer churn is one of the most critical challenges faced by telecommunications companies. Churn occurs when customers discontinue a service and switch to competitors, leading to revenue loss and increased customer acquisition costs.

The **Telecom Customer Churn Analysis** project leverages Machine Learning techniques to predict whether a customer is likely to leave a telecom service provider. By analyzing customer demographics, subscription details, service usage patterns, billing information, and contract details, organizations can proactively identify high-risk customers and implement effective retention strategies.

This project demonstrates how predictive analytics and Machine Learning can support data-driven decision-making in the telecommunications industry.

---

## 🎯 Problem Statement

Retaining existing customers is significantly more cost-effective than acquiring new ones. Telecom companies need intelligent systems capable of identifying customers at risk of churn before they leave.

The objective of this project is to:

* Predict customer churn using Machine Learning algorithms.
* Identify key factors influencing customer retention.
* Generate actionable business insights.
* Support customer retention and loyalty programs.
* Improve revenue stability through predictive analytics.

---

## 🚀 Project Objectives

* Analyze telecom customer behavior data.
* Perform data cleaning and preprocessing.
* Handle missing values and categorical variables.
* Create meaningful business features.
* Train and compare multiple Machine Learning models.
* Evaluate model performance using standard metrics.
* Identify major churn drivers.
* Generate business recommendations.
* Save the best-performing predictive model.

---

## 📊 Dataset Information

### Dataset Used

Telco Customer Churn Dataset

### Dataset Description

The dataset contains customer demographics, account information, subscription details, billing information, and service usage metrics.

### Dataset Statistics

| Attribute       | Value                 |
| --------------- | --------------------- |
| Total Customers | 7,043                 |
| Features        | 21+                   |
| Problem Type    | Binary Classification |
| Industry        | Telecommunications    |

### Key Features

| Feature         | Description                     |
| --------------- | ------------------------------- |
| Gender          | Customer Gender                 |
| SeniorCitizen   | Senior Citizen Status           |
| Partner         | Whether Customer Has a Partner  |
| Dependents      | Whether Customer Has Dependents |
| Tenure          | Number of Months as Customer    |
| PhoneService    | Phone Service Subscription      |
| InternetService | Internet Service Type           |
| OnlineSecurity  | Online Security Subscription    |
| TechSupport     | Technical Support Subscription  |
| Contract        | Contract Type                   |
| MonthlyCharges  | Monthly Service Charges         |
| TotalCharges    | Total Customer Charges          |
| PaymentMethod   | Payment Method                  |
| Churn           | Target Variable                 |

### Target Variable

| Value | Meaning                   |
| ----- | ------------------------- |
| Yes   | Customer Left Service     |
| No    | Customer Retained Service |

---

## 🛠️ Technologies Used

| Category             | Technology          |
| -------------------- | ------------------- |
| Programming Language | Python              |
| Data Processing      | Pandas, NumPy       |
| Data Visualization   | Matplotlib, Seaborn |
| Machine Learning     | Scikit-Learn        |
| Model Persistence    | Pickle              |
| IDE                  | Visual Studio Code  |
| Version Control      | Git & GitHub        |

---

## 🧠 Machine Learning Workflow

### 1. Data Collection

Load telecom customer dataset into a Pandas DataFrame.

### 2. Data Exploration

Analyze:

* Dataset Shape
* Data Types
* Missing Values
* Statistical Summary
* Churn Distribution

### 3. Data Cleaning

Handle:

* Missing Values
* Empty Strings
* Incorrect Data Types

### 4. Feature Engineering

Create additional business-oriented features:

* Average Charge Per Month
* Service Count
* Customer Tenure Categories
* Short-Term Customer Indicators

### 5. Data Encoding

Convert categorical variables into numerical representations suitable for Machine Learning algorithms.

### 6. Exploratory Data Analysis

Generate visualizations including:

* Churn Distribution
* Contract Type vs Churn
* Monthly Charges vs Churn
* Tenure vs Churn
* Correlation Heatmap

### 7. Train-Test Split

Split dataset into:

* 80% Training Data
* 20% Testing Data

### 8. Model Training

Train multiple Machine Learning models.

### 9. Model Evaluation

Evaluate using:

* Accuracy
* Precision
* Recall
* F1 Score

### 10. Feature Importance Analysis

Identify major factors influencing customer churn.

### 11. Business Insight Generation

Generate retention-focused recommendations based on analytical findings.

### 12. Model Saving

Persist the best-performing model for future prediction tasks.

---

## 🤖 Machine Learning Algorithms Used

### Logistic Regression

A supervised classification algorithm that predicts customer churn based on learned relationships between customer attributes and churn behavior.

### Decision Tree Classifier

A tree-based algorithm that creates decision rules based on customer characteristics.

### Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to improve prediction performance and stability.

---

## 📈 Model Performance

### Best Performing Model

**Logistic Regression**

### Evaluation Results

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 66.50% |
| Precision | 65.73% |
| Recall    | 69.63% |
| F1 Score  | 67.63% |

### Model Interpretation

The model demonstrates the ability to identify customers likely to churn while maintaining a balance between precision and recall. In churn prediction, Recall is particularly important because identifying potential churn customers early allows businesses to take preventive actions.

---

## 📊 Feature Importance Analysis

The project identifies key churn-driving factors, including:

* Contract Type
* Monthly Charges
* Customer Tenure
* Internet Service Type
* Technical Support Subscription
* Online Security Subscription
* Payment Method
* Total Charges

These insights help organizations understand why customers leave and what actions can improve retention.

---

## 💼 Business Insights Generated

The project automatically generates business recommendations, including:

### Customer Retention Strategies

* Encourage long-term contracts.
* Improve customer support services.
* Offer personalized retention plans.
* Reduce churn among short-tenure customers.
* Promote value-added services.

### Revenue Protection

By identifying high-risk customers early, telecom providers can reduce customer loss and improve long-term profitability.

---

## 📂 Project Structure

```text
CodeTech_Telecom_Customer_Churn_Analysis/
│
├── data/
│   └── telecom_churn.csv
│
├── screenshots/
│   ├── churn_distribution.png
│   ├── correlation_heatmap.png
│   ├── contract_vs_churn.png
│   ├── monthly_charges_vs_churn.png
│   ├── tenure_vs_churn.png
│   ├── feature_importance.png
│   └── confusion_matrix.png
│
├── outputs/
│   ├── dataset_summary.txt
│   ├── model_metrics.txt
│   └── churn_insights.txt
│
├── models/
│   └── churn_prediction_model.pkl
│
├── telecom_churn_analysis.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation Guide

### Step 1: Clone Repository

```bash
git clone https://github.com/vijayaragavan-dev/CodeTech_Telecom_Customer_Churn_Analysis.git
```

### Step 2: Navigate to Project Directory

```bash
cd CodeTech_Telecom_Customer_Churn_Analysis
```

### Step 3: Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Project

```bash
python telecom_churn_analysis.py
```

---

## 📌 Outputs Generated

### Model File

```text
models/churn_prediction_model.pkl
```

### Reports

```text
outputs/dataset_summary.txt
outputs/model_metrics.txt
outputs/churn_insights.txt
```

### Visualizations

```text
screenshots/churn_distribution.png
screenshots/correlation_heatmap.png
screenshots/contract_vs_churn.png
screenshots/monthly_charges_vs_churn.png
screenshots/tenure_vs_churn.png
screenshots/feature_importance.png
screenshots/confusion_matrix.png
```

---

## 📷 Project Visualizations

### Customer Churn Distribution

![Churn Distribution](screenshots/churn_distribution.png)

### Correlation Heatmap

![Heatmap](screenshots/correlation_heatmap.png)

### Contract Type vs Churn

![Contract Analysis](screenshots/contract_vs_churn.png)

### Monthly Charges vs Churn

![Monthly Charges Analysis](screenshots/monthly_charges_vs_churn.png)

### Feature Importance

![Feature Importance](screenshots/feature_importance.png)

---

## 💼 Business Impact

This project demonstrates how Machine Learning can support telecom companies by:

* Predicting customer churn before it occurs.
* Reducing customer acquisition costs.
* Improving customer retention rates.
* Enhancing customer satisfaction.
* Supporting strategic decision-making.
* Increasing long-term revenue.

---

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

* Telecom Analytics
* Customer Behavior Analysis
* Feature Engineering
* Machine Learning Classification
* Business Intelligence
* Customer Retention Analytics
* Feature Importance Analysis
* Model Evaluation
* Business Insight Generation
* Technical Documentation

---

## 🔮 Future Enhancements

* XGBoost Implementation
* Hyperparameter Optimization
* Deep Learning Models
* Customer Retention Dashboard
* Streamlit Web Application
* Real-Time Churn Prediction System
* Cloud Deployment

---

## 👨‍💻 Author

### Vijayaragavan U

Bachelor of Engineering (B.E.) – Computer Science and Engineering

Saranathan College of Engineering

Tiruchirappalli, Tamil Nadu, India

### Internship Details

* Organization: CodeTech IT Solutions Pvt. Ltd.
* Internship Domain: Machine Learning
* Intern ID: CITS4915
* Duration: 4 Weeks

### Connect With Me

* GitHub: https://github.com/vijayaragavan-dev
* LinkedIn: https://www.linkedin.com/in/vijaya-ragavan-ki10052007
* Portfolio: https://vijayaragavan.vercel.app

---

### ⭐ If you found this project useful, consider giving it a star on GitHub.

**Submitted as part of the Machine Learning Internship at CodeTech IT Solutions Pvt. Ltd. (Intern ID: CITS4915).**
