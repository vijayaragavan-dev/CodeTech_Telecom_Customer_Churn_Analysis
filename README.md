# Telecom Customer Churn Analysis Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/)

---

## Project Overview

This project builds a **production-ready**, **beginner-friendly** machine learning system to predict customer churn for a telecommunications company. It demonstrates the **complete end-to-end ML workflow** — from data loading and exploratory analysis through model training, evaluation, and business insight generation.

The system compares three classification algorithms (Logistic Regression, Decision Tree, and Random Forest), automatically selects the best performer, identifies the key drivers of churn, and delivers actionable business recommendations.

---

## Business Problem

Customer churn (also called customer attrition) occurs when customers stop doing business with a company. In the telecom industry, **acquiring a new customer costs 5 to 25 times more than retaining an existing one**. This makes churn prediction one of the highest-ROI applications of machine learning in telecommunications.

Key business impacts of churn:
- **Revenue loss**: Each churned customer represents lost recurring revenue
- **High acquisition costs**: Marketing and sales spend to replace lost customers
- **Brand perception**: High churn rates signal poor customer satisfaction
- **Network underutilization**: Infrastructure costs are spread across fewer customers

This project helps telecom companies **identify at-risk customers early** so that retention teams can intervene with targeted offers, improved service, or personalized outreach — ultimately reducing churn and increasing customer lifetime value (CLV).

---

## Project Objectives

| Objective | Description |
|-----------|-------------|
| **Predict Churn** | Build ML models to accurately predict whether a customer will churn |
| **Identify Drivers** | Discover the top factors that cause customers to leave |
| **Compare Models** | Evaluate Logistic Regression, Decision Tree, and Random Forest |
| **Generate Insights** | Produce business-ready insights and actionable recommendations |
| **Production Ready** | Save the best model as a pickle file for deployment |

---

## Dataset Information

The dataset represents **7,043 telecom customers** with **21 attributes** covering demographics, account information, service subscriptions, and churn status.

**Source**: The data is synthetically generated to mirror the well-known Telcom Customer Churn dataset from Kaggle, with realistic distributions and business-logic-driven churn patterns.

| Statistic | Value |
|-----------|-------|
| Total Customers | 7,043 |
| Features | 20 (after dropping customerID) |
| Target Variable | Churn (Yes / No) |
| Churn Rate | ~26% |
| Data Type | Mixed (Numerical + Categorical) |

---

## Feature Descriptions

### Demographic Features
| Feature | Type | Description |
|---------|------|-------------|
| `gender` | Categorical | Male / Female |
| `SeniorCitizen` | Binary | 1 if senior citizen, 0 otherwise |
| `Partner` | Categorical | Whether the customer has a partner (Yes / No) |
| `Dependents` | Categorical | Whether the customer has dependents (Yes / No) |

### Account Information
| Feature | Type | Description |
|---------|------|-------------|
| `tenure` | Numerical | Number of months the customer has stayed with the company |
| `Contract` | Categorical | Type of contract (Month-to-month, One year, Two year) |
| `PaperlessBilling` | Categorical | Whether the customer uses paperless billing (Yes / No) |
| `PaymentMethod` | Categorical | Payment method (Electronic check, Mailed check, Bank transfer, Credit card) |
| `MonthlyCharges` | Numerical | Monthly amount charged to the customer |
| `TotalCharges` | Numerical | Total amount charged to the customer |

### Service Subscriptions
| Feature | Type | Description |
|---------|------|-------------|
| `PhoneService` | Categorical | Whether the customer has phone service (Yes / No) |
| `MultipleLines` | Categorical | Multiple phone lines (Yes / No / No phone service) |
| `InternetService` | Categorical | Type of internet service (DSL, Fiber optic, No) |
| `OnlineSecurity` | Categorical | Online security add-on (Yes / No / No internet service) |
| `OnlineBackup` | Categorical | Online backup add-on (Yes / No / No internet service) |
| `DeviceProtection` | Categorical | Device protection add-on (Yes / No / No internet service) |
| `TechSupport` | Categorical | Tech support add-on (Yes / No / No internet service) |
| `StreamingTV` | Categorical | Streaming TV add-on (Yes / No / No internet service) |
| `StreamingMovies` | Categorical | Streaming movies add-on (Yes / No / No internet service) |

### Target Variable
| Feature | Type | Description |
|---------|------|-------------|
| `Churn` | Categorical | **Target**: Yes = Customer left, No = Customer stayed |

---

## Technology Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.8+ | Core programming language |
| Pandas | 1.3+ | Data manipulation and analysis |
| NumPy | 1.21+ | Numerical computing |
| Matplotlib | 3.4+ | Data visualization |
| Seaborn | 0.11+ | Statistical data visualization |
| Scikit-Learn | 1.0+ | Machine learning algorithms |
| Pickle | (stdlib) | Model serialization |

---

## Machine Learning Workflow

The project follows a structured 16-phase pipeline:

### Phase 1: Import Libraries
Load all required Python packages for data analysis, visualization, and machine learning.

### Phase 2: Load Dataset
Load the telecom churn CSV file. If no file exists, a realistic synthetic dataset is automatically generated with business-logic-driven churn patterns.

### Phase 3: Dataset Exploration
Examine the dataset shape, column data types, statistical summaries, and initial rows. All findings are saved to `outputs/dataset_summary.txt`.

### Phase 4: Missing Value Analysis
Detect missing values (NaN) and empty strings across all columns to understand data quality.

### Phase 5: Data Cleaning
- Drop non-predictive columns (`customerID`)
- Convert `TotalCharges` to numeric
- Impute missing numerical values with median
- Impute missing categorical values with mode (most frequent)

### Phase 6: Data Encoding
Convert all categorical variables into numerical format using `LabelEncoder` from scikit-learn. The target variable `Churn` is encoded as Yes = 1, No = 0.

### Phase 7: Exploratory Data Analysis (EDA)
Generate 7 professional visualizations to understand patterns and relationships in the data:
1. Churn Distribution
2. Correlation Heatmap
3. Contract Type vs Churn
4. Monthly Charges vs Churn
5. Tenure vs Churn
6. Feature Importance (after model training)
7. Confusion Matrix (after model evaluation)

### Phase 8: Feature Engineering
Create derived features that capture additional signal:
- `AvgChargePerMonth`: TotalCharges / tenure
- `IsShortTenure`: Flag for customers with tenure < 12 months
- `ServiceCount`: Number of subscribed services

### Phase 9: Train-Test Split
Split the data into 80% training and 20% testing sets using stratified sampling to maintain class balance. Features are standardized using `StandardScaler`.

### Phase 10: Model Training
Train three classification models on the training data:
- **Logistic Regression**: A linear model that estimates class probabilities
- **Decision Tree**: A tree-based model that learns decision rules
- **Random Forest**: An ensemble of decision trees for robust predictions

### Phase 11: Prediction
Generate predictions on the held-out test set using all three trained models.

### Phase 12: Model Evaluation
Evaluate each model using:
- **Accuracy**: Overall correctness of predictions
- **Precision**: Accuracy of positive (churn) predictions
- **Recall**: Ability to find all churning customers
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Breakdown of correct/incorrect predictions
- **Classification Report**: Detailed per-class metrics

The model with the **highest F1 Score** is automatically selected as the best model.

### Phase 13: Feature Importance Analysis
For tree-based models (Random Forest, Decision Tree), analyze `feature_importances_`. For linear models (Logistic Regression), analyze coefficient magnitudes. The top 10 features are identified and visualized.

### Phase 14: Business Insights Generation
Translate technical findings into business language:
- Identify the top churn drivers
- Explain why each feature impacts churn
- Provide actionable business recommendations
- Save the complete report to `outputs/churn_insights.txt`

### Phase 15: Model Saving
Serialize the best-performing model to `models/churn_prediction_model.pkl` using pickle, along with metadata (model name, F1 score, features list, timestamp).

### Phase 16: Final Summary
Display a comprehensive summary of the entire project, including model comparison, top churn drivers, and all generated outputs.

---

## Algorithms Used

### Logistic Regression
A linear classification algorithm that uses the logistic (sigmoid) function to model the probability of a binary outcome. It finds a linear decision boundary between the classes. Logistic Regression is fast, interpretable, and works well when the relationship between features and the target is approximately linear.

**Pros**: Fast training, highly interpretable (coefficients show feature impact), performs well on linearly separable data
**Cons**: Assumes linear relationships, may underfit complex patterns

### Decision Tree
A non-linear model that recursively splits the data into subsets based on the most informative features. Each split creates a decision node, and the final nodes (leaves) represent the predicted class. Decision trees are intuitive and can capture complex interactions between features.

**Pros**: Easy to visualize and interpret, handles non-linear relationships, no feature scaling needed
**Cons**: Prone to overfitting (requires pruning), can be unstable (small data changes can create very different trees)

### Random Forest
An ensemble method that builds hundreds of decision trees on random subsets of the data and averages their predictions. This reduces overfitting and produces more robust, accurate predictions. Random Forest is one of the most effective off-the-shelf machine learning algorithms.

**Pros**: High accuracy, handles non-linear relationships, provides feature importance scores, resistant to overfitting
**Cons**: Less interpretable than single trees, slower to train, more memory-intensive

---

## Business Insights

Based on the analysis, the **top factors driving customer churn** are:

### 1. Contract Type
Customers on **month-to-month contracts** churn at significantly higher rates than those on annual or bi-annual contracts. Long-term contracts create loyalty and switching costs.

### 2. Tenure
**New customers** (tenure < 12 months) are at the highest risk of churning. The first year is a critical retention window where proactive engagement is most effective.

### 3. Monthly Charges
Customers with **higher monthly charges** are more price-sensitive and more likely to churn. High-value customers need perceived value justification.

### 4. Internet Service Type
**Fiber optic customers** show elevated churn rates despite paying for premium service — potentially indicating service quality issues or competitive offers.

### 5. Service Add-ons
Customers without **online security** and **tech support** subscriptions churn more frequently. These services create product stickiness and customer dependency.

### 6. Payment Method
**Electronic check users** churn more than customers on automatic payment methods. Automatic payments indicate higher engagement and convenience.

### Key Recommendations
- Promote long-term contracts with targeted discounts
- Implement a 90-day onboarding program for new customers
- Investigate fiber optic service quality issues
- Bundle security and tech support as free/low-cost add-ons
- Incentivize automatic payment adoption
- Develop a loyalty program for long-tenure customers

---

## Project Structure

```
CodeTech_Telecom_Customer_Churn_Analysis/
│
├── data/
│   └── telecom_churn.csv              # Telecom customer dataset (7,043 records)
│
├── screenshots/
│   ├── churn_distribution.png          # Distribution of churned vs retained customers
│   ├── correlation_heatmap.png         # Feature correlation matrix
│   ├── contract_vs_churn.png           # Contract type impact on churn
│   ├── monthly_charges_vs_churn.png    # Monthly charges analysis
│   ├── tenure_vs_churn.png             # Customer tenure analysis
│   ├── feature_importance.png          # Top 10 churn drivers
│   └── confusion_matrix.png            # Best model confusion matrix
│
├── outputs/
│   ├── dataset_summary.txt             # Data exploration report
│   ├── model_metrics.txt               # Model evaluation metrics
│   └── churn_insights.txt              # Business insights & recommendations
│
├── models/
│   └── churn_prediction_model.pkl      # Serialized best model
│
├── telecom_churn_analysis.py           # Main analysis script (complete pipeline)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
└── LICENSE                             # MIT License
```

---

## Installation Guide

### Prerequisites
- A computer running **Windows, macOS, or Linux**
- Basic familiarity with the command line

### Step 1: Install Python
1. Go to [python.org](https://www.python.org/downloads/)
2. Download the latest **Python 3.8+** version for your operating system
3. Run the installer
4. **Important**: Check the box "Add Python to PATH" during installation
5. Verify installation by opening a terminal (Command Prompt on Windows) and typing:
   ```
   python --version
   ```

### Step 2: Download the Project
- **Option A (ZIP)**: Download the project as a ZIP file and extract it to a folder
- **Option B (Git)**:
  ```
  git clone <repository-url>
  cd CodeTech_Telecom_Customer_Churn_Analysis
  ```

### Step 3: Open in VS Code (Recommended)
1. Download and install [VS Code](https://code.visualstudio.com/)
2. Open VS Code
3. Go to `File > Open Folder` and select the project folder
4. Open the built-in terminal: `View > Terminal` (or `` Ctrl + ` ``)

### Step 4: Install Dependencies
In the terminal, run:
```
pip install -r requirements.txt
```
This installs all required Python packages (NumPy, Pandas, Matplotlib, Seaborn, Scikit-Learn).

> **Tip**: It's recommended to use a virtual environment:
> ```
> python -m venv venv
> source venv/bin/activate    # On macOS/Linux
> venv\Scripts\activate       # On Windows
> pip install -r requirements.txt
> ```

### Step 5: Run the Project
```
python telecom_churn_analysis.py
```

The script will:
1. Automatically generate the telecom churn dataset if not present
2. Run the complete 16-phase analysis pipeline
3. Generate all visualizations and output files
4. Save the trained model to `models/churn_prediction_model.pkl`

---

## Outputs Generated

### Text Reports

| File | Content |
|------|---------|
| `outputs/dataset_summary.txt` | Dataset shape, column info, data types, statistical summaries, missing value analysis, churn distribution |
| `outputs/model_metrics.txt` | Model comparison table, best model selection, classification report, confusion matrix |
| `outputs/churn_insights.txt` | Executive summary, top 10 churn drivers with business explanations, recommendations, model performance summary |

### Visualizations

| File | Description |
|------|-------------|
| `screenshots/churn_distribution.png` | Bar chart showing the count and percentage of churned vs retained customers |
| `screenshots/correlation_heatmap.png` | Heatmap of pairwise feature correlations |
| `screenshots/contract_vs_churn.png` | Churn rate across different contract types |
| `screenshots/monthly_charges_vs_churn.png` | Monthly charges distribution for churned and retained customers |
| `screenshots/tenure_vs_churn.png` | Tenure distribution for churned and retained customers |
| `screenshots/feature_importance.png` | Top 10 features driving churn with importance scores |
| `screenshots/confusion_matrix.png` | Confusion matrix for the best-performing model |

### Trained Model

| File | Description |
|------|-------------|
| `models/churn_prediction_model.pkl` | Pickle-serialized best model with metadata |

---

## Evaluation Metrics

The models are compared using these standard classification metrics:

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Accuracy** | (TP + TN) / (TP + TN + FP + FN) | Overall correctness — what fraction of predictions were correct |
| **Precision** | TP / (TP + FP) | When the model predicts churn, how often is it correct? |
| **Recall** | TP / (TP + FN) | What fraction of actual churners did the model catch? |
| **F1 Score** | 2 × (P × R) / (P + R) | Harmonic mean of precision and recall (balanced measure) |

Where:
- **TP** = True Positives (correctly predicted churn)
- **TN** = True Negatives (correctly predicted no-churn)
- **FP** = False Positives (incorrectly predicted churn)
- **FN** = False Negatives (missed churners)

---

## Screenshots

### Churn Distribution
![Churn Distribution](screenshots/churn_distribution.png)

### Correlation Heatmap
![Correlation Heatmap](screenshots/correlation_heatmap.png)

### Contract Type vs Churn
![Contract vs Churn](screenshots/contract_vs_churn.png)

### Monthly Charges vs Churn
![Monthly Charges vs Churn](screenshots/monthly_charges_vs_churn.png)

### Tenure vs Churn
![Tenure vs Churn](screenshots/tenure_vs_churn.png)

### Feature Importance
![Feature Importance](screenshots/feature_importance.png)

### Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)

---

## Future Enhancements

| Enhancement | Description |
|-------------|-------------|
| **XGBoost / LightGBM** | Implement gradient boosting algorithms for potentially higher accuracy |
| **Hyperparameter Tuning** | Use GridSearchCV or Optuna to optimize model parameters |
| **Streamlit Dashboard** | Build an interactive web dashboard for real-time churn exploration |
| **Customer Retention Dashboard** | Business intelligence dashboard showing churn KPIs and segment analytics |
| **Real-Time Churn Prediction** | Deploy model as a REST API using FastAPI or Flask for real-time scoring |
| **Deep Learning** | Experiment with neural networks for complex pattern recognition |
| **SHAP Explanations** | Use SHAP values for model-agnostic, game-theory-based feature explanations |
| **A/B Testing Framework** | Design experiments to validate retention strategies |
| **Customer Segmentation** | Cluster customers into segments for targeted retention campaigns |

---

## Learning Outcomes

By studying this project, you will learn:

- **End-to-End ML Workflow**: How to structure a complete machine learning project from data to deployment
- **Data Preprocessing**: Handling missing values, encoding categorical variables, feature scaling
- **Exploratory Data Analysis**: Creating professional visualizations to uncover patterns
- **Model Comparison**: Training and evaluating multiple algorithms systematically
- **Business Translation**: Converting technical ML results into actionable business insights
- **Production Practices**: Code organization, documentation, error handling, model serialization
- **Version Control**: Using Git for project management (`.gitignore`, commit practices)
- **Documentation**: Writing clear README and project documentation for portfolio/employers

---

## Project Status

This project is **complete and production-ready**. It has been designed and developed as part of a Data Science internship submission for **CodeTech IT Solutions**.

---

## Author

**Vijayaragavan U**

B.E Computer Science and Engineering  
Saranathan College of Engineering  
Tiruchirappalli, Tamil Nadu, India

[![GitHub](https://img.shields.io/badge/GitHub-Profile-blue)](https://github.com/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Profile-blue)](https://linkedin.com/)

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <b>CodeTech IT Solutions Internship Project</b><br>
  <i>Telecom Analytics & Machine Learning</i>
</div>
