#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
TELECOM CUSTOMER CHURN ANALYSIS USING MACHINE LEARNING
================================================================================

A comprehensive machine learning project to predict customer churn for a
telecommunications company. This project demonstrates the complete ML workflow
from data loading to model deployment, including exploratory data analysis,
feature engineering, multi-model training, evaluation, and business insights.

Author  : Vijayaragavan U
          B.E Computer Science and Engineering
          Saranathan College of Engineering

Project : CodeTech IT Solutions Internship - Telecom Analytics
Version  : 1.0
Python   : 3.8+

================================================================================
CHURN PREDICTION PIPELINE
================================================================================

1. Import Libraries
2. Load Dataset (or generate synthetic data)
3. Dataset Exploration
4. Missing Value Analysis
5. Data Cleaning
6. Data Encoding
7. Exploratory Data Analysis & Visualizations
8. Feature Engineering
9. Train-Test Split
10. Model Training (Logistic Regression, Decision Tree, Random Forest)
11. Model Prediction
12. Model Evaluation
13. Feature Importance Analysis
14. Business Insights Generation
15. Model Saving
16. Final Summary
================================================================================
"""

# =============================================================================
# PHASE 1: IMPORT LIBRARIES
# =============================================================================

import os
import sys
import warnings
import textwrap
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import pickle
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')

# =============================================================================
# PROJECT CONFIGURATION
# =============================================================================


class Config:
    """Central configuration for paths, random state, and hyperparameters."""
    DATA_PATH = os.path.join('data', 'telecom_churn.csv')
    SCREENSHOTS_DIR = 'screenshots'
    OUTPUTS_DIR = 'outputs'
    MODELS_DIR = 'models'
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    N_SAMPLES = 7043


for _dir in [Config.SCREENSHOTS_DIR, Config.OUTPUTS_DIR, Config.MODELS_DIR]:
    os.makedirs(_dir, exist_ok=True)


# =============================================================================
# PHASE 2a: SYNTHETIC DATA GENERATION (fallback)
# =============================================================================


def generate_telecom_dataset(n_samples=7043, random_state=42):
    """
    Generate a realistic synthetic telecom customer churn dataset.

    The data mimics real-world telecom churn patterns:
    - Higher churn for month-to-month contracts
    - Higher churn for fiber optic internet
    - Lower churn for long-tenure customers
    - Higher churn for electronic check payment method
    """
    np.random.seed(random_state)

    customer_ids = [f'CUST-{i:05d}' for i in range(1, n_samples + 1)]

    gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.5, 0.5])
    senior_citizen = np.random.choice([0, 1], n_samples, p=[0.84, 0.16])
    partner = np.random.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52])
    dependents = np.random.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70])
    tenure = np.clip(
        np.random.exponential(scale=30, size=n_samples).astype(int), 1, 72
    )
    phone_service = np.random.choice(['Yes', 'No'], n_samples, p=[0.90, 0.10])
    multiple_lines = np.random.choice(
        ['Yes', 'No', 'No phone service'], n_samples, p=[0.45, 0.45, 0.10]
    )
    internet_service = np.random.choice(
        ['DSL', 'Fiber optic', 'No'], n_samples, p=[0.25, 0.44, 0.31]
    )
    contract = np.random.choice(
        ['Month-to-month', 'One year', 'Two year'], n_samples,
        p=[0.55, 0.24, 0.21]
    )
    paperless_billing = np.random.choice(
        ['Yes', 'No'], n_samples, p=[0.59, 0.41]
    )
    payment_method = np.random.choice(
        ['Electronic check', 'Mailed check',
         'Bank transfer (automatic)', 'Credit card (automatic)'],
        n_samples, p=[0.34, 0.22, 0.22, 0.22]
    )

    df = pd.DataFrame({
        'customerID': customer_ids,
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
    })

    no_internet_mask = df['InternetService'] == 'No'
    has_internet_mask = df['InternetService'] != 'No'
    n_internet = has_internet_mask.sum()

    internet_services = [
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    for service in internet_services:
        values = np.array(['No internet service'] * n_samples, dtype=object)
        values[has_internet_mask] = np.random.choice(
            ['Yes', 'No'], n_internet, p=[0.4, 0.6]
        )
        df[service] = values

    base_charge = np.random.uniform(18, 30, n_samples)
    internet_charge = np.where(
        df['InternetService'] == 'Fiber optic',
        np.random.uniform(50, 100, n_samples),
        np.where(df['InternetService'] == 'DSL',
                 np.random.uniform(20, 55, n_samples), 0)
    )
    service_charge = np.zeros(n_samples)
    for svc in internet_services:
        service_charge += (df[svc] == 'Yes').astype(int) * np.random.uniform(5, 15)
    phone_charge = (df['PhoneService'] == 'Yes').astype(int) * np.random.uniform(10, 30, n_samples)

    df['MonthlyCharges'] = np.clip(
        base_charge + internet_charge + service_charge + phone_charge,
        18, 120
    ).round(2)
    df['TotalCharges'] = (
        df['MonthlyCharges'] * df['tenure'] * np.random.uniform(0.9, 1.1, n_samples)
    ).round(2)

    churn_prob = (
        0.05
        + (df['Contract'] == 'Month-to-month') * 0.25
        + (df['Contract'] == 'One year') * 0.05
        + (df['InternetService'] == 'Fiber optic') * 0.10
        + (df['InternetService'] == 'DSL') * 0.02
        + (df['TechSupport'] == 'No') * 0.05
        + (df['OnlineSecurity'] == 'No') * 0.05
        + (1 - df['tenure'] / 72) * 0.20
        + ((df['MonthlyCharges'] - 18) / (120 - 18)) * 0.10
        + (df['PaymentMethod'] == 'Electronic check') * 0.05
        + (df['Partner'] == 'No') * 0.03
        + (df['Dependents'] == 'No') * 0.02
        - (df['Contract'] == 'Two year') * 0.10
    )
    churn_prob = np.clip(churn_prob, 0.01, 0.95)
    df['Churn'] = np.where(np.random.random(n_samples) < churn_prob, 'Yes', 'No')

    return df


# =============================================================================
# PHASE 2b: LOAD DATASET
# =============================================================================


def load_data():
    """
    Load the telecom churn dataset from CSV.
    If the CSV file does not exist, generate a synthetic dataset and save it.
    """
    print('\n' + '=' * 60)
    print('PHASE 2: LOADING DATASET')
    print('=' * 60)

    if os.path.exists(Config.DATA_PATH):
        print(f'[INFO] Loading dataset from: {Config.DATA_PATH}')
        df = pd.read_csv(Config.DATA_PATH)
        print(f'[INFO] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns')
    else:
        print('[INFO] CSV not found. Generating synthetic telecom churn dataset...')
        df = generate_telecom_dataset(Config.N_SAMPLES, Config.RANDOM_STATE)
        os.makedirs(os.path.dirname(Config.DATA_PATH), exist_ok=True)
        df.to_csv(Config.DATA_PATH, index=False)
        print(f'[INFO] Synthetic dataset saved to: {Config.DATA_PATH}')
        print(f'[INFO] Generated {df.shape[0]:,} rows x {df.shape[1]} columns')

    return df


# =============================================================================
# PHASE 3: DATASET EXPLORATION
# =============================================================================


def explore_data(df):
    """
    Perform initial dataset exploration:
    - Shape, info, data types, statistical summary
    - Save all findings to outputs/dataset_summary.txt
    """
    print('\n' + '=' * 60)
    print('PHASE 3: DATASET EXPLORATION')
    print('=' * 60)

    print(f'\n[INFO] Dataset Shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns\n')
    print('[INFO] First 5 rows:')
    print(df.head().to_string())
    print('\n[INFO] Data Types:')
    print(df.dtypes.to_string())
    print('\n[INFO] Statistical Summary (Numerical Features):')
    print(df.describe().to_string())

    summary_path = os.path.join(Config.OUTPUTS_DIR, 'dataset_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('=' * 60 + '\n')
        f.write('DATASET SUMMARY REPORT\n')
        f.write(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write('=' * 60 + '\n\n')
        f.write(f'Dataset Shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns\n\n')
        f.write('-' * 40 + '\n')
        f.write('COLUMN DATA TYPES\n')
        f.write('-' * 40 + '\n')
        f.write(df.dtypes.to_string() + '\n\n')
        f.write('-' * 40 + '\n')
        f.write('STATISTICAL SUMMARY (NUMERICAL)\n')
        f.write('-' * 40 + '\n')
        f.write(df.describe().to_string() + '\n\n')
        f.write('-' * 40 + '\n')
        f.write('FIRST 10 ROWS\n')
        f.write('-' * 40 + '\n')
        f.write(df.head(10).to_string() + '\n\n')

    print(f'\n[INFO] Dataset summary saved to: {summary_path}')
    return summary_path


# =============================================================================
# PHASE 4: MISSING VALUE ANALYSIS
# =============================================================================


def analyze_missing_values(df):
    """
    Analyze missing values (NaN) and empty string ('') values in the dataset.
    """
    print('\n' + '=' * 60)
    print('PHASE 4: MISSING VALUE ANALYSIS')
    print('=' * 60)

    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0]

    if len(null_cols) > 0:
        print('\n[WARNING] Columns with missing values (NaN):')
        for col, count in null_cols.items():
            print(f'  -> {col}: {count} ({count / len(df) * 100:.2f}%)')
    else:
        print('\n[INFO] No missing values (NaN) detected.')

    print('\n[INFO] Checking for empty string values...')
    empty_found = False
    for col in df.select_dtypes(include=['object']).columns:
        empty_count = (df[col].str.strip() == '').sum()
        if empty_count > 0:
            print(f'  -> {col}: {empty_count} empty strings')
            empty_found = True
    if not empty_found:
        print('  -> No empty string values detected.')

    return null_cols


# =============================================================================
# PHASE 5: DATA CLEANING
# =============================================================================


def clean_data(df):
    """
    Clean the dataset by handling missing values, empty strings,
    and incorrect data types.

    - Numerical columns: median imputation
    - Categorical columns: mode imputation
    - TotalCharges: convert to numeric (coerce errors)
    - customerID: drop (not a predictive feature)
    """
    print('\n' + '=' * 60)
    print('PHASE 5: DATA CLEANING')
    print('=' * 60)

    df_clean = df.copy()

    if 'customerID' in df_clean.columns:
        df_clean.drop('customerID', axis=1, inplace=True)
        print('[INFO] Dropped customerID column (non-predictive identifier).')

    if 'TotalCharges' in df_clean.columns:
        original_dtype = df_clean['TotalCharges'].dtype
        df_clean['TotalCharges'] = pd.to_numeric(
            df_clean['TotalCharges'], errors='coerce'
        )
        print(f'[INFO] Converted TotalCharges from {original_dtype} to numeric.')

    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            empty_mask = (df_clean[col].str.strip() == '')
            if empty_mask.any():
                df_clean[col] = df_clean[col].replace(r'^\s*$', np.nan, regex=True)
                print(f'[INFO] Converted empty strings to NaN in column: {col}')

    num_cols = df_clean.select_dtypes(include=[np.number]).columns
    cat_cols = df_clean.select_dtypes(include=['object']).columns

    for col in num_cols:
        if df_clean[col].isnull().any():
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f'[INFO] Imputed {df_clean[col].isnull().sum()} NaN in {col} with median ({median_val:.2f})')

    for col in cat_cols:
        if df_clean[col].isnull().any():
            mode_val = df_clean[col].mode()[0]
            df_clean[col].fillna(mode_val, inplace=True)
            print(f'[INFO] Imputed {df_clean[col].isnull().sum()} NaN in {col} with mode ({mode_val})')

    print(f'\n[INFO] Data cleaning complete. Shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]:,} columns')
    print(f'[INFO] Numerical columns ({len(num_cols)}): {list(num_cols)}')
    print(f'[INFO] Categorical columns ({len(cat_cols)}): {list(cat_cols)}')

    return df_clean


# =============================================================================
# PHASE 6: DATA ENCODING
# =============================================================================


def encode_data(df):
    """
    Encode categorical variables using LabelEncoder.

    For binary categorical variables (Yes/No, Male/Female), LabelEncoder maps
    to 0/1. For multi-class categoricals, each category gets a unique integer.
    Target variable 'Churn' is encoded: Yes -> 1, No -> 0.

    Returns:
        df_encoded: DataFrame with all categoricals encoded as integers
        encoders: dict of LabelEncoder objects for each encoded column
        feature_names: list of feature column names (excluding target)
    """
    print('\n' + '=' * 60)
    print('PHASE 6: DATA ENCODING')
    print('=' * 60)

    df_encoded = df.copy()
    encoders = {}

    cat_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
    print(f'[INFO] Categorical columns to encode ({len(cat_cols)}): {cat_cols}')

    for col in cat_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoders[col] = le
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print(f'  -> {col}: {mapping}')

    num_cols = df_encoded.select_dtypes(include=[np.number]).columns.tolist()
    feature_names = [c for c in num_cols if c != 'Churn']

    print(f'\n[INFO] Encoding complete. All columns are now numeric.')
    print(f'[INFO] Feature columns ({len(feature_names)}): {feature_names}')
    print(f'[INFO] Target column: Churn')

    return df_encoded, encoders, feature_names


# =============================================================================
# PHASE 7: EXPLORATORY DATA ANALYSIS & VISUALIZATIONS
# =============================================================================


def perform_eda(df_original, df_encoded):
    """
    Generate 7 professional visualizations for the EDA report.

    1. Churn Distribution
    2. Correlation Heatmap
    3. Contract Type vs Churn
    4. Monthly Charges vs Churn
    5. Tenure vs Churn
    6. Feature Importance (placeholder - actual plot after model training)
    7. Confusion Matrix (placeholder - actual plot after model evaluation)
    """
    print('\n' + '=' * 60)
    print('PHASE 7: EXPLORATORY DATA ANALYSIS')
    print('=' * 60)
    print('[INFO] Generating visualizations...\n')

    sns.set_style('whitegrid')
    plt.rcParams.update({
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
    })

    # ---- Visualization 1: Churn Distribution ----
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    churn_counts = df_original['Churn'].value_counts()
    churn_pct = df_original['Churn'].value_counts(normalize=True) * 100
    colors = ['#4CAF50', '#F44336']
    bars = ax1.bar(churn_counts.index, churn_counts.values,
                   color=colors, edgecolor='white', width=0.5)
    for bar, pct in zip(bars, churn_pct):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                 f'{pct:.1f}%', ha='center', va='bottom', fontsize=13, fontweight='bold')
    ax1.set_title('Customer Churn Distribution', fontweight='bold', pad=15)
    ax1.set_xlabel('Churn', fontweight='bold')
    ax1.set_ylabel('Number of Customers', fontweight='bold')
    ax1.set_ylim(0, churn_counts.max() * 1.15)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))
    total = len(df_original)
    ax1.text(0.5, -0.15,
             f'Total Customers: {total:,}  |  Churn Rate: {churn_pct.get("Yes", 0):.1f}%',
             transform=ax1.transAxes, ha='center', fontsize=11,
             style='italic', fontweight='bold')
    plt.tight_layout()
    fig1.savefig(os.path.join(Config.SCREENSHOTS_DIR, 'churn_distribution.png'))
    plt.close(fig1)
    print('  [SAVED] churn_distribution.png')

    # ---- Visualization 2: Correlation Heatmap ----
    numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns
    corr = df_encoded[numeric_cols].corr()
    fig2, ax2 = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5, cbar_kws={'shrink': 0.8},
                annot=True, fmt='.2f', annot_kws={'fontsize': 7}, ax=ax2)
    ax2.set_title('Feature Correlation Heatmap', fontweight='bold', pad=15)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    fig2.savefig(os.path.join(Config.SCREENSHOTS_DIR, 'correlation_heatmap.png'))
    plt.close(fig2)
    print('  [SAVED] correlation_heatmap.png')

    # ---- Visualization 3: Contract Type vs Churn ----
    fig3, ax3 = plt.subplots(figsize=(9, 6))
    contract_order = ['Month-to-month', 'One year', 'Two year']
    ct = pd.crosstab(df_original['Contract'], df_original['Churn'],
                     normalize='index') * 100
    ct = ct.reindex(contract_order)
    ct.plot(kind='bar', ax=ax3, color=['#4CAF50', '#F44336'],
            edgecolor='white', width=0.7)
    ax3.set_title('Contract Type vs Churn Rate', fontweight='bold', pad=15)
    ax3.set_xlabel('Contract Type', fontweight='bold')
    ax3.set_ylabel('Percentage of Customers (%)', fontweight='bold')
    ax3.legend(title='Churn', loc='upper right')
    ax3.set_xticklabels(ax3.get_xticklabels(), rotation=0)
    for container in ax3.containers:
        ax3.bar_label(container, fmt='%.1f%%', fontsize=10, fontweight='bold')
    plt.tight_layout()
    fig3.savefig(os.path.join(Config.SCREENSHOTS_DIR, 'contract_vs_churn.png'))
    plt.close(fig3)
    print('  [SAVED] contract_vs_churn.png')

    # ---- Visualization 4: Monthly Charges vs Churn ----
    fig4, axes4 = plt.subplots(1, 2, figsize=(14, 6))
    colors_2 = {'No': '#4CAF50', 'Yes': '#F44336'}

    sns.boxplot(x='Churn', y='MonthlyCharges', data=df_original,
                palette=colors_2, ax=axes4[0])
    axes4[0].set_title('Monthly Charges Distribution by Churn (Box Plot)',
                       fontweight='bold', pad=10)
    axes4[0].set_xlabel('Churn', fontweight='bold')
    axes4[0].set_ylabel('Monthly Charges ($)', fontweight='bold')

    for churn_val in ['No', 'Yes']:
        subset = df_original[df_original['Churn'] == churn_val]['MonthlyCharges']
        sns.kdeplot(subset, ax=axes4[1], label=f'Churn = {churn_val}',
                    fill=True, alpha=0.4, color=colors_2[churn_val],
                    linewidth=2.5)
    axes4[1].set_title('Monthly Charges Distribution by Churn (KDE)',
                       fontweight='bold', pad=10)
    axes4[1].set_xlabel('Monthly Charges ($)', fontweight='bold')
    axes4[1].set_ylabel('Density', fontweight='bold')
    axes4[1].legend(fontsize=11)

    plt.tight_layout()
    fig4.savefig(os.path.join(Config.SCREENSHOTS_DIR, 'monthly_charges_vs_churn.png'))
    plt.close(fig4)
    print('  [SAVED] monthly_charges_vs_churn.png')

    # ---- Visualization 5: Tenure vs Churn ----
    fig5, axes5 = plt.subplots(1, 2, figsize=(14, 6))

    sns.boxplot(x='Churn', y='tenure', data=df_original,
                palette=colors_2, ax=axes5[0])
    axes5[0].set_title('Tenure Distribution by Churn (Box Plot)',
                       fontweight='bold', pad=10)
    axes5[0].set_xlabel('Churn', fontweight='bold')
    axes5[0].set_ylabel('Tenure (Months)', fontweight='bold')

    for churn_val in ['No', 'Yes']:
        subset = df_original[df_original['Churn'] == churn_val]['tenure']
        sns.kdeplot(subset, ax=axes5[1], label=f'Churn = {churn_val}',
                    fill=True, alpha=0.4, color=colors_2[churn_val],
                    linewidth=2.5)
    axes5[1].set_title('Tenure Distribution by Churn (KDE)',
                       fontweight='bold', pad=10)
    axes5[1].set_xlabel('Tenure (Months)', fontweight='bold')
    axes5[1].set_ylabel('Density', fontweight='bold')
    axes5[1].legend(fontsize=11)

    plt.tight_layout()
    fig5.savefig(os.path.join(Config.SCREENSHOTS_DIR, 'tenure_vs_churn.png'))
    plt.close(fig5)
    print('  [SAVED] tenure_vs_churn.png')

    print('\n[INFO] 5 of 7 visualizations generated. '
          'Feature importance and confusion matrix will be generated after model training.')

    return df_original, df_encoded


# =============================================================================
# PHASE 8: FEATURE ENGINEERING
# =============================================================================


def engineer_features(df_encoded):
    """
    Create derived features to improve model predictive power:
    - AvgChargePerMonth: average monthly charge over tenure
    - IsShortTenure: flag for customers with tenure < 12 months
    - ServiceCount: number of additional services subscribed
    """
    print('\n' + '=' * 60)
    print('PHASE 8: FEATURE ENGINEERING')
    print('=' * 60)

    df_feat = df_encoded.copy()

    df_feat['AvgChargePerMonth'] = (
        df_feat['TotalCharges'] / df_feat['tenure'].replace(0, 1)
    ).round(2)
    print('  [CREATED] AvgChargePerMonth = TotalCharges / tenure')

    df_feat['IsShortTenure'] = (df_feat['tenure'] < 12).astype(int)
    print('  [CREATED] IsShortTenure = 1 if tenure < 12 months else 0')

    service_indicators = [
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies',
        'PhoneService'
    ]
    available_services = [c for c in service_indicators if c in df_feat.columns]
    if available_services:
        df_feat['ServiceCount'] = df_feat[available_services].sum(axis=1)
        print(f'  [CREATED] ServiceCount = sum of subscribed services')

    print(f'\n[INFO] Feature engineering complete. '
          f'Shape: {df_feat.shape[0]:,} rows x {df_feat.shape[1]:,} columns')

    return df_feat


# =============================================================================
# PHASE 9-12: ML PIPELINE (Split, Train, Predict, Evaluate)
# =============================================================================


def ml_pipeline(df, feature_names):
    """
    Complete machine learning pipeline:
    1. Separate features (X) and target (y)
    2. Scale numerical features
    3. Train-test split
    4. Train 3 models (Logistic Regression, Decision Tree, Random Forest)
    5. Evaluate all models
    6. Select best model
    7. Save evaluation metrics to outputs/model_metrics.txt

    Returns:
        best_model: the trained model with highest F1 score
        metrics: dict of evaluation results
    """
    print('\n' + '=' * 60)
    print('PHASE 9: TRAIN-TEST SPLIT')
    print('=' * 60)

    feature_list = [c for c in feature_names if c in df.columns]
    X = df[feature_list]
    y = df['Churn']

    print(f'[INFO] Features ({len(feature_list)}): {feature_list}')
    print(f'[INFO] Target: Churn')
    print(f'[INFO] Class distribution:\n{y.value_counts().to_string()}')

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns,
        index=X.index
    )
    print('[INFO] Features scaled using StandardScaler.')

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE, stratify=y
    )
    print(f'\n[INFO] Training set: {X_train.shape[0]:,} samples')
    print(f'[INFO] Testing set:  {X_test.shape[0]:,} samples')

    # ---- PHASE 10: MODEL TRAINING ----
    print('\n' + '=' * 60)
    print('PHASE 10: MODEL TRAINING')
    print('=' * 60)

    models = {
        'Logistic Regression': LogisticRegression(
            random_state=Config.RANDOM_STATE, max_iter=1000, n_jobs=-1
        ),
        'Decision Tree': DecisionTreeClassifier(
            random_state=Config.RANDOM_STATE, max_depth=10,
            min_samples_split=10, min_samples_leaf=5
        ),
        'Random Forest': RandomForestClassifier(
            random_state=Config.RANDOM_STATE, n_estimators=200,
            max_depth=15, min_samples_split=10,
            min_samples_leaf=5, n_jobs=-1
        ),
    }

    trained_models = {}
    results = []

    for name, model in models.items():
        print(f'\n[INFO] Training: {name}...')
        model.fit(X_train, y_train)
        trained_models[name] = model

        # ---- PHASE 11: PREDICTION ----
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # ---- PHASE 12: MODEL EVALUATION ----
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred)
        recall = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)

        results.append({
            'Model': name,
            'Train Accuracy': train_acc,
            'Test Accuracy': test_acc,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1
        })

        print(f'  -> Train Accuracy:  {train_acc:.4f}')
        print(f'  -> Test Accuracy:   {test_acc:.4f}')
        print(f'  -> Precision:       {precision:.4f}')
        print(f'  -> Recall:          {recall:.4f}')
        print(f'  -> F1 Score:        {f1:.4f}')

        cm = confusion_matrix(y_test, y_test_pred)
        print(f'  -> Confusion Matrix:\n{cm}')

    # ---- Identify Best Model ----
    results_df = pd.DataFrame(results).sort_values('F1 Score', ascending=False)
    best_model_name = results_df.iloc[0]['Model']
    best_model = trained_models[best_model_name]
    best_f1 = results_df.iloc[0]['F1 Score']

    print(f'\n{"=" * 60}')
    print(f'BEST MODEL: {best_model_name} (F1 Score: {best_f1:.4f})')
    print(f'{"=" * 60}')

    # ---- Generate Classification Report ----
    y_test_pred_best = best_model.predict(X_test)
    class_report = classification_report(y_test, y_test_pred_best,
                                         target_names=['No Churn', 'Churn'])

    print(f'\n[INFO] Classification Report ({best_model_name}):')
    print(class_report)

    # ---- Save Model Metrics ----
    metrics_path = os.path.join(Config.OUTPUTS_DIR, 'model_metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write('=' * 60 + '\n')
        f.write('MODEL EVALUATION METRICS\n')
        f.write(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write('=' * 60 + '\n\n')

        f.write('MODEL COMPARISON\n')
        f.write('-' * 40 + '\n')
        for _, row in results_df.iterrows():
            f.write(f'\nModel: {row["Model"]}\n')
            f.write(f'  Train Accuracy:  {row["Train Accuracy"]:.4f}\n')
            f.write(f'  Test Accuracy:   {row["Test Accuracy"]:.4f}\n')
            f.write(f'  Precision:       {row["Precision"]:.4f}\n')
            f.write(f'  Recall:          {row["Recall"]:.4f}\n')
            f.write(f'  F1 Score:        {row["F1 Score"]:.4f}\n\n')

        f.write('=' * 60 + '\n')
        f.write(f'BEST MODEL: {best_model_name}\n')
        f.write('=' * 60 + '\n\n')

        f.write('CLASSIFICATION REPORT\n')
        f.write('-' * 40 + '\n')
        f.write(class_report + '\n')

        cm = confusion_matrix(y_test, y_test_pred_best)
        f.write('CONFUSION MATRIX\n')
        f.write('-' * 40 + '\n')
        f.write(f'             Predicted No    Predicted Yes\n')
        f.write(f'Actual No    {cm[0, 0]:6d}        {cm[0, 1]:6d}\n')
        f.write(f'Actual Yes   {cm[1, 0]:6d}        {cm[1, 1]:6d}\n')

    print(f'[INFO] Model metrics saved to: {metrics_path}')

    # ---- Generate Confusion Matrix Visualization (Plot 7/7 after training) ----
    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    cm_display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['No Churn', 'Churn']
    )
    cm_display.plot(ax=ax_cm, cmap='Blues', values_format='d',
                    colorbar=True)
    ax_cm.set_title(f'Confusion Matrix - {best_model_name}',
                    fontweight='bold', pad=15)
    plt.tight_layout()
    fig_cm.savefig(os.path.join(Config.SCREENSHOTS_DIR, 'confusion_matrix.png'))
    plt.close(fig_cm)
    print('  [SAVED] confusion_matrix.png')

    metrics = {
        'results_df': results_df,
        'best_model_name': best_model_name,
        'best_model': best_model,
        'best_f1': best_f1,
        'classification_report': class_report,
        'confusion_matrix': cm,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_list,
    }

    return metrics


# =============================================================================
# PHASE 13: FEATURE IMPORTANCE ANALYSIS
# =============================================================================


def analyze_feature_importance(metrics):
    """
    Analyze feature importance using the best model (Random Forest preferred).
    Generate a horizontal bar chart of the top 10 most important features.
    """
    print('\n' + '=' * 60)
    print('PHASE 13: FEATURE IMPORTANCE ANALYSIS')
    print('=' * 60)

    model = metrics['best_model']
    feature_names = metrics['feature_names']

    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        importance_type = 'feature_importances_'
        print(f'[INFO] Using {type(model).__name__} feature_importances_')
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
        importance_type = 'coef_'
        print(f'[INFO] Using {type(model).__name__} coefficients (absolute values)')
    else:
        print('[WARNING] Model does not support feature importance.')
        return None

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)

    top_n = 10
    top_features = importance_df.head(top_n)

    print(f'\n[INFO] Top {top_n} Most Important Features:')
    for i, (_, row) in enumerate(top_features.iterrows(), 1):
        print(f'  {i}. {row["Feature"]}: {row["Importance"]:.4f}')

    # ---- Visualization 6: Feature Importance ----
    fig_fi, ax_fi = plt.subplots(figsize=(10, 7))
    colors_importances = plt.cm.Blues_r(
        np.linspace(0.3, 0.9, top_n)
    )
    bars = ax_fi.barh(
        top_features['Feature'].values[::-1],
        top_features['Importance'].values[::-1],
        color=colors_importances[::-1], edgecolor='white', height=0.6
    )
    for bar, val in zip(bars, top_features['Importance'].values[::-1]):
        ax_fi.text(
            bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', fontsize=10, fontweight='bold'
        )
    ax_fi.set_title('Top 10 Features Driving Customer Churn',
                    fontweight='bold', pad=15)
    ax_fi.set_xlabel('Importance Score', fontweight='bold')
    ax_fi.set_ylabel('Feature', fontweight='bold')
    ax_fi.invert_yaxis()
    plt.tight_layout()
    fig_fi.savefig(os.path.join(Config.SCREENSHOTS_DIR, 'feature_importance.png'))
    plt.close(fig_fi)
    print('\n  [SAVED] feature_importance.png')

    return importance_df


# =============================================================================
# PHASE 14: BUSINESS INSIGHTS GENERATION
# =============================================================================


def generate_insights(importance_df, df_original, df_encoded, metrics):
    """
    Generate actionable business insights based on feature importance
    and data analysis. Save insights to outputs/churn_insights.txt.
    """
    print('\n' + '=' * 60)
    print('PHASE 14: BUSINESS INSIGHTS GENERATION')
    print('=' * 60)

    churn_rate = (df_original['Churn'] == 'Yes').mean() * 100
    total_customers = len(df_original)
    churners = (df_original['Churn'] == 'Yes').sum()
    non_churners = (df_original['Churn'] == 'No').sum()

    top_10 = importance_df.head(10)['Feature'].tolist()

    insights = []
    insights.append('=' * 60)
    insights.append('CUSTOMER CHURN BUSINESS INSIGHTS REPORT')
    insights.append(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    insights.append('=' * 60)
    insights.append('')

    insights.append('1. EXECUTIVE SUMMARY')
    insights.append('-' * 40)
    insights.append(f'Total Customers Analyzed: {total_customers:,}')
    insights.append(f'Customers Who Churned:    {churners:,} ({churn_rate:.1f}%)')
    insights.append(f'Customers Who Stayed:     {non_churners:,} ({100 - churn_rate:.1f}%)')
    insights.append(f'Best Performing Model:    {metrics["best_model_name"]}')
    insights.append(f'Model F1 Score:           {metrics["best_f1"]:.4f}')
    insights.append('')

    insights.append('2. TOP CHURN DRIVERS (Feature Importance Ranking)')
    insights.append('-' * 40)
    insights.append('')
    insights.append(f'The following features are the top 10 predictors of customer churn:')
    insights.append('')

    explanations = {
        'Contract': (
            'Customers on month-to-month contracts have the highest churn rate because they '
            'are not locked into long-term commitments. They can leave anytime without '
            'penalties. Offering annual or bi-annual contracts with discounts can '
            'significantly reduce churn.'
        ),
        'tenure': (
            'New customers (low tenure) are much more likely to churn than long-standing '
            'customers. This suggests a critical "onboarding window" in the first 6-12 months '
            'where targeted retention efforts are most impactful.'
        ),
        'MonthlyCharges': (
            'Customers paying higher monthly charges are more sensitive to price and more '
            'likely to churn. This indicates that high-value customers need additional '
            'perceived value through premium support, loyalty perks, or bundling.'
        ),
        'InternetService': (
            'Fiber optic customers show higher churn despite paying for premium service. '
            'This may indicate service quality issues (outages, slow speeds) or strong '
            'competitor offers in the fiber segment.'
        ),
        'TotalCharges': (
            'Total charges reflect the customer\'s lifetime value. Lower total charges '
            'correlate with higher churn, reinforcing that newer customers are at greater risk.'
        ),
        'OnlineSecurity': (
            'Customers without online security are more likely to churn. Security offerings '
            'increase customer stickiness by creating an additional service dependency.'
        ),
        'TechSupport': (
            'Customers who do not subscribe to tech support are more likely to churn. '
            'Access to technical support improves customer satisfaction and loyalty.'
        ),
        'PaymentMethod': (
            'Customers using electronic check payments have higher churn rates compared to '
            'automatic payment methods. This may correlate with less engaged or financially '
            'unstable customers.'
        ),
        'SeniorCitizen': (
            'Senior citizens show different churn patterns, often being more loyal once '
            'onboarded but potentially more sensitive to service quality changes.'
        ),
        'Partner': (
            'Customers without a partner are more likely to churn. Single-person households '
            'may have less brand loyalty and are easier to poach by competitors.'
        ),
    }

    for i, feature in enumerate(top_10, 1):
        imp_val = importance_df[importance_df['Feature'] == feature]['Importance'].values[0]
        insights.append(f'  {i}. {feature} (Importance: {imp_val:.4f})')
        explanation = explanations.get(feature, (
            f'{feature} is a statistically significant predictor of churn. '
            'Further business analysis is recommended to understand the underlying drivers.'
        ))
        insights.append(f'     {explanation}')
        insights.append('')

    insights.append('3. BUSINESS RECOMMENDATIONS')
    insights.append('-' * 40)
    insights.append('')
    recommendations = [
        'Promote Long-Term Contracts: Offer incentives (discounts, free months) for customers '
        'to switch from month-to-month to 1-year or 2-year contracts. This single change has '
        'the highest impact on reducing churn.',
        'Improve Onboarding for New Customers: Implement a 90-day onboarding program with '
        'proactive check-ins, setup assistance, and educational content to build habit and '
        'satisfaction early in the customer journey.',
        'Enhance Fiber Optic Service Quality: Investigate and resolve issues specific to fiber '
        'optic customers. Consider price adjustments or value-added services to retain this segment.',
        'Bundle Security & Tech Support: Promote online security and tech support as free or '
        'low-cost add-ons during the onboarding phase to increase service adoption and stickiness.',
        'Encourage Automatic Payments: Offer discounts for customers who switch from electronic '
        'check to automatic payment methods (bank transfer or credit card).',
        'Implement a Loyalty Program: Reward long-tenure customers with exclusive benefits, '
        'discounts, or priority service to reinforce their loyalty.',
        'Targeted Retention for High-Value Customers: Identify customers with high monthly charges '
        'and offer personalized retention packages before they reach the decision to churn.',
    ]
    for i, rec in enumerate(recommendations, 1):
        insights.append(f'  {i}. {rec}')
        insights.append('')

    insights.append('4. MODEL PERFORMANCE SUMMARY')
    insights.append('-' * 40)
    insights.append(f'  Best Model:           {metrics["best_model_name"]}')
    insights.append(f'  F1 Score:             {metrics["best_f1"]:.4f}')
    insights.append(f'  Test Accuracy:        {metrics["results_df"].iloc[0]["Test Accuracy"]:.4f}')
    insights.append(f'  Precision:            {metrics["results_df"].iloc[0]["Precision"]:.4f}')
    insights.append(f'  Recall:               {metrics["results_df"].iloc[0]["Recall"]:.4f}')
    insights.append('')
    insights.append('  Comparison:')
    for _, row in metrics['results_df'].iterrows():
        insights.append(f'    {row["Model"]:25s}  F1: {row["F1 Score"]:.4f}  '
                        f'Acc: {row["Test Accuracy"]:.4f}')
    insights.append('')

    insights.append('=' * 60)
    insights.append('END OF REPORT')
    insights.append('=' * 60)

    insights_text = '\n'.join(insights)
    print(insights_text)

    insights_path = os.path.join(Config.OUTPUTS_DIR, 'churn_insights.txt')
    with open(insights_path, 'w', encoding='utf-8') as f:
        f.write(insights_text)

    print(f'\n[INFO] Business insights saved to: {insights_path}')
    return insights_path


# =============================================================================
# PHASE 15: MODEL SAVING
# =============================================================================


def save_model(model, metrics):
    """
    Save the best trained model to models/churn_prediction_model.pkl
    using pickle serialization.
    """
    print('\n' + '=' * 60)
    print('PHASE 15: MODEL SAVING')
    print('=' * 60)

    model_path = os.path.join(Config.MODELS_DIR, 'churn_prediction_model.pkl')
    model_data = {
        'model': model,
        'model_name': metrics['best_model_name'],
        'f1_score': metrics['best_f1'],
        'features': metrics['feature_names'],
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    try:
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        model_size = os.path.getsize(model_path) / 1024
        print(f'[INFO] Model saved to: {model_path}')
        print(f'[INFO] Model size: {model_size:.2f} KB')
        print(f'[INFO] Model type: {metrics["best_model_name"]}')
        print(f'[INFO] F1 Score: {metrics["best_f1"]:.4f}')
        print()
        print('-' * 40)
        print('  TELECOM CUSTOMER CHURN MODEL SAVED SUCCESSFULLY')
        print('-' * 40)
    except Exception as e:
        print(f'[ERROR] Failed to save model: {e}')


# =============================================================================
# PHASE 16: FINAL SUMMARY
# =============================================================================


def print_summary(metrics, importance_df):
    """
    Print a comprehensive final summary of the project execution.
    """
    print('\n' + '=' * 60)
    print('PHASE 16: PROJECT SUMMARY')
    print('=' * 60)

    churn_rate = metrics.get('churn_rate', 'N/A')

    summary = f'''
{'=' * 60}
TELECOM CUSTOMER CHURN ANALYSIS - COMPLETE
{'=' * 60}

PROJECT EXECUTION SUMMARY
{'-' * 40}
  Date/Time:     {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
  Total Phases:  16

BEST MODEL
{'-' * 40}
  Model:         {metrics['best_model_name']}
  F1 Score:      {metrics['best_f1']:.4f}
  Accuracy:      {metrics['results_df'].iloc[0]['Test Accuracy']:.4f}
  Precision:     {metrics['results_df'].iloc[0]['Precision']:.4f}
  Recall:        {metrics['results_df'].iloc[0]['Recall']:.4f}

MODEL COMPARISON
{'-' * 40}'''
    for _, row in metrics['results_df'].iterrows():
        summary += f'\n  {row["Model"]:25s}  F1: {row["F1 Score"]:.4f}  Acc: {row["Test Accuracy"]:.4f}'

    summary += f'''

TOP 5 CHURN DRIVERS
{'-' * 40}'''
    for i, (_, row) in enumerate(importance_df.head(5).iterrows(), 1):
        summary += f'\n  {i}. {row["Feature"]:25s}  Importance: {row["Importance"]:.4f}'

    summary += f'''

OUTPUTS GENERATED
{'-' * 40}
  1. outputs/dataset_summary.txt      - Dataset exploration summary
  2. outputs/model_metrics.txt        - Model evaluation metrics
  3. outputs/churn_insights.txt       - Business insights report

VISUALIZATIONS GENERATED
{'-' * 40}
  1. screenshots/churn_distribution.png
  2. screenshots/correlation_heatmap.png
  3. screenshots/contract_vs_churn.png
  4. screenshots/monthly_charges_vs_churn.png
  5. screenshots/tenure_vs_churn.png
  6. screenshots/feature_importance.png
  7. screenshots/confusion_matrix.png

MODEL EXPORT
{'-' * 40}
  models/churn_prediction_model.pkl

{'=' * 60}
PROJECT COMPLETED SUCCESSFULLY
{'=' * 60}
'''
    print(summary)


# =============================================================================
# MAIN EXECUTION
# =============================================================================


def main():
    """
    Main execution function that orchestrates the complete telecom churn
    analysis pipeline from data loading to model deployment.
    """
    print('=' * 60)
    print('  TELECOM CUSTOMER CHURN ANALYSIS')
    print('  Using Machine Learning for Customer Retention')
    print('=' * 60)
    print(f'  Started: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'  Python:  {sys.version}')
    print('=' * 60)

    try:
        df = load_data()
    except Exception as e:
        print(f'[ERROR] Failed to load data: {e}')
        sys.exit(1)

    try:
        explore_data(df)
    except Exception as e:
        print(f'[ERROR] Data exploration failed: {e}')

    try:
        analyze_missing_values(df)
    except Exception as e:
        print(f'[ERROR] Missing value analysis failed: {e}')

    try:
        df_clean = clean_data(df)
    except Exception as e:
        print(f'[ERROR] Data cleaning failed: {e}')
        sys.exit(1)

    try:
        df_encoded, encoders, feature_names = encode_data(df_clean)
    except Exception as e:
        print(f'[ERROR] Data encoding failed: {e}')
        sys.exit(1)

    try:
        perform_eda(df, df_encoded)
    except Exception as e:
        print(f'[ERROR] EDA failed: {e}')

    try:
        df_features = engineer_features(df_encoded)
    except Exception as e:
        print(f'[ERROR] Feature engineering failed: {e}')

    try:
        new_feature_names = feature_names + [
            c for c in df_features.columns
            if c not in df_encoded.columns and c != 'Churn'
        ]
        metrics = ml_pipeline(df_features, new_feature_names)
    except Exception as e:
        print(f'[ERROR] ML pipeline failed: {e}')
        import traceback
        traceback.print_exc()
        sys.exit(1)

    try:
        importance_df = analyze_feature_importance(metrics)
    except Exception as e:
        print(f'[ERROR] Feature importance analysis failed: {e}')
        importance_df = pd.DataFrame({'Feature': [], 'Importance': []})

    metrics['churn_rate'] = (df['Churn'] == 'Yes').mean() * 100

    try:
        generate_insights(importance_df, df, df_encoded, metrics)
    except Exception as e:
        print(f'[ERROR] Business insights generation failed: {e}')

    try:
        save_model(metrics['best_model'], metrics)
    except Exception as e:
        print(f'[ERROR] Model saving failed: {e}')

    try:
        print_summary(metrics, importance_df)
    except Exception as e:
        print(f'[ERROR] Summary generation failed: {e}')

    print(f'\n[INFO] Project finished: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print('[INFO] Thank you for using Telecom Customer Churn Analysis!')


if __name__ == '__main__':
    main()
