import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import os
import urllib.request

def get_data():
    csv_file = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    if not os.path.exists(csv_file):
        print(f"Local dataset {csv_file} not found. Generating a mock dataset for testing...")
        
        # Generate mock data
        np.random.seed(42)
        n_samples = 1470
        
        data = {
            'Age': np.random.randint(18, 60, size=n_samples),
            'BusinessTravel': np.random.choice(['Non-Travel', 'Travel_Frequently', 'Travel_Rarely'], size=n_samples),
            'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], size=n_samples),
            'MonthlyIncome': np.random.randint(2000, 20000, size=n_samples),
            'OverTime': np.random.choice(['Yes', 'No'], size=n_samples),
            'TotalWorkingYears': np.random.randint(0, 40, size=n_samples),
            'JobSatisfaction': np.random.randint(1, 5, size=n_samples),
            'YearsAtCompany': np.random.randint(0, 20, size=n_samples),
            'Attrition': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.16, 0.84])
        }
        
        df = pd.DataFrame(data)
        df.to_csv(csv_file, index=False)
        print(f"Mock dataset created at {csv_file}.")
        
    return pd.read_csv(csv_file)

def main():
    print("Loading data...")
    df = get_data()
    
    # Core Features as per Document 3
    categorical_features = ['BusinessTravel', 'Department', 'OverTime']
    numerical_features = ['Age', 'MonthlyIncome', 'TotalWorkingYears', 'JobSatisfaction', 'YearsAtCompany']
    
    # Check if we have the expected columns
    for col in categorical_features + numerical_features + ['Attrition']:
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' not found in the dataset.")
            
    # Subsetting DataFrame based on core features
    X = df[categorical_features + numerical_features]
    
    # Target Mapping
    y = df['Attrition'].map({'Yes': 1, 'No': 0})
    
    # Preprocessing for numerical data
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Preprocessing for categorical data
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Bundle preprocessing for numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Define the model with balanced class weight
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')

    # Bundle preprocessing and modeling code in a pipeline
    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    # Stratified K-Fold Evaluation
    print("Evaluating with StratifiedKFold...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    all_y_true = []
    all_y_pred = []
    
    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(preds)
        
    print("\nClassification Report (Cross-Validated):")
    print(classification_report(all_y_true, all_y_pred))
    
    # Final Model Training on all data
    print("Training final model on full dataset...")
    clf.fit(X, y)
    
    # Save the pipeline
    model_filename = 'attrition_pipeline.pkl'
    joblib.dump(clf, model_filename)
    print(f"Pipeline serialized to {model_filename}")

if __name__ == "__main__":
    main()
