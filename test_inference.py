import joblib
import pandas as pd

def main():
    print("Loading pipeline...")
    pipeline = joblib.load("attrition_pipeline.pkl")
    
    # Extract expected feature names
    preprocessor = pipeline.named_steps['preprocessor']
    if hasattr(preprocessor, 'feature_names_in_'):
        expected_features = preprocessor.feature_names_in_
    else:
        # Fallback for older scikit-learn versions
        cat_features = preprocessor.transformers_[1][2]
        num_features = preprocessor.transformers_[0][2]
        expected_features = cat_features + num_features
        
    print(f"\nExpected Input Features ({len(expected_features)}):")
    print(list(expected_features))
    
    print("\nConstructing mock employee DataFrame...")
    mock_data = {
        'Age': [35],
        'BusinessTravel': ['Travel_Rarely'],
        'Department': ['Research & Development'],
        'MonthlyIncome': [5000],
        'OverTime': ['No'],
        'TotalWorkingYears': [10],
        'JobSatisfaction': [4],
        'YearsAtCompany': [5]
    }
    df_mock = pd.DataFrame(mock_data)
    print(df_mock.to_string(index=False))
    
    print("\nExecuting inference (predict_proba)...")
    try:
        proba = pipeline.predict_proba(df_mock)
        print(f"Attrition Risk (Probability of 'Yes' - Class 1): {proba[0][1]:.4f}")
        print(f"Retention Probability (Probability of 'No' - Class 0): {proba[0][0]:.4f}")
        print("\nSUCCESS: Prediction ran smoothly without throwing any feature mismatch or missing column errors.")
    except Exception as e:
        print(f"\nERROR during prediction: {e}")

if __name__ == "__main__":
    main()
