import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

# Configure the page
st.set_page_config(page_title="IBM-Q2D HR Attrition Diagnostic Engine", layout="wide")

st.title("IBM-Q2D HR Attrition Diagnostic Engine")
st.markdown("Predict employee turnover risk using a stratified machine learning model.")

# Resilience - Check if model exists
model_path = 'attrition_pipeline.pkl'
if not os.path.exists(model_path):
    st.error("Model not found. Please run train.py first to generate attrition_pipeline.pkl.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(model_path)

try:
    pipeline = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# 1. Sidebar Layout
st.sidebar.markdown("### ⚙️ Employee Parameters")
st.sidebar.markdown("Adjust the values below to simulate attrition risk.")

age = st.sidebar.slider("Age", 18, 65, 35)
monthly_income = st.sidebar.slider("Monthly Income", 1000, 20000, 5000, step=100)
total_working_years = st.sidebar.slider("Total Working Years", 0, 40, 10)
job_satisfaction = st.sidebar.slider("Job Satisfaction", 1, 4, 3)
years_at_company = st.sidebar.slider("Years at Company", 0, 40, 5)

business_travel = st.sidebar.selectbox("Business Travel", ['Non-Travel', 'Travel_Frequently', 'Travel_Rarely'])
department = st.sidebar.selectbox("Department", ['Sales', 'Research & Development', 'Human Resources'])
overtime = st.sidebar.selectbox("OverTime", ['Yes', 'No'])

# 2. Inference Engine
input_data = {
    'BusinessTravel': [business_travel],
    'Department': [department],
    'OverTime': [overtime],
    'Age': [age],
    'MonthlyIncome': [monthly_income],
    'TotalWorkingYears': [total_working_years],
    'JobSatisfaction': [job_satisfaction],
    'YearsAtCompany': [years_at_company]
}

df_input = pd.DataFrame(input_data)
proba = pipeline.predict_proba(df_input)
attrition_risk = proba[0][1] # Probability of 'Yes' (Class 1)

# 3. Main Dashboard UI - Grid Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Risk Assessment")
    
    # Custom CSS Styling based on Risk
    if attrition_risk > 0.6:
        bg_color = "#FEF2F2"
        border_color = "#FCA5A5"
        text_color = "#991B1B"
        label = "HIGH RISK"
    else:
        bg_color = "#ECFDF5"
        border_color = "#6EE7B7"
        text_color = "#065F46"
        label = "LOW RISK"

    st.markdown(
        f"""
        <div style="background-color: {bg_color}; border: 1px solid {border_color}; border-radius: 12px; padding: 20px; text-align: center; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);">
            <h3 style="color: {text_color}; margin: 0; font-size: 1.2rem; text-transform: uppercase; letter-spacing: 1px;">{label}</h3>
            <h1 style="color: {text_color}; font-size: 3.5rem; margin: 10px 0;">{attrition_risk * 100:.1f}%</h1>
            <p style="margin: 0; font-size: 1rem; color: {text_color}; opacity: 0.8;">Probability of Attrition</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.subheader("Employee Parameter Overview")
    
    # Horizontal Bar Chart using Plotly
    chart_data = pd.DataFrame({
        'Parameter': [
            'Age', 
            'Total Working Years', 
            'Years at Company', 
            'Job Satisfaction (Scaled)',
            'Monthly Income (Scaled)'
        ],
        'Value': [
            age, 
            total_working_years, 
            years_at_company, 
            job_satisfaction * 10,  
            monthly_income / 100    
        ]
    })
    
    fig = px.bar(chart_data, x='Value', y='Parameter', orientation='h', color='Parameter',
                 color_discrete_sequence=px.colors.qualitative.Pastel)
    
    # Transparent background as requested
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        xaxis_title=None,
        yaxis_title=None
    )
    
    st.plotly_chart(fig, use_container_width=True)
