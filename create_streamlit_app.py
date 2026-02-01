"""
Create Streamlit app file with proper encoding
"""

import os
from pathlib import Path

# Create directory
Path('app/streamlit').mkdir(parents=True, exist_ok=True)

# Streamlit app content
streamlit_content = '''import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Construction Delay Predictor",
    page_icon="🏗️",
    layout="wide"
)

# Title
st.title("🏗️ Construction Project Delay Predictor")
st.markdown("### Predict whether a construction project will be delayed")

# Load model
@st.cache_resource
def load_model():
    try:
        with open('models/trained/random_forest.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except:
        st.error("Model not found. Please train the model first.")
        return None

@st.cache_resource
def load_feature_names():
    try:
        with open('models/trained/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        return feature_names
    except:
        return None

model = load_model()
feature_names = load_feature_names()

# Sidebar for inputs
st.sidebar.header("📋 Project Details")

with st.sidebar.form("project_input_form"):
    st.subheader("Basic Information")
    
    project_type = st.selectbox(
        "Project Type",
        ["Residential", "Commercial", "Industrial", "Infrastructure"],
        index=0
    )
    
    location_complexity = st.select_slider(
        "Location Complexity",
        options=["Low", "Medium", "High"],
        value="Medium"
    )
    
    contractor_experience = st.slider(
        "Contractor Experience (Years)",
        min_value=1,
        max_value=30,
        value=10,
        step=1
    )
    
    st.subheader("Project Parameters")
    col1, col2 = st.columns(2)
    
    with col1:
        duration_days = st.number_input(
            "Duration (Days)",
            min_value=30,
            max_value=500,
            value=180,
            step=10
        )
        
        budget_crores = st.number_input(
            "Budget (Crores ₹)",
            min_value=10,
            max_value=500,
            value=50,
            step=5
        )
    
    with col2:
        labor_count = st.number_input(
            "Labor Count",
            min_value=20,
            max_value=1000,
            value=150,
            step=10
        )
        
        subcontractor_count = st.number_input(
            "Subcontractor Count",
            min_value=1,
            max_value=30,
            value=5,
            step=1
        )
    
    st.subheader("Risk Factors")
    
    material_score = st.slider(
        "Material Availability Score",
        min_value=0.0,
        max_value=1.0,
        value=0.8,
        step=0.05,
        help="1.0 = Excellent availability, 0.0 = Poor availability"
    )
    
    weather_score = st.slider(
        "Weather Risk Score",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="1.0 = High weather risk, 0.0 = Low weather risk"
    )
    
    past_delays = st.number_input(
        "Past Delays Count",
        min_value=0,
        max_value=20,
        value=2,
        step=1
    )
    
    permit_delay = st.number_input(
        "Expected Permit Delay (Days)",
        min_value=0,
        max_value=60,
        value=10,
        step=1
    )
    
    equipment_failure = st.slider(
        "Equipment Failure Rate",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05
    )
    
    client_changes = st.number_input(
        "Expected Client Changes",
        min_value=0,
        max_value=20,
        value=3,
        step=1
    )
    
    submitted = st.form_submit_button("🔍 Predict Delay Risk")

# Main content area
if submitted and model is not None:
    # Prepare input features
    complexity_map = {"Low": 0.1, "Medium": 0.3, "High": 0.6}
    complexity_score = complexity_map[location_complexity]
    
    # Map project type to encoded value
    project_type_map = {
        "Residential": 0,
        "Commercial": 1,
        "Industrial": 2,
        "Infrastructure": 3
    }
    project_type_encoded = project_type_map[project_type]
    
    # Map location complexity to encoded value
    location_complexity_map = {
        "Low": 0,
        "Medium": 1,
        "High": 2
    }
    location_complexity_encoded = location_complexity_map[location_complexity]
    
    # Calculate derived features
    budget_per_labor = budget_crores / labor_count if labor_count > 0 else 0
    duration_budget_ratio = duration_days / budget_crores if budget_crores > 0 else 0
    
    # Create feature array
    features = np.array([[
        duration_days,                    # Duration_Days
        budget_crores,                    # Budget_Crores
        labor_count,                      # Labor_Count
        material_score,                   # Material_Availability_Score
        weather_score,                    # Weather_Risk_Score
        past_delays,                      # Past_Delays_Count
        contractor_experience,            # Contractor_Experience_Years
        permit_delay,                     # Permit_Delay_Days
        equipment_failure,                # Equipment_Failure_Rate
        subcontractor_count,              # Subcontractor_Count
        client_changes,                   # Client_Changes_Count
        budget_per_labor,                 # Budget_Per_Labor
        duration_budget_ratio,            # Duration_Budget_Ratio
        complexity_score,                 # Complexity_Score
        project_type_encoded,             # Project_Type_Encoded
        location_complexity_encoded       # Location_Complexity_Encoded
    ]])
    
    # Make prediction
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1] * 100
    
    # Display results
    st.markdown("---")
    st.header("📊 Prediction Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction == 1:
            st.error(f"## ⚠️ DELAY PREDICTED")
        else:
            st.success(f"## ✅ NO DELAY EXPECTED")
    
    with col2:
        st.metric("Risk Score", f"{probability:.1f}%")
        st.progress(int(probability) / 100)
    
    # Risk analysis
    st.markdown("---")
    st.header("🔍 Risk Analysis")
    
    # Calculate individual risk scores
    risk_factors = {
        'Material Risk': (1 - material_score) * 100,
        'Weather Risk': weather_score * 100,
        'Historical Risk': min(past_delays * 15, 100),
        'Complexity Risk': complexity_score * 100,
        'Budget Risk': max(0, (0.3 - budget_per_labor) * 333),
        'Permit Risk': min(permit_delay * 3, 100)
    }
    
    # Create risk chart
    risk_df = pd.DataFrame({
        'Factor': list(risk_factors.keys()),
        'Risk Score': list(risk_factors.values())
    }).sort_values('Risk Score', ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(risk_df['Factor'], risk_df['Risk Score'])
    ax.set_xlabel('Risk Score (0-100)')
    ax.set_title('Risk Factors Analysis')
    
    # Color bars based on risk level
    for bar, score in zip(bars, risk_df['Risk Score']):
        if score > 70:
            bar.set_color('red')
        elif score > 40:
            bar.set_color('orange')
        else:
            bar.set_color('green')
    
    st.pyplot(fig)
    
    # Recommendations
    st.markdown("---")
    st.header("🛠️ Recommendations")
    
    if prediction == 1:
        st.warning("### Immediate Actions Required:")
        
        recommendations = []
        
        if material_score < 0.6:
            recommendations.append("**Material Management:** Increase material stock and identify alternative suppliers")
        
        if weather_score > 0.5:
            recommendations.append("**Weather Planning:** Develop contingency plan for adverse weather conditions")
        
        if budget_per_labor < 0.3:
            recommendations.append("**Budget Review:** Re-evaluate budget allocation or reduce project scope")
        
        if contractor_experience < 5:
            recommendations.append("**Experience Gap:** Assign experienced project manager")
        
        if permit_delay > 15:
            recommendations.append("**Permit Issues:** Expedite permit processing")
        
        # Add general recommendations
        recommendations.append("**Monitoring:** Increase site monitoring frequency")
        recommendations.append("**Meetings:** Implement weekly risk review meetings")
        recommendations.append("**Buffer:** Add 10-15% contingency buffer to schedule")
        
        for i, rec in enumerate(recommendations[:5], 1):
            st.markdown(f"{i}. {rec}")
        
        # Cost impact
        estimated_loss = budget_crores * (probability / 100) * 0.2  # 20% of budget at risk
        st.metric(
            "Estimated Financial Impact",
            f"₹{estimated_loss:.2f} Cr",
            delta=f"{probability:.1f}% of budget at risk"
        )
    else:
        st.info("### Project Status: Healthy")
        st.markdown("""
        - All parameters within acceptable limits
        - Continue with current project plan
        - Maintain regular monitoring
        - Keep contingency plans ready
        """)

# If model not loaded
elif submitted and model is None:
    st.error("Model not found. Please run the training pipeline first.")
    st.info("Run: `python run_simple.py` to train the models")

# Instructions if not submitted
else:
    st.markdown("""
    ## How to Use This Tool
    
    1. **Enter Project Details** in the sidebar
    2. **Click 'Predict Delay Risk'** button
    3. **Review Results** including:
        - Delay prediction (Yes/No)
        - Risk percentage
        - Key risk factors
        - Actionable recommendations
    
    ## Business Value
    
    This tool helps construction companies:
    - **Identify risks early** before they cause delays
    - **Take preventive actions** to avoid cost overruns
    - **Optimize resource allocation** for better efficiency
    - **Improve project planning** with data-driven insights
    
    *"Is model se company pehle hi risk identify kar sakti hai"*
    """)

# Footer
st.markdown("---")
st.caption("""
**Note:** This is a predictive model. Actual results may vary based on real-time conditions.
Always consult with project managers for critical decisions.
""")
'''

# Write to file with UTF-8 encoding
app_path = Path('app/streamlit/app.py')
with open(app_path, 'w', encoding='utf-8') as f:
    f.write(streamlit_content)

print(f"✅ Streamlit app created at: {app_path}")
print("\nTo run the app:")
print("streamlit run app/streamlit/app.py")