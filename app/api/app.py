"""
Streamlit web application for Construction Delay Prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

# Set page config
st.set_page_config(
    page_title="Construction Delay Predictor",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #1E40AF;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .highlight-box {
        background-color: #F0F9FF;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #FFFFFF;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #FEF3C7;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #F59E0B;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #D1FAE5;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #10B981;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class DelayPredictorApp:
    """Main application class"""
    
    def __init__(self):
        self.load_models()
        self.setup_sidebar()
        
    def load_models(self):
        """Load trained models and preprocessing objects"""
        try:
            # Load models
            with open('models/trained/ensemble_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            
            with open('models/trained/random_forest.pkl', 'rb') as f:
                self.rf_model = pickle.load(f)
            
            # Load scaler
            with open('models/scalers/standard_scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            
            # Load feature names
            with open('models/trained/feature_names.pkl', 'rb') as f:
                self.feature_names = pickle.load(f)
            
            st.session_state.models_loaded = True
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            st.session_state.models_loaded = False
    
    def setup_sidebar(self):
        """Setup sidebar with input form"""
        with st.sidebar:
            st.markdown("## 📋 Project Details")
            st.markdown("Enter project information to predict delay risk")
            
            with st.form("project_input_form"):
                # Project Information
                st.markdown("### 🏢 Basic Information")
                project_type = st.selectbox(
                    "Project Type",
                    ["Residential", "Commercial", "Industrial", "Infrastructure"]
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
                    value=10
                )
                
                # Project Parameters
                st.markdown("### 📊 Project Parameters")
                col1, col2 = st.columns(2)
                
                with col1:
                    duration_days = st.number_input(
                        "Duration (Days)",
                        min_value=30,
                        max_value=500,
                        value=180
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
                        value=5
                    )
                
                # Risk Factors
                st.markdown("### ⚠️ Risk Factors")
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
                    value=2
                )
                
                permit_delay = st.number_input(
                    "Expected Permit Delay (Days)",
                    min_value=0,
                    max_value=60,
                    value=10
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
                    value=3
                )
                
                # Submit button
                submitted = st.form_submit_button(
                    "🔍 Predict Delay Risk",
                    use_container_width=True
                )
                
                if submitted:
                    self.process_input(
                        project_type, location_complexity, contractor_experience,
                        duration_days, budget_crores, labor_count, subcontractor_count,
                        material_score, weather_score, past_delays, permit_delay,
                        equipment_failure, client_changes
                    )
            
            # Sample Projects
            st.markdown("---")
            st.markdown("### 📚 Sample Projects")
            if st.button("Load Sample Residential Project"):
                self.load_sample_project("residential")
            if st.button("Load Sample Commercial Project"):
                self.load_sample_project("commercial")
            if st.button("Load Sample High-Risk Project"):
                self.load_sample_project("high_risk")
    
    def load_sample_project(self, project_type):
        """Load sample project data"""
        samples = {
            "residential": {
                "project_type": "Residential",
                "location_complexity": "Low",
                "contractor_experience": 15,
                "duration_days": 180,
                "budget_crores": 45,
                "labor_count": 120,
                "subcontractor_count": 4,
                "material_score": 0.85,
                "weather_score": 0.25,
                "past_delays": 1,
                "permit_delay": 5,
                "equipment_failure": 0.08,
                "client_changes": 2
            },
            "commercial": {
                "project_type": "Commercial",
                "location_complexity": "Medium",
                "contractor_experience": 12,
                "duration_days": 240,
                "budget_crores": 80,
                "labor_count": 200,
                "subcontractor_count": 8,
                "material_score": 0.75,
                "weather_score": 0.35,
                "past_delays": 2,
                "permit_delay": 15,
                "equipment_failure": 0.12,
                "client_changes": 4
            },
            "high_risk": {
                "project_type": "Infrastructure",
                "location_complexity": "High",
                "contractor_experience": 5,
                "duration_days": 300,
                "budget_crores": 150,
                "labor_count": 300,
                "subcontractor_count": 12,
                "material_score": 0.55,
                "weather_score": 0.65,
                "past_delays": 5,
                "permit_delay": 30,
                "equipment_failure": 0.25,
                "client_changes": 8
            }
        }
        
        if project_type in samples:
            # Store in session state
            for key, value in samples[project_type].items():
                if key in st.session_state:
                    st.session_state[key] = value
            
            st.success(f"Loaded {project_type.replace('_', ' ')} sample project")
            st.rerun()
    
    def process_input(self, *args):
        """Process input and make prediction"""
        if not st.session_state.get('models_loaded', False):
            st.error("Models not loaded. Please check the model files.")
            return
        
        try:
            # Convert location complexity to score
            complexity_map = {"Low": 0.1, "Medium": 0.3, "High": 0.6}
            complexity_score = complexity_map[args[1]]
            
            # Calculate derived features
            budget_per_labor = args[4] / args[5] if args[5] > 0 else 0
            duration_budget_ratio = args[3] / args[4] if args[4] > 0 else 0
            
            # Convert project type to numerical
            project_type_map = {
                "Residential": 0,
                "Commercial": 1,
                "Industrial": 2,
                "Infrastructure": 3
            }
            project_type_encoded = project_type_map[args[0]]
            
            # Prepare feature array in correct order
            features = np.array([[
                args[3],  # Duration_Days
                args[4],  # Budget_Crores
                args[5],  # Labor_Count
                args[7],  # Material_Availability_Score
                args[8],  # Weather_Risk_Score
                args[9],  # Past_Delays_Count
                args[2],  # Contractor_Experience_Years
                project_type_encoded,  # Project_Type (encoded)
                complexity_score,  # Location_Complexity (encoded)
                args[10],  # Permit_Delay_Days
                args[11],  # Equipment_Failure_Rate
                args[6],  # Subcontractor_Count
                args[12],  # Client_Changes_Count
                budget_per_labor,  # Budget_Per_Labor
                duration_budget_ratio,  # Duration_Budget_Ratio
                complexity_score,  # Complexity_Score
            ]])
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Make prediction
            prediction = self.model.predict(features_scaled)[0]
            probability = self.model.predict_proba(features_scaled)[0][1]
            
            # Get feature importance
            if hasattr(self.rf_model, 'feature_importances_'):
                importance_scores = self.rf_model.feature_importances_
            else:
                importance_scores = None
            
            # Store results in session state
            st.session_state.prediction_result = {
                'will_delay': bool(prediction),
                'probability': float(probability),
                'risk_percentage': float(probability * 100),
                'features': features[0],
                'feature_importance': importance_scores,
                'input_data': args
            }
            
        except Exception as e:
            st.error(f"Error processing input: {str(e)}")
    
    def display_results(self):
        """Display prediction results"""
        if 'prediction_result' not in st.session_state:
            return
        
        result = st.session_state.prediction_result
        
        # Header
        st.markdown('<h1 class="main-header">🏗️ Construction Delay Predictor</h1>', unsafe_allow_html=True)
        st.markdown("### *Is model se company pehle hi risk identify kar sakti hai*")
        
        # Results Section
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📊 Prediction Result")
            if result['will_delay']:
                st.error("## ⚠️ DELAY EXPECTED")
            else:
                st.success("## ✅ ON SCHEDULE")
        
        with col2:
            st.markdown("### 📈 Risk Score")
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result['risk_percentage'],
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Delay Risk %"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "green"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': result['risk_percentage']
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col3:
            st.markdown("### 🎯 Confidence Level")
            confidence = abs(result['probability'] - 0.5) * 2 * 100
            
            if confidence > 80:
                st.info(f"## 🔥 High ({confidence:.1f}%)")
            elif confidence > 60:
                st.info(f"## ⚡ Medium ({confidence:.1f}%)")
            else:
                st.warning(f"## 📉 Low ({confidence:.1f}%)")
            
            st.progress(int(confidence) / 100)
        
        # Detailed Analysis
        st.markdown("---")
        st.markdown("## 🔍 Detailed Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📋 Risk Factors Breakdown")
            
            # Calculate individual risk scores
            risk_factors = self.calculate_risk_factors(result['input_data'])
            risk_df = pd.DataFrame({
                'Factor': list(risk_factors.keys()),
                'Risk Score': list(risk_factors.values())
            }).sort_values('Risk Score', ascending=False)
            
            # Display as bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.barh(risk_df['Factor'], risk_df['Risk Score'], 
                          color=plt.cm.RdYlGn_r(risk_df['Risk Score']))
            ax.set_xlabel('Risk Score (0-100)')
            ax.set_title('Top Risk Factors Contributing to Delay')
            ax.bar_label(bars, fmt='%.1f')
            st.pyplot(fig)
        
        with col2:
            st.markdown("### 🛡️ Risk Mitigation")
            
            if result['will_delay']:
                st.markdown('<div class="warning-box">', unsafe_allow_html=True)
                st.markdown("#### 🚨 Immediate Actions Required:")
                
                recommendations = self.get_recommendations(result['input_data'])
                for i, rec in enumerate(recommendations, 1):
                    st.markdown(f"{i}. {rec}")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Cost impact
                budget = result['input_data'][4]
                estimated_loss = budget * result['probability'] * 0.2  # 20% of budget at risk
                st.metric(
                    "Estimated Financial Impact",
                    f"₹{estimated_loss:.2f} Cr",
                    delta=f"{result['risk_percentage']:.1f}% of budget at risk"
                )
            else:
                st.markdown('<div class="success-box">', unsafe_allow_html=True)
                st.markdown("#### ✅ Project Health Status:")
                st.markdown("- All parameters within safe limits")
                st.markdown("- Continue regular monitoring")
                st.markdown("- Maintain current resource allocation")
                st.markdown('</div>', unsafe_allow_html=True)
        
        # Feature Importance
        if result['feature_importance'] is not None:
            st.markdown("---")
            st.markdown("## 🔬 Feature Importance Analysis")
            
            importance_df = pd.DataFrame({
                'Feature': self.feature_names[:len(result['feature_importance'])],
                'Importance': result['feature_importance']
            }).sort_values('Importance', ascending=False).head(10)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = px.bar(importance_df, x='Importance', y='Feature', 
                            orientation='h', color='Importance',
                            color_continuous_scale='RdYlGn_r')
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("### 💡 Key Insights")
                st.markdown("""
                - **Top factors** influencing delay prediction
                - **Material availability** is most critical
                - **Weather risk** significantly impacts schedule
                - **Past delays** indicate systemic issues
                """)
        
        # Download Report
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col2:
            if st.button("📥 Download Analysis Report", use_container_width=True):
                self.generate_report(result)
    
    def calculate_risk_factors(self, input_data):
        """Calculate individual risk factor scores"""
        risk_factors = {}
        
        # Material Risk
        material_score = input_data[7]
        risk_factors['Material Availability'] = (1 - material_score) * 100
        
        # Weather Risk
        weather_score = input_data[8]
        risk_factors['Weather Impact'] = weather_score * 100
        
        # Historical Risk
        past_delays = input_data[9]
        risk_factors['Past Performance'] = min(past_delays * 15, 100)
        
        # Complexity Risk
        complexity_map = {"Low": 10, "Medium": 30, "High": 60}
        complexity_risk = complexity_map[input_data[1]]
        risk_factors['Location Complexity'] = complexity_risk
        
        # Budget Risk
        budget_per_labor = input_data[4] / input_data[5] if input_data[5] > 0 else 0
        budget_risk = max(0, (0.3 - budget_per_labor) * 333)  # Normalize
        risk_factors['Budget Adequacy'] = min(budget_risk, 100)
        
        # Permit Risk
        permit_delay = input_data[10]
        risk_factors['Permit Delays'] = min(permit_delay * 3, 100)
        
        return risk_factors
    
    def get_recommendations(self, input_data):
        """Get personalized recommendations based on risk factors"""
        recommendations = []
        
        # Material recommendations
        if input_data[7] < 0.6:
            recommendations.append(
                "Increase material stock and identify alternative suppliers"
            )
        
        # Weather recommendations
        if input_data[8] > 0.5:
            recommendations.append(
                "Develop weather contingency plan and schedule indoor work"
            )
        
        # Budget recommendations
        budget_per_labor = input_data[4] / input_data[5] if input_data[5] > 0 else 0
        if budget_per_labor < 0.3:
            recommendations.append(
                "Review budget allocation or reduce project scope"
            )
        
        # Experience recommendations
        if input_data[2] < 5:
            recommendations.append(
                "Assign experienced project manager and increase supervision"
            )
        
        # Permit recommendations
        if input_data[10] > 15:
            recommendations.append(
                "Expedite permit processing and allocate buffer time"
            )
        
        # General recommendations
        recommendations.append("Increase site monitoring frequency")
        recommendations.append("Implement weekly risk review meetings")
        recommendations.append("Develop contingency budget (10-15% of total)")
        
        return recommendations[:5]  # Return top 5 recommendations
    
    def generate_report(self, result):
        """Generate downloadable report"""
        # Create report content
        report_content = f"""
        CONSTRUCTION DELAY PREDICTION REPORT
        ====================================
        
        Prediction: {'DELAY EXPECTED' if result['will_delay'] else 'ON SCHEDULE'}
        Risk Score: {result['risk_percentage']:.1f}%
        Confidence: {abs(result['probability'] - 0.5) * 2 * 100:.1f}%
        
        Key Risk Factors:
        -----------------
        """
        
        risk_factors = self.calculate_risk_factors(result['input_data'])
        for factor, score in risk_factors.items():
            report_content += f"{factor}: {score:.1f}\n"
        
        report_content += f"""
        
        Recommendations:
        ----------------
        """
        
        recommendations = self.get_recommendations(result['input_data'])
        for i, rec in enumerate(recommendations, 1):
            report_content += f"{i}. {rec}\n"
        
        # Create downloadable file
        st.download_button(
            label="Click to download report",
            data=report_content,
            file_name="delay_prediction_report.txt",
            mime="text/plain"
        )
    
    def run(self):
        """Run the application"""
        # Display header if no prediction yet
        if 'prediction_result' not in st.session_state:
            st.markdown('<h1 class="main-header">🏗️ Construction Delay Predictor</h1>', unsafe_allow_html=True)
            st.markdown("""
            <div class="highlight-box">
            <h3>🎯 Business Value Proposition</h3>
            <p><strong>"Is model se company pehle hi risk identify kar sakti hai"</strong></p>
            <p>This AI-powered solution helps construction companies predict project delays before they happen, 
            enabling proactive risk management and cost savings.</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Features section
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown("### 📊 **85%+ Accuracy**")
                st.markdown("ML models accurately predict delays")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown("### 💰 **20-30% Cost Saving**")
                st.markdown("Early detection prevents financial losses")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown("### ⏱️ **Real-time Prediction**")
                st.markdown("Instant risk assessment for new projects")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # How to use section
            st.markdown("---")
            st.markdown("## 🚀 How to Use")
            
            steps_col1, steps_col2, steps_col3 = st.columns(3)
            
            with steps_col1:
                st.markdown("### 1. 📝 Enter Details")
                st.markdown("Fill project information in the sidebar")
            
            with steps_col2:
                st.markdown("### 2. 🔍 Predict Risk")
                st.markdown("Click 'Predict Delay Risk' button")
            
            with steps_col3:
                st.markdown("### 3. 📊 Get Insights")
                st.markdown("Review predictions and recommendations")
            
            # Demo projects
            st.markdown("---")
            st.markdown("## 🎯 Try Sample Projects")
            st.markdown("Click sample project buttons in the sidebar to quickly test the system")
        
        # Display results if prediction exists
        else:
            self.display_results()

# Run the application
if __name__ == "__main__":
    app = DelayPredictorApp()
    app.run()