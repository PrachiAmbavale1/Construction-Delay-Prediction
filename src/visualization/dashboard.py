"""
Dashboard creation module
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

class DashboardCreator:
    """Creates interactive dashboards"""
    
    def create_eda_dashboard(self, df):
        """Create EDA dashboard"""
        # Create subplots
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=(
                'Delay Distribution', 'Project Type vs Delay',
                'Duration Distribution', 'Budget vs Delay',
                'Material Score vs Delay', 'Weather Risk vs Delay',
                'Past Delays Distribution', 'Complexity vs Delay',
                'Feature Correlation Heatmap'
            ),
            specs=[
                [{'type': 'pie'}, {'type': 'bar'}, {'type': 'histogram'}],
                [{'type': 'box'}, {'type': 'scatter'}, {'type': 'scatter'}],
                [{'type': 'histogram'}, {'type': 'bar'}, {'type': 'heatmap'}]
            ]
        )
        
        # 1. Delay Distribution (Pie chart)
        delay_counts = df['Will_Delay'].value_counts()
        fig.add_trace(
            go.Pie(
                labels=['No Delay', 'Delay'],
                values=delay_counts.values,
                hole=0.3
            ),
            row=1, col=1
        )
        
        # 2. Project Type vs Delay (Bar chart)
        project_type_delay = df.groupby(['Project_Type', 'Will_Delay']).size().unstack()
        for i, delay_status in enumerate([0, 1]):
            fig.add_trace(
                go.Bar(
                    x=project_type_delay.index,
                    y=project_type_delay[delay_status],
                    name='Delay' if delay_status == 1 else 'No Delay'
                ),
                row=1, col=2
            )
        
        # 3. Duration Distribution (Histogram)
        fig.add_trace(
            go.Histogram(x=df['Duration_Days'], nbinsx=30),
            row=1, col=3
        )
        
        # 4. Budget vs Delay (Box plot)
        for delay_status in [0, 1]:
            fig.add_trace(
                go.Box(
                    y=df[df['Will_Delay'] == delay_status]['Budget_Crores'],
                    name='Delay' if delay_status == 1 else 'No Delay',
                    boxpoints='outliers'
                ),
                row=2, col=1
            )
        
        # 5. Material Score vs Delay (Scatter)
        fig.add_trace(
            go.Scatter(
                x=df['Material_Availability_Score'],
                y=df['Delay_Probability'],
                mode='markers',
                marker=dict(
                    color=df['Will_Delay'],
                    colorscale='RdYlGn',
                    showscale=True
                )
            ),
            row=2, col=2
        )
        
        # 6. Weather Risk vs Delay (Scatter)
        fig.add_trace(
            go.Scatter(
                x=df['Weather_Risk_Score'],
                y=df['Delay_Probability'],
                mode='markers',
                marker=dict(
                    color=df['Will_Delay'],
                    colorscale='RdYlBu',
                    showscale=False
                )
            ),
            row=2, col=3
        )
        
        # 7. Past Delays Distribution (Histogram)
        fig.add_trace(
            go.Histogram(x=df['Past_Delays_Count'], nbinsx=20),
            row=3, col=1
        )
        
        # 8. Complexity vs Delay (Bar chart)
        complexity_delay = df.groupby(['Location_Complexity', 'Will_Delay']).size().unstack()
        for delay_status in [0, 1]:
            fig.add_trace(
                go.Bar(
                    x=complexity_delay.index,
                    y=complexity_delay[delay_status],
                    name='Delay' if delay_status == 1 else 'No Delay',
                    showlegend=False
                ),
                row=3, col=2
            )
        
        # 9. Correlation Heatmap
        numeric_cols = df.select_dtypes(include=np.number).columns
        corr_matrix = df[numeric_cols].corr()
        
        fig.add_trace(
            go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu',
                zmid=0
            ),
            row=3, col=3
        )
        
        # Update layout
        fig.update_layout(
            height=1200,
            showlegend=True,
            title_text="Exploratory Data Analysis Dashboard"
        )
        
        return fig
    
    def create_model_performance_dashboard(self, results_dict):
        """Create model performance dashboard"""
        # Prepare data
        models = list(results_dict.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        # Create metrics dataframe
        metrics_data = []
        for model in models:
            for metric in metrics:
                if metric in results_dict[model]['metrics']:
                    metrics_data.append({
                        'Model': model,
                        'Metric': metric.replace('_', ' ').title(),
                        'Value': results_dict[model]['metrics'][metric]
                    })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Model Comparison', 'Confusion Matrices',
                'ROC Curves', 'Precision-Recall Curves'
            ),
            specs=[
                [{'type': 'bar'}, {'type': 'heatmap'}],
                [{'type': 'scatter'}, {'type': 'scatter'}]
            ]
        )
        
        # 1. Model Comparison (Bar chart)
        for metric in metrics_df['Metric'].unique():
            metric_data = metrics_df[metrics_df['Metric'] == metric]
            fig.add_trace(
                go.Bar(
                    x=metric_data['Model'],
                    y=metric_data['Value'],
                    name=metric
                ),
                row=1, col=1
            )
        
        # 2. Confusion Matrices
        # (This would need actual confusion matrix data)
        
        # 3. ROC Curves
        # (This would need actual ROC curve data)
        
        # 4. Precision-Recall Curves
        # (This would need actual PR curve data)
        
        fig.update_layout(
            height=800,
            title_text="Model Performance Dashboard"
        )
        
        return fig