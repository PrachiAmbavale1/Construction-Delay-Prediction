"""
Report generator module
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import pickle

class ReportGenerator:
    """Generates reports and visualizations"""
    
    def __init__(self, config):
        self.config = config
    
    def generate_all_reports(self, results, features):
        """Generate all reports"""
        print("📋 Generating reports...")
        
        # Generate EDA reports
        self.generate_eda_reports(features['original'])
        
        # Generate model performance reports
        self.generate_model_reports(results)
        
        # Generate business insights
        self.generate_business_insights(results, features)
        
        # Generate summary report
        self.generate_summary_report(results)
        
        print("✅ Reports generated successfully!")
    
    def generate_eda_reports(self, df):
        """Generate EDA reports"""
        print("  📊 Generating EDA reports...")
        
        # Create EDA directory
        eda_dir = Path('reports/figures/eda')
        eda_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Target distribution
        plt.figure(figsize=(10, 6))
        df['Will_Delay'].value_counts().plot(kind='pie', autopct='%1.1f%%')
        plt.title('Delay Distribution')
        plt.ylabel('')
        plt.savefig(eda_dir / 'target_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Correlation matrix
        plt.figure(figsize=(12, 10))
        numeric_cols = df.select_dtypes(include=np.number).columns
        corr_matrix = df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(eda_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Feature distributions
        important_features = [
            'Duration_Days', 'Budget_Crores', 'Labor_Count',
            'Material_Availability_Score', 'Weather_Risk_Score',
            'Past_Delays_Count', 'Delay_Probability'
        ]
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()
        
        for idx, feature in enumerate(important_features[:9]):
            if feature in df.columns:
                ax = axes[idx]
                if pd.api.types.is_numeric_dtype(df[feature]):
                    df[feature].hist(ax=ax, bins=30, edgecolor='black')
                    ax.set_title(feature)
                    ax.set_xlabel('Value')
                    ax.set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(eda_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Delay by project type
        plt.figure(figsize=(10, 6))
        delay_by_type = df.groupby('Project_Type')['Will_Delay'].mean().sort_values()
        delay_by_type.plot(kind='bar', color=['green', 'yellow', 'orange', 'red'])
        plt.title('Delay Rate by Project Type')
        plt.xlabel('Project Type')
        plt.ylabel('Delay Rate')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(eda_dir / 'delay_by_project_type.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("    ✅ EDA reports saved")
    
    def generate_model_reports(self, results):
        """Generate model performance reports"""
        print("  📈 Generating model performance reports...")
        
        # Create model reports directory
        model_dir = Path('reports/model_reports')
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metrics to JSON
        metrics_data = {}
        for model_name, model_results in results.items():
            metrics_data[model_name] = model_results['metrics']
        
        with open(model_dir / 'performance_metrics.json', 'w') as f:
            json.dump(metrics_data, f, indent=4)
        
        # Create comparison table
        comparison_data = []
        for model_name, model_results in results.items():
            metrics = model_results['metrics']
            comparison_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'Accuracy': f"{metrics.get('accuracy', 0):.4f}",
                'Precision': f"{metrics.get('precision', 0):.4f}",
                'Recall': f"{metrics.get('recall', 0):.4f}",
                'F1-Score': f"{metrics.get('f1_score', 0):.4f}",
                'ROC-AUC': f"{metrics.get('roc_auc', 0):.4f}" if metrics.get('roc_auc') else 'N/A'
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df.to_csv(model_dir / 'model_comparison.csv', index=False)
        
        # Print comparison table
        print("\n" + "="*80)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*80)
        print(comparison_df.to_string(index=False))
        print("="*80)
        
        # Determine best model
        best_model = comparison_df.loc[comparison_df['Accuracy'].astype(float).idxmax(), 'Model']
        print(f"\n🏆 BEST MODEL: {best_model}")
        
        print("    ✅ Model reports saved")
    
    def generate_business_insights(self, results, features):
        """Generate business insights"""
        print("  💡 Generating business insights...")
        
        # Create business insights directory
        insights_dir = Path('reports/figures/business_insights')
        insights_dir.mkdir(parents=True, exist_ok=True)
        
        # Get the best model
        if 'ensemble' in results:
            best_results = results['ensemble']
        elif 'random_forest' in results:
            best_results = results['random_forest']
        else:
            best_results = list(results.values())[0]
        
        # 1. Cost impact analysis
        plt.figure(figsize=(10, 6))
        
        # Simulated cost savings
        projects_per_year = 100
        avg_project_cost = 50  # crores
        delay_rate = best_results['metrics'].get('recall', 0.7)  # Using recall as detection rate
        avg_delay_cost = avg_project_cost * 0.15  # 15% cost overrun
        
        potential_savings = projects_per_year * delay_rate * avg_delay_cost
        
        # Create bar chart
        categories = ['Current Loss', 'Potential Savings', 'Net Benefit']
        values = [
            projects_per_year * avg_delay_cost,
            potential_savings,
            potential_savings - (projects_per_year * avg_delay_cost * (1 - delay_rate))
        ]
        
        plt.bar(categories, values, color=['red', 'green', 'blue'])
        plt.title('Potential Cost Savings with Delay Prediction')
        plt.ylabel('Amount (Crores ₹)')
        plt.grid(True, alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(values):
            plt.text(i, v, f'₹{v:.1f} Cr', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(insights_dir / 'cost_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Risk factor analysis
        # This would require feature importance data
        print("    ✅ Business insights saved")
    
    def generate_summary_report(self, results):
        """Generate summary report"""
        print("  📋 Generating summary report...")
        
        summary_data = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'models_trained': len(results),
            'best_model': None,
            'best_accuracy': 0,
            'key_metrics': {}
        }
        
        # Find best model
        for model_name, model_results in results.items():
            accuracy = model_results['metrics'].get('accuracy', 0)
            if accuracy > summary_data['best_accuracy']:
                summary_data['best_accuracy'] = accuracy
                summary_data['best_model'] = model_name
            
            summary_data['key_metrics'][model_name] = model_results['metrics']
        
        # Save summary
        with open('reports/model_reports/summary.json', 'w') as f:
            json.dump(summary_data, f, indent=4)
        
        # Print summary
        print("\n" + "="*80)
        print("PROJECT SUMMARY")
        print("="*80)
        print(f"Timestamp: {summary_data['timestamp']}")
        print(f"Models Trained: {summary_data['models_trained']}")
        print(f"Best Model: {summary_data['best_model']}")
        print(f"Best Accuracy: {summary_data['best_accuracy']:.4f}")
        print("="*80)
        
        print("    ✅ Summary report saved")