"""
Model evaluation module
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
from pathlib import Path
import json
import logging

class ModelEvaluator:
    """Handles model evaluation"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.results = {}
        
    def evaluate_all(self, models, features):
        """Evaluate all models"""
        self.logger.info("Evaluating all models...")
        
        # Extract test data
        X_test = features['test']['X_selected']
        y_test = features['test']['y']
        
        # Evaluate each model
        for model_name, model in models.items():
            self.logger.info(f"Evaluating {model_name}...")
            model_results = self.evaluate_model(model, X_test, y_test, model_name)
            self.results[model_name] = model_results
        
        # Compare models
        comparison_df = self.compare_models()
        
        # Save results
        self.save_results()
        
        # Generate visualizations
        self.generate_visualizations(models, X_test, y_test)
        
        self.logger.info("Model evaluation completed")
        return self.results
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model"""
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None,
            'average_precision': average_precision_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        }
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Store results
        results = {
            'metrics': metrics,
            'report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred.tolist(),
            'probabilities': y_pred_proba.tolist() if y_pred_proba is not None else None
        }
        
        self.logger.info(f"{model_name} Metrics:")
        for metric, value in metrics.items():
            self.logger.info(f"  {metric}: {value:.4f}")
        
        return results
    
    def compare_models(self):
        """Compare performance of all models"""
        comparison_data = []
        
        for model_name, results in self.results.items():
            metrics = results['metrics']
            comparison_data.append({
                'Model': model_name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1_score']:.4f}",
                'ROC-AUC': f"{metrics['roc_auc']:.4f}" if metrics['roc_auc'] else 'N/A',
                'Avg Precision': f"{metrics['average_precision']:.4f}" if metrics['average_precision'] else 'N/A'
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Save comparison
        reports_path = Path('reports/model_reports/')
        reports_path.mkdir(parents=True, exist_ok=True)
        
        comparison_df.to_csv(reports_path / 'model_comparison.csv', index=False)
        
        self.logger.info("\nModel Comparison:")
        print(comparison_df.to_string(index=False))
        
        return comparison_df
    
    def generate_visualizations(self, models, X_test, y_test):
        """Generate evaluation visualizations"""
        self.logger.info("Generating visualizations...")
        
        figures_path = Path('reports/figures/model_performance/')
        figures_path.mkdir(parents=True, exist_ok=True)
        
        # 1. ROC Curves
        self.plot_roc_curves(models, X_test, y_test, figures_path)
        
        # 2. Confusion Matrices
        self.plot_confusion_matrices(models, X_test, y_test, figures_path)
        
        # 3. Precision-Recall Curves
        self.plot_precision_recall_curves(models, X_test, y_test, figures_path)
        
        # 4. Feature Importance (for tree-based models)
        self.plot_feature_importance(models, X_test, figures_path)
        
        # 5. Model Comparison Bar Chart
        self.plot_model_comparison(figures_path)
    
    def plot_roc_curves(self, models, X_test, y_test, save_path):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for model_name, model in models.items():
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                
                plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Model Comparison')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_path / 'roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_confusion_matrices(self, models, X_test, y_test, save_path):
        """Plot confusion matrices for all models"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for idx, (model_name, model) in enumerate(models.items()):
            if idx >= len(axes):
                break
                
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            ax = axes[idx]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title(f'{model_name}\nAccuracy: {self.results[model_name]["metrics"]["accuracy"]:.3f}')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_xticklabels(['No Delay', 'Delay'])
            ax.set_yticklabels(['No Delay', 'Delay'])
        
        plt.tight_layout()
        plt.savefig(save_path / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_precision_recall_curves(self, models, X_test, y_test, save_path):
        """Plot precision-recall curves"""
        plt.figure(figsize=(10, 8))
        
        for model_name, model in models.items():
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
                avg_precision = average_precision_score(y_test, y_pred_proba)
                
                plt.plot(recall, precision, lw=2, label=f'{model_name} (AP = {avg_precision:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves - Model Comparison')
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_path / 'precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_feature_importance(self, models, X_test, save_path):
        """Plot feature importance for tree-based models"""
        tree_models = ['random_forest', 'xgboost', 'ensemble']
        
        for model_name in tree_models:
            if model_name in models and hasattr(models[model_name], 'feature_importances_'):
                importances = models[model_name].feature_importances_
                feature_names = X_test.columns
                
                # Sort features by importance
                indices = np.argsort(importances)[::-1]
                
                plt.figure(figsize=(12, 8))
                plt.title(f'Feature Importance - {model_name}')
                plt.bar(range(min(20, len(feature_names))), importances[indices[:20]])
                plt.xticks(range(min(20, len(feature_names))), 
                          feature_names[indices[:20]], rotation=45, ha='right')
                plt.tight_layout()
                
                plt.savefig(save_path / f'feature_importance_{model_name}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                # Save feature importance to CSV
                importance_df = pd.DataFrame({
                    'feature': feature_names[indices],
                    'importance': importances[indices]
                })
                
                reports_path = Path('reports/model_reports/')
                importance_df.to_csv(reports_path / f'feature_importance_{model_name}.csv', index=False)
    
    def plot_model_comparison(self, save_path):
        """Plot model comparison bar chart"""
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        # Prepare data
        plot_data = []
        for model_name, results in self.results.items():
            for metric in metrics_to_plot:
                value = results['metrics'].get(metric)
                if value is not None:
                    plot_data.append({
                        'Model': model_name,
                        'Metric': metric.replace('_', ' ').title(),
                        'Value': value
                    })
        
        if not plot_data:
            return
            
        plot_df = pd.DataFrame(plot_data)
        
        # Plot
        plt.figure(figsize=(12, 8))
        ax = sns.barplot(x='Metric', y='Value', hue='Model', data=plot_df)
        
        plt.title('Model Performance Comparison', fontsize=16)
        plt.ylabel('Score', fontsize=12)
        plt.xlabel('Metric', fontsize=12)
        plt.ylim(0, 1.0)
        plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add value labels
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', padding=3)
        
        plt.tight_layout()
        plt.savefig(save_path / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_results(self):
        """Save evaluation results"""
        reports_path = Path('reports/model_reports/')
        reports_path.mkdir(parents=True, exist_ok=True)
        
        # Save metrics
        metrics_data = {}
        for model_name, results in self.results.items():
            metrics_data[model_name] = results['metrics']
        
        with open(reports_path / 'performance_metrics.json', 'w') as f:
            json.dump(metrics_data, f, indent=4)
        
        self.logger.info("Results saved to reports/model_reports/")