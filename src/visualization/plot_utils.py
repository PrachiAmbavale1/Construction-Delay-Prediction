"""
Plotting utilities module
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px

class PlotUtils:
    """Utility class for creating plots"""
    
    def __init__(self, style='seaborn'):
        self.style = style
        plt.style.use(style)
    
    def plot_correlation_matrix(self, df, save_path=None):
        """Plot correlation matrix"""
        plt.figure(figsize=(12, 10))
        
        # Calculate correlation
        corr = df.corr()
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        # Plot heatmap
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True,
                   cbar_kws={"shrink": 0.8})
        
        plt.title('Feature Correlation Matrix', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_feature_distributions(self, df, features, save_path=None):
        """Plot distributions of multiple features"""
        n_features = len(features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
        axes = axes.flatten()
        
        for idx, feature in enumerate(features):
            if idx >= len(axes):
                break
                
            ax = axes[idx]
            if pd.api.types.is_numeric_dtype(df[feature]):
                df[feature].hist(ax=ax, bins=30, edgecolor='black')
                ax.set_title(f'{feature} Distribution')
                ax.set_xlabel(feature)
                ax.set_ylabel('Frequency')
            else:
                df[feature].value_counts().plot(kind='bar', ax=ax)
                ax.set_title(f'{feature} Categories')
                ax.set_xlabel(feature)
                ax.set_ylabel('Count')
                ax.tick_params(axis='x', rotation=45)
        
        # Hide empty subplots
        for idx in range(len(features), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_target_distribution(self, y, save_path=None):
        """Plot target variable distribution"""
        plt.figure(figsize=(10, 6))
        
        # Count plot
        ax = sns.countplot(x=y)
        
        # Add percentage labels
        total = len(y)
        for p in ax.patches:
            percentage = f'{100 * p.get_height()/total:.1f}%'
            x = p.get_x() + p.get_width() / 2
            y = p.get_height()
            ax.annotate(percentage, (x, y), ha='center', va='bottom')
        
        plt.title('Target Variable Distribution', fontsize=14)
        plt.xlabel('Will Delay (0=No, 1=Yes)')
        plt.ylabel('Count')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_feature_vs_target(self, df, feature, target, save_path=None):
        """Plot feature relationship with target"""
        plt.figure(figsize=(10, 6))
        
        if pd.api.types.is_numeric_dtype(df[feature]):
            # Box plot for numerical features
            ax = sns.boxplot(x=target, y=feature, data=df)
            plt.title(f'{feature} vs Delay Status')
        else:
            # Bar plot for categorical features
            ax = sns.countplot(x=feature, hue=target, data=df)
            plt.title(f'{feature} Distribution by Delay Status')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_interactive_feature_importance(self, importance_df, save_path=None):
        """Create interactive feature importance plot"""
        fig = px.bar(
            importance_df.head(20),
            x='importance',
            y='feature',
            orientation='h',
            color='importance',
            color_continuous_scale='RdYlGn_r',
            title='Top 20 Feature Importances'
        )
        
        fig.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            height=600,
            showlegend=False
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def plot_interactive_correlation(self, df, save_path=None):
        """Create interactive correlation matrix"""
        corr = df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale='RdBu',
            zmid=0,
            text=np.round(corr.values, 2),
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title='Interactive Correlation Matrix',
            height=800,
            width=800
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig