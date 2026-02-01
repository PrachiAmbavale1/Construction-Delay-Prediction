"""
Feature selection module
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import (
    SelectKBest, f_classif, RFE, 
    SelectFromModel, mutual_info_classif
)
from sklearn.ensemble import RandomForestClassifier
import logging

class FeatureSelector:
    """Handles feature selection operations"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.selected_features = None
        
    def select_features(self, X_train, y_train, X_test=None, method='rf_importance', n_features=20):
        """Select features using specified method"""
        
        self.logger.info(f"Selecting features using {method} method...")
        
        if method == 'kbest':
            return self.select_kbest(X_train, y_train, n_features, X_test)
        elif method == 'rfe':
            return self.select_rfe(X_train, y_train, n_features, X_test)
        elif method == 'rf_importance':
            return self.select_rf_importance(X_train, y_train, n_features, X_test)
        elif method == 'mutual_info':
            return self.select_mutual_info(X_train, y_train, n_features, X_test)
        else:
            self.logger.warning(f"Unknown method {method}, using RF importance")
            return self.select_rf_importance(X_train, y_train, n_features, X_test)
    
    def select_kbest(self, X_train, y_train, n_features, X_test=None):
        """Select features using ANOVA F-value"""
        
        selector = SelectKBest(score_func=f_classif, k=min(n_features, X_train.shape[1]))
        X_train_selected = selector.fit_transform(X_train, y_train)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = X_train.columns[selected_indices].tolist()
        
        self.logger.info(f"Selected {len(selected_features)} features using KBest")
        
        # Transform test data if provided
        if X_test is not None:
            X_test_selected = X_test.iloc[:, selected_indices]
            return X_train_selected, X_test_selected, selected_features
        
        return X_train_selected, selected_features
    
    def select_rfe(self, X_train, y_train, n_features, X_test=None):
        """Select features using Recursive Feature Elimination"""
        
        estimator = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
        
        selector = RFE(
            estimator=estimator,
            n_features_to_select=min(n_features, X_train.shape[1]),
            step=0.1  # Remove 10% of features at each iteration
        )
        
        X_train_selected = selector.fit_transform(X_train, y_train)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = X_train.columns[selected_indices].tolist()
        
        self.logger.info(f"Selected {len(selected_features)} features using RFE")
        
        # Transform test data if provided
        if X_test is not None:
            X_test_selected = X_test.iloc[:, selected_indices]
            return X_train_selected, X_test_selected, selected_features
        
        return X_train_selected, selected_features
    
    def select_rf_importance(self, X_train, y_train, n_features, X_test=None):
        """Select features using Random Forest feature importance"""
        
        rf = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
        
        rf.fit(X_train, y_train)
        
        # Get feature importances
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Select top n features
        n_selected = min(n_features, len(indices))
        selected_indices = indices[:n_selected]
        selected_features = X_train.columns[selected_indices].tolist()
        
        # Get selected data
        X_train_selected = X_train.iloc[:, selected_indices]
        
        self.logger.info(f"Selected {len(selected_features)} features using RF Importance")
        self.logger.info(f"Top 5 features: {selected_features[:5]}")
        
        # Transform test data if provided
        if X_test is not None:
            X_test_selected = X_test.iloc[:, selected_indices]
            return X_train_selected, X_test_selected, selected_features
        
        return X_train_selected, selected_features
    
    def select_mutual_info(self, X_train, y_train, n_features, X_test=None):
        """Select features using mutual information"""
        
        # Calculate mutual information
        mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
        
        # Create feature importance dataframe
        mi_df = pd.DataFrame({
            'feature': X_train.columns,
            'mi_score': mi_scores
        }).sort_values('mi_score', ascending=False)
        
        # Select top n features
        selected_features = mi_df['feature'].head(min(n_features, len(mi_df))).tolist()
        selected_indices = [list(X_train.columns).index(f) for f in selected_features]
        
        # Get selected data
        X_train_selected = X_train.iloc[:, selected_indices]
        
        self.logger.info(f"Selected {len(selected_features)} features using Mutual Information")
        
        # Transform test data if provided
        if X_test is not None:
            X_test_selected = X_test.iloc[:, selected_indices]
            return X_train_selected, X_test_selected, selected_features
        
        return X_train_selected, selected_features
    
    def get_feature_importance_ranking(self, X_train, y_train, method='rf'):
        """Get feature importance rankings"""
        
        if method == 'rf':
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            importances = rf.feature_importances_
            
        elif method == 'mutual_info':
            importances = mutual_info_classif(X_train, y_train, random_state=42)
            
        else:  # f_test
            selector = SelectKBest(score_func=f_classif, k='all')
            selector.fit(X_train, y_train)
            importances = selector.scores_
        
        # Create ranking dataframe
        importance_df = pd.DataFrame({
            'feature': X_train.columns,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        importance_df['rank'] = range(1, len(importance_df) + 1)
        
        return importance_df
    
    def plot_feature_importance(self, importance_df, save_path=None):
        """Plot feature importance"""
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 8))
        plt.barh(importance_df['feature'][:20][::-1], importance_df['importance'][:20][::-1])
        plt.xlabel('Importance Score')
        plt.title('Top 20 Feature Importances')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()