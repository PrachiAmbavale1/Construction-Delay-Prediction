"""
Feature engineering module
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import logging

class FeatureEngineer:
    """Handles feature engineering"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def transform(self, data_dict):
        """Apply feature transformations"""
        self.logger.info("Starting feature engineering...")
        
        # Extract data
        train_data = data_dict['train']
        test_data = data_dict['test']
        
        # Create interaction features
        X_train = self.create_interaction_features(train_data['X'])
        X_test = self.create_interaction_features(test_data['X'])
        
        # Create polynomial features
        X_train = self.create_polynomial_features(X_train, degree=2)
        X_test = self.create_polynomial_features(X_test, degree=2)
        
        # Create business-specific features
        X_train = self.create_business_features(X_train)
        X_test = self.create_business_features(X_test)
        
        # Update data dictionaries
        train_data['X_engineered'] = X_train
        test_data['X_engineered'] = X_test
        
        # Feature selection
        selected_features = self.select_features(train_data, test_data)
        
        train_data['X_selected'] = train_data['X_engineered'][selected_features]
        test_data['X_selected'] = test_data['X_engineered'][selected_features]
        
        self.logger.info(f"Feature engineering completed. Selected {len(selected_features)} features")
        
        return {
            'train': train_data,
            'test': test_data,
            'selected_features': selected_features
        }
    
    def create_interaction_features(self, X):
        """Create interaction features"""
        df = X.copy()
        
        # Material-Weather interaction
        if 'Material_Availability_Score' in df.columns and 'Weather_Risk_Score' in df.columns:
            df['Material_Weather_Risk'] = (1 - df['Material_Availability_Score']) * df['Weather_Risk_Score']
        
        # Budget-Complexity interaction
        if 'Budget_Crores' in df.columns and 'Complexity_Score' in df.columns:
            df['Budget_Complexity_Ratio'] = df['Budget_Crores'] * df['Complexity_Score']
        
        # Labor-Experience interaction
        if 'Labor_Count' in df.columns and 'Contractor_Experience_Years' in df.columns:
            df['Labor_Experience_Ratio'] = df['Labor_Count'] / (df['Contractor_Experience_Years'] + 1)
        
        # Duration-Permit interaction
        if 'Duration_Days' in df.columns and 'Permit_Delay_Days' in df.columns:
            df['Permit_Duration_Ratio'] = df['Permit_Delay_Days'] / df['Duration_Days']
        
        return df
    
    def create_polynomial_features(self, X, degree=2):
        """Create polynomial features for selected columns"""
        df = X.copy()
        
        # Select columns for polynomial features
        poly_columns = [
            'Material_Availability_Score',
            'Weather_Risk_Score',
            'Past_Delays_Count',
            'Complexity_Score'
        ]
        
        existing_columns = [col for col in poly_columns if col in df.columns]
        
        if existing_columns:
            poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=True)
            poly_features = poly.fit_transform(df[existing_columns])
            
            # Create feature names
            feature_names = poly.get_feature_names_out(existing_columns)
            
            # Add polynomial features to dataframe
            poly_df = pd.DataFrame(poly_features, columns=feature_names, index=df.index)
            
            # Remove original columns from poly_df to avoid duplicates
            for col in existing_columns:
                if col in poly_df.columns:
                    poly_df = poly_df.drop(columns=[col])
            
            # Concatenate with original dataframe
            df = pd.concat([df, poly_df], axis=1)
        
        return df
    
    def create_business_features(self, X):
        """Create business-specific features"""
        df = X.copy()
        
        # Risk Score (Composite Index)
        risk_components = []
        
        if 'Material_Availability_Score' in df.columns:
            risk_components.append((1 - df['Material_Availability_Score']) * 0.25)
        
        if 'Weather_Risk_Score' in df.columns:
            risk_components.append(df['Weather_Risk_Score'] * 0.20)
        
        if 'Past_Delays_Count' in df.columns:
            risk_components.append((df['Past_Delays_Count'] / 10) * 0.15)
        
        if 'Complexity_Score' in df.columns:
            risk_components.append(df['Complexity_Score'] * 0.15)
        
        if 'Equipment_Failure_Rate' in df.columns:
            risk_components.append(df['Equipment_Failure_Rate'] * 0.10)
        
        if 'Client_Changes_Count' in df.columns:
            risk_components.append((df['Client_Changes_Count'] / 10) * 0.15)
        
        if risk_components:
            df['Composite_Risk_Score'] = sum(risk_components)
        
        # Efficiency Metrics
        if 'Duration_Days' in df.columns and 'Budget_Crores' in df.columns:
            df['Daily_Budget_Rate'] = df['Budget_Crores'] / df['Duration_Days']
        
        if 'Labor_Count' in df.columns and 'Duration_Days' in df.columns:
            df['Man_Days_Required'] = df['Labor_Count'] * df['Duration_Days']
        
        # Critical Path Risk
        critical_risk = 0
        if 'Material_Weather_Risk' in df.columns:
            critical_risk += df['Material_Weather_Risk'] * 0.4
        
        if 'Permit_Duration_Ratio' in df.columns:
            critical_risk += df['Permit_Duration_Ratio'] * 0.3
        
        if 'Client_Changes_Count' in df.columns:
            critical_risk += (df['Client_Changes_Count'] / 10) * 0.3
        
        df['Critical_Path_Risk'] = critical_risk
        
        return df
    
    def select_features(self, train_data, test_data, n_features=20):
        """Select most important features"""
        from sklearn.feature_selection import SelectKBest, f_classif
        
        X_train = train_data['X_engineered']
        y_train = train_data['y']
        
        # Use ANOVA F-value for feature selection
        selector = SelectKBest(score_func=f_classif, k=min(n_features, X_train.shape[1]))
        selector.fit(X_train, y_train)
        
        selected_features = X_train.columns[selector.get_support()].tolist()
        
        # Always include key business features
        key_features = [
            'Material_Availability_Score',
            'Weather_Risk_Score',
            'Past_Delays_Count',
            'Composite_Risk_Score',
            'Budget_Per_Labor'
        ]
        
        for feature in key_features:
            if feature in X_train.columns and feature not in selected_features:
                selected_features.append(feature)
        
        return selected_features