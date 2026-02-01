"""
Data preprocessing module
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
from pathlib import Path
import logging

class DataProcessor:
    """Handles data preprocessing"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.scaler = None
        self.label_encoders = {}
        
    def process(self, df):
        """Complete data processing pipeline"""
        self.logger.info("Starting data processing...")
        
        # Clean data
        df_clean = self.clean_data(df)
        
        # Handle missing values
        df_filled = self.handle_missing_values(df_clean)
        
        # Encode categorical variables
        df_encoded = self.encode_categorical(df_filled)
        
        # Split data
        train_data, test_data = self.split_data(df_encoded)
        
        # Scale features
        train_scaled, test_scaled = self.scale_features(train_data, test_data)
        
        # Save processed data
        self.save_processed_data(train_scaled, test_scaled)
        
        self.logger.info("Data processing completed")
        return {
            'train': train_scaled,
            'test': test_scaled,
            'original': df_encoded
        }
    
    def clean_data(self, df):
        """Clean raw data"""
        # Remove duplicates
        df_clean = df.drop_duplicates()
        
        # Fix data types
        numerical_features = self.config.get('data.features.numerical')
        for feature in numerical_features:
            if feature in df_clean.columns:
                df_clean[feature] = pd.to_numeric(df_clean[feature], errors='coerce')
        
        # Handle outliers using IQR method
        for feature in numerical_features:
            if feature in df_clean.columns:
                Q1 = df_clean[feature].quantile(0.25)
                Q3 = df_clean[feature].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap outliers
                df_clean[feature] = np.where(
                    df_clean[feature] > upper_bound,
                    upper_bound,
                    np.where(
                        df_clean[feature] < lower_bound,
                        lower_bound,
                        df_clean[feature]
                    )
                )
        
        return df_clean
    
    def handle_missing_values(self, df):
        """Handle missing values"""
        # Fill numerical features with median
        numerical_features = self.config.get('data.features.numerical')
        for feature in numerical_features:
            if feature in df.columns and df[feature].isnull().any():
                median_value = df[feature].median()
                df[feature].fillna(median_value, inplace=True)
        
        # Fill categorical features with mode
        categorical_features = self.config.get('data.features.categorical')
        for feature in categorical_features:
            if feature in df.columns and df[feature].isnull().any():
                mode_value = df[feature].mode()[0]
                df[feature].fillna(mode_value, inplace=True)
        
        return df
    
    def encode_categorical(self, df):
        """Encode categorical variables"""
        categorical_features = self.config.get('data.features.categorical')
        
        for feature in categorical_features:
            if feature in df.columns:
                le = LabelEncoder()
                df[feature] = le.fit_transform(df[feature])
                self.label_encoders[feature] = le
        
        # Save encoders
        self.save_encoders()
        
        return df
    
    def split_data(self, df):
        """Split data into train and test sets"""
        target = self.config.get('data.features.target')
        test_size = self.config.get('training.test_size')
        random_state = self.config.get('training.random_state')
        
        X = df.drop(columns=[target, 'Project_ID', 'Delay_Probability', 'Actual_Delay_Days'], errors='ignore')
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state, 
            stratify=y
        )
        
        train_data = {'X': X_train, 'y': y_train}
        test_data = {'X': X_test, 'y': y_test}
        
        return train_data, test_data
    
    def scale_features(self, train_data, test_data):
        """Scale features using StandardScaler"""
        self.scaler = StandardScaler()
        
        # Fit on training data
        train_data['X_scaled'] = self.scaler.fit_transform(train_data['X'])
        test_data['X_scaled'] = self.scaler.transform(test_data['X'])
        
        # Save scaler
        self.save_scaler()
        
        return train_data, test_data
    
    def save_processed_data(self, train_data, test_data):
        """Save processed data"""
        processed_path = Path(self.config.get('data.processed_path'))
        processed_path.mkdir(parents=True, exist_ok=True)
        
        # Save training data
        train_df = pd.DataFrame(train_data['X_scaled'], columns=train_data['X'].columns)
        train_df['Will_Delay'] = train_data['y'].values
        train_df.to_csv(processed_path / 'train_data.csv', index=False)
        
        # Save test data
        test_df = pd.DataFrame(test_data['X_scaled'], columns=test_data['X'].columns)
        test_df['Will_Delay'] = test_data['y'].values
        test_df.to_csv(processed_path / 'test_data.csv', index=False)
        
        # Save feature names
        with open(processed_path / 'feature_names.pkl', 'wb') as f:
            pickle.dump(train_data['X'].columns.tolist(), f)
        
        self.logger.info("Processed data saved")
    
    def save_scaler(self):
        """Save fitted scaler"""
        scaler_path = Path('models/scalers/')
        scaler_path.mkdir(parents=True, exist_ok=True)
        
        with open(scaler_path / 'standard_scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
    
    def save_encoders(self):
        """Save label encoders"""
        encoders_path = Path('models/encoders/')
        encoders_path.mkdir(parents=True, exist_ok=True)
        
        with open(encoders_path / 'label_encoders.pkl', 'wb') as f:
            pickle.dump(self.label_encoders, f)