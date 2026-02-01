"""
Data loading module
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

class DataLoader:
    """Handles data loading operations"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def load_raw_data(self):
        """Load raw construction data"""
        data_path = Path(self.config.get('data.raw_path'))
        
        if not data_path.exists():
            self.logger.error(f"Data file not found: {data_path}")
            # Generate synthetic data if file doesn't exist
            return self.generate_synthetic_data()
        
        try:
            df = pd.read_csv(data_path)
            self.logger.info(f"Loaded data shape: {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            raise
    
    def generate_synthetic_data(self, n_samples=500):
        """Generate synthetic construction data"""
        self.logger.info("Generating synthetic data...")
        
        np.random.seed(42)
        
        data = {
            'Project_ID': [f'PROJ-{1000+i}' for i in range(n_samples)],
            'Project_Type': np.random.choice(
                ['Residential', 'Commercial', 'Industrial', 'Infrastructure'], 
                n_samples, 
                p=[0.4, 0.3, 0.2, 0.1]
            ),
            'Duration_Days': np.random.randint(60, 365, n_samples),
            'Budget_Crores': np.random.randint(10, 200, n_samples),
            'Labor_Count': np.random.randint(30, 500, n_samples),
            'Material_Availability_Score': np.round(np.random.beta(2, 1, n_samples), 2),
            'Weather_Risk_Score': np.round(np.random.beta(1, 3, n_samples), 2),
            'Past_Delays_Count': np.random.poisson(2, n_samples),
            'Contractor_Experience_Years': np.random.randint(1, 30, n_samples),
            'Location_Complexity': np.random.choice(
                ['Low', 'Medium', 'High'], 
                n_samples, 
                p=[0.5, 0.3, 0.2]
            ),
            'Permit_Delay_Days': np.random.randint(0, 30, n_samples),
            'Equipment_Failure_Rate': np.round(np.random.uniform(0, 0.3, n_samples), 2),
            'Subcontractor_Count': np.random.randint(1, 15, n_samples),
            'Client_Changes_Count': np.random.poisson(3, n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Calculate derived features
        df['Budget_Per_Labor'] = df['Budget_Crores'] / df['Labor_Count']
        df['Duration_Budget_Ratio'] = df['Duration_Days'] / df['Budget_Crores']
        df['Complexity_Score'] = df['Location_Complexity'].map(
            {'Low': 0.1, 'Medium': 0.3, 'High': 0.6}
        )
        
        # Create target variable
        delay_probability = (
            (1 - df['Material_Availability_Score']) * 0.25 +
            df['Weather_Risk_Score'] * 0.20 +
            (df['Past_Delays_Count'] / 10) * 0.15 +
            (df['Duration_Days'] > 200) * 0.10 +
            (df['Budget_Crores'] < 30) * 0.10 +
            df['Complexity_Score'] * 0.10 +
            (df['Permit_Delay_Days'] > 15) * 0.05 +
            (df['Client_Changes_Count'] > 5) * 0.05
        )
        
        delay_probability += np.random.normal(0, 0.08, n_samples)
        delay_probability = np.clip(delay_probability, 0, 1)
        
        df['Delay_Probability'] = np.round(delay_probability, 3)
        df['Will_Delay'] = (df['Delay_Probability'] > 0.5).astype(int)
        
        # Create actual delay days
        df['Actual_Delay_Days'] = 0
        mask = df['Will_Delay'] == 1
        df.loc[mask, 'Actual_Delay_Days'] = np.random.randint(7, 90, mask.sum())
        
        # Save synthetic data
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
        
        self.logger.info(f"Generated synthetic data with {n_samples} records")
        return df