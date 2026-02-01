"""
Configuration loader module
"""

import yaml
from pathlib import Path
import logging

class ConfigLoader:
    """Loads and manages configuration files"""
    
    def __init__(self, config_path='config/'):
        self.config_path = Path(config_path)
        self.config = {}
        self.logger = logging.getLogger(__name__)
        self.load_all_configs()
    
    def load_all_configs(self):
        """Load all configuration files"""
        config_files = {
            'model': 'model_config.yaml',
            'data': 'data_config.yaml',
            'feature': 'feature_config.yaml',
            'app': 'app_config.yaml'
        }
        
        for config_type, filename in config_files.items():
            file_path = self.config_path / filename
            
            if file_path.exists():
                with open(file_path, 'r') as f:
                    self.config[config_type] = yaml.safe_load(f)
                self.logger.info(f"Loaded {config_type} configuration")
            else:
                self.logger.warning(f"Config file not found: {file_path}")
                # Create default config
                self.config[config_type] = self.get_default_config(config_type)
        
        # Merge all configs into one
        self.merged_config = {}
        for config in self.config.values():
            self.merged_config.update(config)
    
    def get_default_config(self, config_type):
        """Get default configuration"""
        if config_type == 'model':
            return {
                'random_forest': {
                    'n_estimators': 100,
                    'max_depth': 20,
                    'min_samples_split': 5,
                    'random_state': 42,
                    'n_jobs': -1
                },
                'logistic_regression': {
                    'C': 1.0,
                    'penalty': 'l2',
                    'solver': 'liblinear',
                    'max_iter': 1000,
                    'random_state': 42
                }
            }
        elif config_type == 'data':
            return {
                'raw_path': 'data/raw/construction_projects_delay_data.csv',
                'processed_path': 'data/processed/',
                'features': {
                    'numerical': [
                        'Duration_Days', 'Budget_Crores', 'Labor_Count',
                        'Material_Availability_Score', 'Weather_Risk_Score',
                        'Past_Delays_Count', 'Contractor_Experience_Years',
                        'Permit_Delay_Days', 'Equipment_Failure_Rate',
                        'Subcontractor_Count', 'Client_Changes_Count'
                    ],
                    'categorical': ['Project_Type', 'Location_Complexity'],
                    'target': 'Will_Delay'
                }
            }
        else:
            return {}
    
    def get(self, key, default=None):
        """Get configuration value using dot notation"""
        keys = key.split('.')
        value = self.merged_config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def save_config(self, config_type, data):
        """Save configuration to file"""
        file_path = self.config_path / f"{config_type}_config.yaml"
        
        with open(file_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        
        self.logger.info(f"Saved configuration to {file_path}")