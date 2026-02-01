"""
Helper functions module
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import json
from datetime import datetime

def save_object(obj, filepath):
    """Save object to pickle file"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)

def load_object(filepath):
    """Load object from pickle file"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def save_json(data, filepath):
    """Save data to JSON file"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4)

def load_json(filepath):
    """Load data from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

def calculate_statistics(df):
    """Calculate basic statistics for DataFrame"""
    stats = {
        'num_rows': len(df),
        'num_columns': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
        'numeric_columns': list(df.select_dtypes(include=np.number).columns),
        'categorical_columns': list(df.select_dtypes(exclude=np.number).columns)
    }
    return stats

def create_timestamp():
    """Create timestamp string"""
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def check_memory_usage(df):
    """Check memory usage of DataFrame"""
    memory_usage = df.memory_usage(deep=True).sum() / 1024**2  # MB
    return f"{memory_usage:.2f} MB"

def get_project_root():
    """Get project root directory"""
    return Path(__file__).parent.parent.parent

def create_directory_structure():
    """Create project directory structure"""
    directories = [
        'data/raw',
        'data/processed',
        'models/trained',
        'models/scalers',
        'models/encoders',
        'reports/figures/eda',
        'reports/figures/model_performance',
        'reports/figures/business_insights',
        'reports/model_reports',
        'logs',
        'tests'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directory structure created")