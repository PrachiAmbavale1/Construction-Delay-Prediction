"""
Model training module
"""

import pickle
from pathlib import Path
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
import numpy as np

class ModelTrainer:
    """Handles model training"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.models = {}
        
    def train_all_models(self, features):
        """Train all ML models"""
        self.logger.info("Training all models...")
        
        # Extract data
        X_train = features['train']['X_selected']
        y_train = features['train']['y']
        
        # Train individual models
        self.models['logistic_regression'] = self.train_logistic_regression(X_train, y_train)
        self.models['random_forest'] = self.train_random_forest(X_train, y_train)
        self.models['xgboost'] = self.train_xgboost(X_train, y_train)
        
        # Train ensemble model
        self.models['ensemble'] = self.train_ensemble_model(X_train, y_train)
        
        # Save all models
        self.save_models()
        
        self.logger.info("Model training completed")
        return self.models
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        self.logger.info("Training Logistic Regression...")
        
        # Get model config
        model_config = self.config.get('model.logistic_regression')
        
        # Create model
        model = LogisticRegression(**model_config)
        
        # Hyperparameter tuning
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        
        # Perform grid search
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=self.config.get('training.cv_folds'),
            scoring=self.config.get('training.scoring_metric'),
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        self.logger.info(f"Best Logistic Regression params: {grid_search.best_params_}")
        self.logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        self.logger.info("Training Random Forest...")
        
        # Get model config
        model_config = self.config.get('model.random_forest')
        
        # Create model
        model = RandomForestClassifier(**model_config)
        
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        # Perform grid search
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=self.config.get('training.cv_folds'),
            scoring=self.config.get('training.scoring_metric'),
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        self.logger.info(f"Best Random Forest params: {grid_search.best_params_}")
        self.logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        self.logger.info("Training XGBoost...")
        
        # Get model config
        model_config = self.config.get('model.xgboost')
        
        # Create model
        model = XGBClassifier(**model_config)
        
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0]
        }
        
        # Perform grid search
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=self.config.get('training.cv_folds'),
            scoring=self.config.get('training.scoring_metric'),
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        self.logger.info(f"Best XGBoost params: {grid_search.best_params_}")
        self.logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def train_ensemble_model(self, X_train, y_train):
        """Train ensemble model"""
        self.logger.info("Training Ensemble Model...")
        
        # Get ensemble config
        ensemble_config = self.config.get('ensemble')
        
        # Create ensemble of trained models
        estimators = [
            ('lr', self.models['logistic_regression']),
            ('rf', self.models['random_forest']),
            ('xgb', self.models['xgboost'])
        ]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting=ensemble_config['voting'],
            weights=ensemble_config['weights']
        )
        
        # Train ensemble
        ensemble.fit(X_train, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(
            ensemble, X_train, y_train,
            cv=self.config.get('training.cv_folds'),
            scoring=self.config.get('training.scoring_metric')
        )
        
        self.logger.info(f"Ensemble CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return ensemble
    
    def save_models(self):
        """Save trained models"""
        models_path = Path('models/trained/')
        models_path.mkdir(parents=True, exist_ok=True)
        
        for model_name, model in self.models.items():
            model_path = models_path / f'{model_name}.pkl'
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            
            self.logger.info(f"Saved {model_name} model to {model_path}")
        
        # Save feature names
        features_path = models_path / 'feature_names.pkl'
        with open(features_path, 'wb') as f:
            pickle.dump(list(self.models['random_forest'].feature_names_in_), f)