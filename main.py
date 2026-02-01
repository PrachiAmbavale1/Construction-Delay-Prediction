"""
Main execution script for Construction Delay Prediction Pipeline
"""

import warnings
warnings.filterwarnings('ignore')

import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.utils.logger import setup_logger
from src.utils.config_loader import ConfigLoader
from src.data.data_loader import DataLoader
from src.data.data_processor import DataProcessor
from src.features.feature_engineering import FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.models.model_evaluator import ModelEvaluator
from src.visualization.report_generator import ReportGenerator

class ConstructionDelayPipeline:
    """Main pipeline for construction delay prediction"""
    
    def __init__(self, config_path='config/'):
        self.config = ConfigLoader(config_path)
        self.logger = setup_logger(__name__)
        
    def run(self):
        """Execute complete pipeline"""
        self.logger.info("🏗️ Starting Construction Delay Prediction Pipeline")
        
        try:
            # 1. Load and prepare data
            self.logger.info("📊 Step 1: Loading and preparing data")
            data = self.load_data()
            
            # 2. Preprocess data
            self.logger.info("🔧 Step 2: Preprocessing data")
            processed_data = self.preprocess_data(data)
            
            # 3. Feature engineering
            self.logger.info("⚡ Step 3: Feature engineering")
            features = self.engineer_features(processed_data)
            
            # 4. Train models
            self.logger.info("🤖 Step 4: Training models")
            models = self.train_models(features)
            
            # 5. Evaluate models
            self.logger.info("📈 Step 5: Evaluating models")
            results = self.evaluate_models(models, features)
            
            # 6. Generate reports
            self.logger.info("📋 Step 6: Generating reports")
            self.generate_reports(results, features)
            
            self.logger.info("✅ Pipeline completed successfully!")
            
        except Exception as e:
            self.logger.error(f"❌ Pipeline failed: {str(e)}")
            raise
    
    def load_data(self):
        """Load raw data"""
        loader = DataLoader(self.config)
        data = loader.load_raw_data()
        self.logger.info(f"Loaded {len(data)} records")
        return data
    
    def preprocess_data(self, data):
        """Preprocess the data"""
        processor = DataProcessor(self.config)
        processed_data = processor.process(data)
        return processed_data
    
    def engineer_features(self, data):
        """Perform feature engineering"""
        engineer = FeatureEngineer(self.config)
        features = engineer.transform(data)
        return features
    
    def train_models(self, features):
        """Train ML models"""
        trainer = ModelTrainer(self.config)
        models = trainer.train_all_models(features)
        return models
    
    def evaluate_models(self, models, features):
        """Evaluate model performance"""
        evaluator = ModelEvaluator(self.config)
        results = evaluator.evaluate_all(models, features)
        return results
    
    def generate_reports(self, results, features):
        """Generate analysis reports"""
        reporter = ReportGenerator(self.config)
        reporter.generate_all_reports(results, features)

def main():
    """Main execution function"""
    # Create necessary directories
    dirs = ['data/raw', 'data/processed', 'models/trained', 
            'models/scalers', 'models/encoders', 'reports/figures',
            'reports/figures/eda', 'reports/figures/model_performance',
            'reports/figures/business_insights', 'reports/model_reports']
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    # Run pipeline
    pipeline = ConstructionDelayPipeline()
    pipeline.run()

if __name__ == "__main__":
    main()