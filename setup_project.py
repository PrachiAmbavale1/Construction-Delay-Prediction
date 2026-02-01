"""
Complete project setup script
"""

import os
import sys
from pathlib import Path
import subprocess

def print_step(step_num, description):
    print(f"\n{'='*60}")
    print(f"STEP {step_num}: {description}")
    print(f"{'='*60}")

def run_command(command, description):
    print(f"\n{description}...")
    print(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Success")
            if result.stdout:
                print(result.stdout)
        else:
            print("❌ Failed")
            if result.stderr:
                print(f"Error: {result.stderr}")
        return result.returncode
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return 1

def main():
    print("🏗️ Construction Delay Prediction - Complete Setup")
    
    # Step 1: Create directory structure
    print_step(1, "Creating Directory Structure")
    
    directories = [
        'data/raw',
        'data/processed',
        'models/trained',
        'models/scalers',
        'models/encoders',
        'reports/figures',
        'reports/figures/eda',
        'reports/figures/model_performance',
        'reports/figures/business_insights',
        'reports/model_reports',
        'app/streamlit',
        'src/data',
        'src/features',
        'src/models',
        'src/visualization',
        'src/utils',
        'tests',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  Created: {directory}/")
    
    # Step 2: Create __init__.py files
    print_step(2, "Creating Package Files")
    
    init_files = [
        'src/__init__.py',
        'src/data/__init__.py',
        'src/features/__init__.py',
        'src/models/__init__.py',
        'src/visualization/__init__.py',
        'src/utils/__init__.py'
    ]
    
    for init_file in init_files:
        Path(init_file).touch()
        print(f"  Created: {init_file}")
    
    # Step 3: Create balanced dataset
    print_step(3, "Creating Balanced Dataset")
    
    # Import and run create_balanced_data
    import create_balanced_data
    
    # Step 4: Install requirements
    print_step(4, "Installing Requirements")
    
    # Create requirements.txt
    requirements = '''pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
streamlit>=1.28.0
plotly>=5.14.0
joblib>=1.3.0
pyyaml>=6.0
jupyter>=1.0.0
'''
    
    with open('requirements.txt', 'w') as f:
        f.write(requirements)
    
    print("✅ Created requirements.txt")
    
    # Install packages
    return_code = run_command(
        "pip install -r requirements.txt",
        "Installing Python packages"
    )
    
    if return_code != 0:
        print("⚠️ Some packages may not have installed correctly")
        print("You can install them manually: pip install pandas numpy scikit-learn matplotlib seaborn streamlit")
    
    # Step 5: Train models
    print_step(5, "Training Models")
    
    # Run the training
    import run_simple
    
    # Step 6: Create Streamlit app
    print_step(6, "Creating Streamlit App")
    
    import create_streamlit_app
    
    # Step 7: Final instructions
    print_step(7, "Setup Complete!")
    
    print("\n🎉 PROJECT SETUP COMPLETED SUCCESSFULLY!")
    print("\n📁 Project Structure Created:")
    print("  ├── data/raw/construction_projects_delay_data.csv")
    print("  ├── models/trained/ (ML models)")
    print("  ├── app/streamlit/app.py")
    print("  ├── src/ (source code)")
    print("  └── requirements.txt")
    
    print("\n🚀 To run the Streamlit app:")
    print("  streamlit run app/streamlit/app.py")
    
    print("\n📊 To explore the data:")
    print("  python -c \"import pandas as pd; df = pd.read_csv('data/raw/construction_projects_delay_data.csv'); print(df.head())\"")
    
    print("\n🤖 To retrain models:")
    print("  python run_simple.py")
    
    print("\n💡 Business Value:")
    print('  "Is model se company pehle hi risk identify kar sakti hai"')
    print("  (This model helps companies identify risks early)")

if __name__ == "__main__":
    main()