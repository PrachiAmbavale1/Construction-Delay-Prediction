"""
Create more balanced dataset
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("Creating balanced construction dataset...")

np.random.seed(42)
n_samples = 500

data = pd.DataFrame({
    'Project_ID': [f'PROJ-{1000+i}' for i in range(n_samples)],
    'Project_Type': np.random.choice(['Residential', 'Commercial', 'Industrial', 'Infrastructure'], n_samples, p=[0.4, 0.3, 0.2, 0.1]),
    'Duration_Days': np.random.randint(60, 365, n_samples),
    'Budget_Crores': np.random.randint(10, 200, n_samples),
    'Labor_Count': np.random.randint(30, 500, n_samples),
    'Material_Availability_Score': np.round(np.random.beta(2, 1, n_samples), 2),
    'Weather_Risk_Score': np.round(np.random.beta(1, 3, n_samples), 2),
    'Past_Delays_Count': np.random.poisson(2, n_samples),
    'Contractor_Experience_Years': np.random.randint(1, 30, n_samples),
    'Location_Complexity': np.random.choice(['Low', 'Medium', 'High'], n_samples, p=[0.5, 0.3, 0.2]),
    'Permit_Delay_Days': np.random.randint(0, 30, n_samples),
    'Equipment_Failure_Rate': np.round(np.random.uniform(0, 0.3, n_samples), 2),
    'Subcontractor_Count': np.random.randint(1, 15, n_samples),
    'Client_Changes_Count': np.random.poisson(3, n_samples),
})

# Calculate derived features
data['Budget_Per_Labor'] = data['Budget_Crores'] / data['Labor_Count']
data['Duration_Budget_Ratio'] = data['Duration_Days'] / data['Budget_Crores']
data['Complexity_Score'] = data['Location_Complexity'].map({'Low': 0.1, 'Medium': 0.3, 'High': 0.6})

# Create target variable with higher delay probability
delay_probability = (
    (1 - data['Material_Availability_Score']) * 0.3 +
    data['Weather_Risk_Score'] * 0.25 +
    (data['Past_Delays_Count'] / 5) * 0.15 +  # Increased impact
    (data['Duration_Days'] > 180) * 0.10 +    # Lower threshold
    (data['Budget_Crores'] < 50) * 0.10 +     # Lower threshold
    data['Complexity_Score'] * 0.15 +         # Increased impact
    (data['Permit_Delay_Days'] > 10) * 0.10 + # Lower threshold
    (data['Client_Changes_Count'] > 3) * 0.15  # Increased impact
)

# Add noise
delay_probability += np.random.normal(0, 0.12, n_samples)
delay_probability = np.clip(delay_probability, 0, 1)

# Adjust to get ~35% delay rate
threshold_adjustment = np.percentile(delay_probability, 65)
data['Delay_Probability'] = np.round(delay_probability, 3)
data['Will_Delay'] = (data['Delay_Probability'] > threshold_adjustment).astype(int)

# Create actual delay days
data['Actual_Delay_Days'] = 0
mask = data['Will_Delay'] == 1
data.loc[mask, 'Actual_Delay_Days'] = np.random.randint(7, 120, mask.sum())

# Save data
Path('data/raw').mkdir(parents=True, exist_ok=True)
data.to_csv('data/raw/construction_projects_delay_data.csv', index=False)

print(f"Created balanced dataset with {n_samples} projects")
print(f"Delay Rate: {data['Will_Delay'].mean():.1%} ({data['Will_Delay'].sum()} delayed projects)")
print(f"\nDataset saved to: data/raw/construction_projects_delay_data.csv")

# Show some statistics
print("\nDataset Statistics:")
print(f"Average Duration: {data['Duration_Days'].mean():.0f} days")
print(f"Average Budget: ₹{data['Budget_Crores'].mean():.0f} crores")
print(f"Average Labor: {data['Labor_Count'].mean():.0f} workers")
print(f"\nDelay by Project Type:")
print(data.groupby('Project_Type')['Will_Delay'].mean().sort_values(ascending=False))

print("\n✅ Balanced dataset created successfully!")