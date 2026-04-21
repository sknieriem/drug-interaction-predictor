"""
Debug script to find problematic rows in full TWOSIDES.csv
"""
import pandas as pd
import numpy as np

print("Reading FULL TWOSIDES.csv (this may take a moment)...")
# Read without specifying dtypes to see what pandas infers
df = pd.read_csv(r'C:\Users\steve\PycharmProjects\DrugInteraction\data\raw\TWOSIDES.csv', 
                 engine='pyarrow')

print(f"\nTotal rows: {len(df):,}")
print(f"Columns: {df.columns.tolist()}")

print("\n" + "="*80)
print("PRR COLUMN ANALYSIS (FULL DATASET)")
print("="*80)
print(f"Data type: {df['PRR'].dtype}")
print(f"Null count: {df['PRR'].isna().sum():,}")

# Check if PRR is object type (string)
if df['PRR'].dtype == 'object':
    print("\n⚠️  PRR column is 'object' type (contains strings)")
    
    # Try to convert to numeric
    prr_numeric = pd.to_numeric(df['PRR'], errors='coerce')
    non_numeric_mask = prr_numeric.isna() & df['PRR'].notna()
    
    print(f"\nNon-numeric values found: {non_numeric_mask.sum():,}")
    
    if non_numeric_mask.any():
        print("\nFirst 20 problematic rows:")
        problematic = df[non_numeric_mask][['drug_1_rxnorn_id', 'drug_1_concept_name', 
                                             'drug_2_rxnorm_id', 'drug_2_concept_name', 
                                             'PRR']].head(20)
        print(problematic)
        
        print("\nUnique non-numeric PRR values:")
        print(df[non_numeric_mask]['PRR'].unique()[:50])
else:
    print("\n✓ PRR column is numeric")
    print(f"\nPRR statistics:")
    print(df['PRR'].describe())

print("\n" + "="*80)
print("SOLUTION: Loading with proper dtype specification")
print("="*80)

# Try loading with dtype specification
print("\nAttempting to load with PRR as float, coercing errors...")
df_fixed = pd.read_csv(r'C:\Users\steve\PycharmProjects\DrugInteraction\data\raw\TWOSIDES.csv',
                       engine='pyarrow',
                       dtype={'PRR': 'float64'})

print(f"✓ Successfully loaded with float64 dtype")
print(f"PRR dtype: {df_fixed['PRR'].dtype}")
print(f"PRR null count: {df_fixed['PRR'].isna().sum():,}")
print(f"\nPRR statistics:")
print(df_fixed['PRR'].describe())
