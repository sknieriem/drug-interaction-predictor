"""
Debug script to investigate TWOSIDES.csv structure and PRR column
"""
import pandas as pd
import numpy as np

# Read first 1000 rows
print("Reading first 1000 rows of TWOSIDES.csv...")
df = pd.read_csv(r'C:\Users\steve\PycharmProjects\DrugInteraction\data\raw\TWOSIDES.csv', nrows=1000)

print("\n" + "="*80)
print("COLUMN INFORMATION")
print("="*80)
print(f"Columns: {df.columns.tolist()}")
print(f"\nShape: {df.shape}")

print("\n" + "="*80)
print("DATA TYPES")
print("="*80)
print(df.dtypes)

print("\n" + "="*80)
print("FIRST 10 ROWS")
print("="*80)
print(df.head(10))

if 'PRR' in df.columns:
    print("\n" + "="*80)
    print("PRR COLUMN ANALYSIS")
    print("="*80)
    print(f"Data type: {df['PRR'].dtype}")
    print(f"\nFirst 20 values:")
    print(df['PRR'].head(20))
    print(f"\nUnique values (first 50): {df['PRR'].unique()[:50]}")
    print(f"\nTotal unique values: {df['PRR'].nunique()}")
    print(f"\nNull count: {df['PRR'].isna().sum()}")
    
    # Try to identify non-numeric values
    print("\n" + "="*80)
    print("CHECKING FOR NON-NUMERIC VALUES")
    print("="*80)
    
    # Try to convert to numeric
    prr_numeric = pd.to_numeric(df['PRR'], errors='coerce')
    non_numeric_mask = prr_numeric.isna() & df['PRR'].notna()
    
    if non_numeric_mask.any():
        print(f"Found {non_numeric_mask.sum()} non-numeric values in PRR column:")
        print(df[non_numeric_mask][['drug_1_id', 'drug_2_id', 'PRR']].head(20))
    else:
        print("All PRR values appear to be numeric or NaN")
        print(f"PRR statistics:")
        print(df['PRR'].astype(float).describe())
else:
    print("\nWARNING: PRR column not found!")
    print("Available columns:", df.columns.tolist())
