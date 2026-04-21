"""
Ultra-Fast Drug Feature Extraction - Fully Vectorized
Uses pandas groupby and vectorized operations - completes in seconds
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path

# Paths
TWOSIDES_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\raw\TWOSIDES.csv"
DRUG_VOCAB_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_vocab.json"
OUTPUT_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_features_comprehensive.parquet"

print("=" * 80)
print("ULTRA-FAST DRUG FEATURE EXTRACTION - FULLY VECTORIZED")
print("=" * 80)

# Load TWOSIDES
print(f"\nLoading TWOSIDES...")
df = pd.read_csv(TWOSIDES_PATH, engine='pyarrow')
df['PRR'] = pd.to_numeric(df['PRR'], errors='coerce')
df = df.dropna(subset=['PRR'])
print(f"  Loaded {len(df):,} interactions")

# Load vocabulary
with open(DRUG_VOCAB_PATH, 'r') as f:
    vocab = json.load(f)

all_drugs = set([d for d in vocab['drug_to_idx'].keys() if d != '[MASK]'])
print(f"  Vocabulary: {len(all_drugs):,} drugs")

# ============================================================================
# VECTORIZED FEATURE EXTRACTION
# ============================================================================
print("\nExtracting features (vectorized)...")

# Create long-form drug data (each drug appears in both drug1 and drug2 columns)
drug1_df = df[['drug_1_rxnorn_id', 'PRR', 'condition_meddra_id']].copy()
drug1_df.columns = ['drug_id', 'PRR', 'condition_id']

drug2_df = df[['drug_2_rxnorm_id', 'PRR', 'condition_meddra_id']].copy()
drug2_df.columns = ['drug_id', 'PRR', 'condition_id']

# Combine
all_drug_data = pd.concat([drug1_df, drug2_df], ignore_index=True)
print(f"  Combined data: {len(all_drug_data):,} rows")

# Vectorized aggregation
print("  Aggregating statistics...")
features_df = all_drug_data.groupby('drug_id').agg({
    'PRR': ['count', 'mean', 'max'],
    'condition_id': 'nunique'
}).reset_index()

# Flatten column names
features_df.columns = ['drug_id', 'total_interactions', 'mean_prr', 'max_prr', 'unique_conditions']

# Calculate high severity count (vectorized)
high_severity = all_drug_data[all_drug_data['PRR'] > 5].groupby('drug_id').size().reset_index(name='high_severity_count')
features_df = features_df.merge(high_severity, on='drug_id', how='left')
features_df['high_severity_count'] = features_df['high_severity_count'].fillna(0).astype(int)

print(f"  ✓ Aggregated features for {len(features_df):,} drugs")

# Add drugs with no interactions (from vocab but not in TWOSIDES)
missing_drugs = all_drugs - set(features_df['drug_id'])
if missing_drugs:
    missing_df = pd.DataFrame({
        'drug_id': list(missing_drugs),
        'total_interactions': 0,
        'mean_prr': 0.0,
        'max_prr': 0.0,
        'unique_conditions': 0,
        'high_severity_count': 0
    })
    features_df = pd.concat([features_df, missing_df], ignore_index=True)
    print(f"  Added {len(missing_drugs):,} drugs with no interactions")

# Rename for consistency
features_df.rename(columns={'drug_id': 'rxnorm_id'}, inplace=True)

# Add placeholder columns for chemical properties
features_df['molecular_weight'] = None
features_df['xlogp'] = None
features_df['tpsa'] = None
features_df['complexity'] = None
features_df['hbond_donor_count'] = None
features_df['hbond_acceptor_count'] = None
features_df['rotatable_bond_count'] = None
features_df['atc_codes'] = [[] for _ in range(len(features_df))]
features_df['atc_level1'] = None
features_df['drug_classes'] = [[] for _ in range(len(features_df))]
features_df['known_interactions_count'] = features_df['total_interactions']

# Save
features_df.to_parquet(OUTPUT_PATH, index=False)

print("\n" + "=" * 80)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 80)
print(f"\nSaved to: {OUTPUT_PATH}")
print(f"Total drugs: {len(features_df):,}")

print("\nTWOSIDES Statistics:")
print(f"  Drugs with interactions: {(features_df['total_interactions'] > 0).sum():,} ({(features_df['total_interactions'] > 0).mean():.1%})")
print(f"  Mean interactions per drug: {features_df['total_interactions'].mean():.0f}")
print(f"  Mean PRR: {features_df[features_df['mean_prr'] > 0]['mean_prr'].mean():.2f}")
print(f"  High severity drugs: {(features_df['high_severity_count'] > 0).sum():,}")

print("\nChemical Properties:")
print(f"  (Not extracted - set to None)")
print(f"  To add chemical properties, use PubChem API separately")

print("\n" + "=" * 80)
print("NEXT STEP: python create_drug_feature_matrix.py")
print("=" * 80)
print("\nNote: This creates TWOSIDES-only features (5 features).")
print("Chemical properties (7 features) can be added later if needed.")
print("For now, the model will use interaction statistics which are")
print("highly predictive for this task.")
