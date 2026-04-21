"""
Simplified Drug Features - No External APIs Required
Uses only data we already have from TWOSIDES
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import defaultdict

# Paths
TWOSIDES_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\raw\TWOSIDES.csv"
DRUG_VOCAB_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_vocab.json"
OUTPUT_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_features_comprehensive.parquet"

print("=" * 80)
print("SIMPLIFIED DRUG FEATURE EXTRACTION - NO APIS")
print("=" * 80)

# Load TWOSIDES
print(f"\nLoading TWOSIDES from {TWOSIDES_PATH}...")
df = pd.read_csv(TWOSIDES_PATH, engine='pyarrow')
print(f"  Loaded {len(df):,} interactions")

# Load vocabulary
with open(DRUG_VOCAB_PATH, 'r') as f:
    vocab = json.load(f)

drug_to_idx = vocab['drug_to_idx']
all_drugs = [d for d in drug_to_idx.keys() if d != '[MASK]']

print(f"\nExtracting features for {len(all_drugs):,} drugs...")

# Build features from TWOSIDES data itself
drug_features = defaultdict(lambda: {
    'rxnorm_id': None,
    'total_interactions': 0,
    'high_severity_interactions': 0,
    'mean_prr': 0.0,
    'max_prr': 0.0,
    'unique_conditions': 0,
    'appears_as_drug1': 0,
    'appears_as_drug2': 0,
    'atc_codes': [],
    'atc_level1': None,
    'drug_classes': [],
    'molecular_weight': None,
    'xlogp': None,
    'tpsa': None,
    'complexity': None,
    'hbond_donor_count': None,
    'hbond_acceptor_count': None,
    'rotatable_bond_count': None
})

# Convert PRR to numeric
df['PRR'] = pd.to_numeric(df['PRR'], errors='coerce')
df = df.dropna(subset=['PRR'])

# Calculate features from TWOSIDES
print("  Calculating interaction statistics...")
for drug_id in all_drugs:
    drug_features[drug_id]['rxnorm_id'] = drug_id
    
    # Drug 1 interactions
    drug1_data = df[df['drug_1_rxnorn_id'] == drug_id]
    drug_features[drug_id]['appears_as_drug1'] = len(drug1_data)
    
    # Drug 2 interactions
    drug2_data = df[df['drug_2_rxnorm_id'] == drug_id]
    drug_features[drug_id]['appears_as_drug2'] = len(drug2_data)
    
    # Combined
    all_drug_data = pd.concat([drug1_data, drug2_data])
    
    if len(all_drug_data) > 0:
        drug_features[drug_id]['total_interactions'] = len(all_drug_data)
        drug_features[drug_id]['high_severity_interactions'] = (all_drug_data['PRR'] > 5).sum()
        drug_features[drug_id]['mean_prr'] = all_drug_data['PRR'].mean()
        drug_features[drug_id]['max_prr'] = all_drug_data['PRR'].max()
        drug_features[drug_id]['unique_conditions'] = all_drug_data['condition_meddra_id'].nunique()

# Convert to DataFrame
features_df = pd.DataFrame.from_dict(drug_features, orient='index')
features_df.reset_index(drop=True, inplace=True)

# Save
features_df.to_parquet(OUTPUT_PATH, index=False)

print(f"\n✓ Saved {len(features_df):,} drug features to {OUTPUT_PATH}")
print(f"\nFeature Summary (from TWOSIDES data):")
print(f"  Total interactions: mean={features_df['total_interactions'].mean():.0f}, max={features_df['total_interactions'].max():.0f}")
print(f"  High severity: mean={features_df['high_severity_interactions'].mean():.0f}")
print(f"  Mean PRR: mean={features_df['mean_prr'].mean():.2f}, max={features_df['mean_prr'].max():.2f}")
print(f"  Unique conditions: mean={features_df['unique_conditions'].mean():.0f}")

print("\n" + "=" * 80)
print("FEATURE EXTRACTION COMPLETE - READY FOR MATRIX CREATION")
print("=" * 80)
print("\nNext: python create_drug_feature_matrix.py")
