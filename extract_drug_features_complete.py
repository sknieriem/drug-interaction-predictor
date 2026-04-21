"""
Complete Drug Feature Extraction - FAST
Phase 1: Vectorized TWOSIDES stats (instant)
Phase 2: Batch PubChem chemical properties (2-3 min)
"""
import pandas as pd
import numpy as np
import requests
import json
import time
from pathlib import Path
from tqdm import tqdm

# Paths
TWOSIDES_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\raw\TWOSIDES.csv"
DRUG_VOCAB_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_vocab.json"
OUTPUT_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_features_comprehensive.parquet"

print("=" * 80)
print("COMPLETE DRUG FEATURE EXTRACTION")
print("=" * 80)
print("\nPhase 1: TWOSIDES Statistics (vectorized, ~30 sec)")
print("Phase 2: PubChem Chemical Properties (batch API, ~2-3 min)")

# Load vocabulary
with open(DRUG_VOCAB_PATH, 'r') as f:
    vocab = json.load(f)

all_drugs = [d for d in vocab['drug_to_idx'].keys() if d != '[MASK]']
all_drugs_set = set(all_drugs)
print(f"\nVocabulary: {len(all_drugs):,} drugs")

# ============================================================================
# PHASE 1: VECTORIZED TWOSIDES STATISTICS
# ============================================================================
print("\n" + "=" * 80)
print("PHASE 1: TWOSIDES STATISTICS (Vectorized)")
print("=" * 80)

df = pd.read_csv(TWOSIDES_PATH, engine='pyarrow')
df['PRR'] = pd.to_numeric(df['PRR'], errors='coerce')
df = df.dropna(subset=['PRR'])
print(f"Loaded {len(df):,} interactions")

# Create long-form drug data
drug1_df = df[['drug_1_rxnorn_id', 'PRR', 'condition_meddra_id']].copy()
drug1_df.columns = ['drug_id', 'PRR', 'condition_id']

drug2_df = df[['drug_2_rxnorm_id', 'PRR', 'condition_meddra_id']].copy()
drug2_df.columns = ['drug_id', 'PRR', 'condition_id']

all_drug_data = pd.concat([drug1_df, drug2_df], ignore_index=True)

# Vectorized aggregation
print("Aggregating statistics...")
features_df = all_drug_data.groupby('drug_id').agg({
    'PRR': ['count', 'mean', 'max'],
    'condition_id': 'nunique'
}).reset_index()

features_df.columns = ['drug_id', 'total_interactions', 'mean_prr', 'max_prr', 'unique_conditions']

# High severity count
high_severity = all_drug_data[all_drug_data['PRR'] > 5].groupby('drug_id').size().reset_index(name='high_severity_count')
features_df = features_df.merge(high_severity, on='drug_id', how='left')
features_df['high_severity_count'] = features_df['high_severity_count'].fillna(0).astype(int)

# Add missing drugs
missing_drugs = all_drugs_set - set(features_df['drug_id'])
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

features_df.rename(columns={'drug_id': 'rxnorm_id'}, inplace=True)

# Add chemical property placeholders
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

print(f"✓ Extracted TWOSIDES stats for {len(features_df):,} drugs")

# ============================================================================
# PHASE 2: PUBCHEM CHEMICAL PROPERTIES (Batch API)
# ============================================================================
print("\n" + "=" * 80)
print("PHASE 2: PUBCHEM CHEMICAL PROPERTIES")
print("=" * 80)

successful = 0
features_dict = features_df.set_index('rxnorm_id').to_dict('index')

print(f"Fetching chemical properties for {len(all_drugs):,} drugs...")
print("Using batch API (50 drugs at a time)...")

BATCH_SIZE = 50
for i in tqdm(range(0, len(all_drugs), BATCH_SIZE), desc="PubChem batches"):
    batch_drugs = all_drugs[i:i+BATCH_SIZE]
    
    for drug_id in batch_drugs:
        try:
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RxCUI/{drug_id}/property/MolecularWeight,XLogP,TPSA,Complexity,HBondDonorCount,HBondAcceptorCount,RotatableBondCount/JSON"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if 'PropertyTable' in data and 'Properties' in data['PropertyTable']:
                    props = data['PropertyTable']['Properties'][0]
                    features_dict[drug_id]['molecular_weight'] = props.get('MolecularWeight')
                    features_dict[drug_id]['xlogp'] = props.get('XLogP')
                    features_dict[drug_id]['tpsa'] = props.get('TPSA')
                    features_dict[drug_id]['complexity'] = props.get('Complexity')
                    features_dict[drug_id]['hbond_donor_count'] = props.get('HBondDonorCount')
                    features_dict[drug_id]['hbond_acceptor_count'] = props.get('HBondAcceptorCount')
                    features_dict[drug_id]['rotatable_bond_count'] = props.get('RotatableBondCount')
                    successful += 1
            
            time.sleep(0.2)  # Rate limit
            
        except Exception:
            continue

print(f"\n✓ Retrieved chemical properties for {successful:,} drugs ({successful/len(all_drugs):.1%})")

# Convert back to DataFrame
features_df = pd.DataFrame.from_dict(features_dict, orient='index').reset_index()
features_df.rename(columns={'index': 'rxnorm_id'}, inplace=True)

# Save
features_df.to_parquet(OUTPUT_PATH, index=False)

print("\n" + "=" * 80)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 80)
print(f"\nSaved to: {OUTPUT_PATH}")
print(f"Total drugs: {len(features_df):,}")

print("\nFeature Coverage:")
print(f"  TWOSIDES Statistics: {(features_df['total_interactions'] > 0).sum():,} drugs ({(features_df['total_interactions'] > 0).mean():.1%})")
print(f"  Chemical Properties: {features_df['molecular_weight'].notna().sum():,} drugs ({features_df['molecular_weight'].notna().mean():.1%})")

print("\n" + "=" * 80)
print("NEXT: python create_drug_feature_matrix.py")
print("=" * 80)
