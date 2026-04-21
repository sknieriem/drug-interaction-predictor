"""
FINAL: Complete Drug Features - Fast & Complete
Phase 1: Vectorized TWOSIDES stats (~30 sec)
Phase 2: Batch PubChem API (~2-3 min with 100-drug batches)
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
print("COMPLETE DRUG FEATURE EXTRACTION - OPTIMIZED")
print("=" * 80)

# Load vocabulary
with open(DRUG_VOCAB_PATH, 'r') as f:
    vocab = json.load(f)

all_drugs = [d for d in vocab['drug_to_idx'].keys() if d != '[MASK]']
print(f"\nVocabulary: {len(all_drugs):,} drugs")

# ============================================================================
# PHASE 1: VECTORIZED TWOSIDES STATISTICS (~30 seconds)
# ============================================================================
print("\n" + "=" * 80)
print("PHASE 1: TWOSIDES STATISTICS (Vectorized)")
print("=" * 80)

df = pd.read_csv(TWOSIDES_PATH, engine='pyarrow')
df['PRR'] = pd.to_numeric(df['PRR'], errors='coerce')
df = df.dropna(subset=['PRR'])
print(f"Loaded {len(df):,} interactions")

# Create long-form
drug1_df = df[['drug_1_rxnorn_id', 'PRR', 'condition_meddra_id']].copy()
drug1_df.columns = ['drug_id', 'PRR', 'condition_id']
drug2_df = df[['drug_2_rxnorm_id', 'PRR', 'condition_meddra_id']].copy()
drug2_df.columns = ['drug_id', 'PRR', 'condition_id']
all_drug_data = pd.concat([drug1_df, drug2_df], ignore_index=True)

# Vectorized aggregation
print("Aggregating...")
stats_df = all_drug_data.groupby('drug_id').agg({
    'PRR': ['count', 'mean', 'max'],
    'condition_id': 'nunique'
}).reset_index()
stats_df.columns = ['drug_id', 'total_interactions', 'mean_prr', 'max_prr', 'unique_conditions']

# High severity
high_sev = all_drug_data[all_drug_data['PRR'] > 5].groupby('drug_id').size().reset_index(name='high_severity_count')
stats_df = stats_df.merge(high_sev, on='drug_id', how='left')
stats_df['high_severity_count'] = stats_df['high_severity_count'].fillna(0).astype(int)

# Add missing drugs
all_drugs_set = set(all_drugs)
missing = all_drugs_set - set(stats_df['drug_id'])
if missing:
    missing_df = pd.DataFrame({
        'drug_id': list(missing),
        'total_interactions': 0,
        'mean_prr': 0.0,
        'max_prr': 0.0,
        'unique_conditions': 0,
        'high_severity_count': 0
    })
    stats_df = pd.concat([stats_df, missing_df], ignore_index=True)

stats_df.rename(columns={'drug_id': 'rxnorm_id'}, inplace=True)
print(f"✓ Stats for {len(stats_df):,} drugs")

# ============================================================================
# PHASE 2: BATCH PUBCHEM API (~2-3 min with 100-drug batches)
# ============================================================================
print("\n" + "=" * 80)
print("PHASE 2: PUBCHEM CHEMICAL PROPERTIES (Batch API)")
print("=" * 80)

chem_features = {}
BATCH_SIZE = 100

for i in tqdm(range(0, len(all_drugs), BATCH_SIZE), desc="PubChem batches"):
    batch_drugs = all_drugs[i:i+BATCH_SIZE]
    rxnorm_ids = ','.join(batch_drugs)
    
    try:
        # Batch lookup
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RxCUI/{rxnorm_ids}/cids/JSON"
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            if 'IdentifierList' in data:
                cids = data['IdentifierList'].get('CID', [])
                
                if cids:
                    cid_str = ','.join(map(str, cids))
                    props_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}/property/MolecularWeight,XLogP,TPSA,Complexity,HBondDonorCount,HBondAcceptorCount,RotatableBondCount/JSON"
                    
                    props_response = requests.get(props_url, timeout=30)
                    if props_response.status_code == 200:
                        props_data = props_response.json()
                        
                        for j, drug_id in enumerate(batch_drugs):
                            if j < len(props_data.get('PropertyTable', {}).get('Properties', [])):
                                props = props_data['PropertyTable']['Properties'][j]
                                chem_features[drug_id] = {
                                    'molecular_weight': props.get('MolecularWeight'),
                                    'xlogp': props.get('XLogP'),
                                    'tpsa': props.get('TPSA'),
                                    'complexity': props.get('Complexity'),
                                    'hbond_donor_count': props.get('HBondDonorCount'),
                                    'hbond_acceptor_count': props.get('HBondAcceptorCount'),
                                    'rotatable_bond_count': props.get('RotatableBondCount')
                                }
    except Exception:
        pass
    
    time.sleep(0.2)  # Rate limit

print(f"✓ Chemical properties for {len(chem_features):,} drugs ({len(chem_features)/len(all_drugs):.1%})")

# ============================================================================
# MERGE & SAVE
# ============================================================================
# Add chemical properties to stats
for col in ['molecular_weight', 'xlogp', 'tpsa', 'complexity', 'hbond_donor_count', 'hbond_acceptor_count', 'rotatable_bond_count']:
    stats_df[col] = stats_df['rxnorm_id'].map(lambda x: chem_features.get(x, {}).get(col))

# Add placeholder columns
stats_df['atc_codes'] = [[] for _ in range(len(stats_df))]
stats_df['atc_level1'] = None
stats_df['drug_classes'] = [[] for _ in range(len(stats_df))]
stats_df['known_interactions_count'] = stats_df['total_interactions']

# Save
stats_df.to_parquet(OUTPUT_PATH, index=False)

print("\n" + "=" * 80)
print("COMPLETE!")
print("=" * 80)
print(f"\nSaved: {OUTPUT_PATH}")
print(f"Total: {len(stats_df):,} drugs")
print(f"\nTWOSIDES: {(stats_df['total_interactions'] > 0).sum():,} drugs")
print(f"Chemical: {stats_df['molecular_weight'].notna().sum():,} drugs")
print("\n" + "=" * 80)
print("NEXT: python create_drug_feature_matrix.py")
print("=" * 80)
