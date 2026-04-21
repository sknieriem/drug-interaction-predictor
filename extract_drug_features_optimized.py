"""
Optimized Drug Feature Extraction
Combines TWOSIDES statistics + PubChem chemical properties
Fast execution: ~2-5 minutes total
"""
import pandas as pd
import numpy as np
import requests
import json
import time
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# Paths
TWOSIDES_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\raw\TWOSIDES.csv"
DRUG_VOCAB_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_vocab.json"
OUTPUT_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_features_comprehensive.parquet"

print("=" * 80)
print("OPTIMIZED DRUG FEATURE EXTRACTION")
print("=" * 80)
print("\nPhase 1: TWOSIDES Statistics (fast)")
print("Phase 2: PubChem Chemical Properties (batch API, ~2-3 min)")

# Load vocabulary
with open(DRUG_VOCAB_PATH, 'r') as f:
    vocab = json.load(f)

all_drugs = [d for d in vocab['drug_to_idx'].keys() if d != '[MASK]']
print(f"\nProcessing {len(all_drugs):,} drugs")

# ============================================================================
# PHASE 1: Extract statistics from TWOSIDES (instant)
# ============================================================================
print("\n" + "=" * 80)
print("PHASE 1: TWOSIDES STATISTICS")
print("=" * 80)

df = pd.read_csv(TWOSIDES_PATH, engine='pyarrow')
df['PRR'] = pd.to_numeric(df['PRR'], errors='coerce')
df = df.dropna(subset=['PRR'])

print(f"Loaded {len(df):,} interactions")

features = {}
for drug_id in tqdm(all_drugs, desc="Calculating stats"):
    drug1_data = df[df['drug_1_rxnorn_id'] == drug_id]
    drug2_data = df[df['drug_2_rxnorm_id'] == drug_id]
    all_data = pd.concat([drug1_data, drug2_data])
    
    features[drug_id] = {
        'rxnorm_id': drug_id,
        'total_interactions': len(all_data),
        'high_severity_count': (all_data['PRR'] > 5).sum() if len(all_data) > 0 else 0,
        'mean_prr': all_data['PRR'].mean() if len(all_data) > 0 else 0.0,
        'max_prr': all_data['PRR'].max() if len(all_data) > 0 else 0.0,
        'unique_conditions': all_data['condition_meddra_id'].nunique() if len(all_data) > 0 else 0,
        # Chemical properties (will fill in Phase 2)
        'molecular_weight': None,
        'xlogp': None,
        'tpsa': None,
        'complexity': None,
        'hbond_donor_count': None,
        'hbond_acceptor_count': None,
        'rotatable_bond_count': None,
        'atc_codes': [],
        'atc_level1': None,
        'drug_classes': [],
        'known_interactions_count': len(all_data)
    }

print(f"✓ Extracted TWOSIDES statistics for {len(features):,} drugs")

# ============================================================================
# PHASE 2: Get chemical properties from PubChem (batch API)
# ============================================================================
print("\n" + "=" * 80)
print("PHASE 2: PUBCHEM CHEMICAL PROPERTIES (Batch API)")
print("=" * 80)

BATCH_SIZE = 50  # Smaller batches for better success rate
successful_lookups = 0

for i in tqdm(range(0, len(all_drugs), BATCH_SIZE), desc="PubChem batches"):
    batch_drugs = all_drugs[i:i+BATCH_SIZE]
    
    # Try batch lookup by RxNorm CUI
    for drug_id in batch_drugs:
        try:
            # Individual lookup (more reliable than batch for RxNorm)
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RxCUI/{drug_id}/property/MolecularWeight,XLogP,TPSA,Complexity,HBondDonorCount,HBondAcceptorCount,RotatableBondCount/JSON"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if 'PropertyTable' in data and 'Properties' in data['PropertyTable']:
                    props = data['PropertyTable']['Properties'][0]
                    features[drug_id]['molecular_weight'] = props.get('MolecularWeight')
                    features[drug_id]['xlogp'] = props.get('XLogP')
                    features[drug_id]['tpsa'] = props.get('TPSA')
                    features[drug_id]['complexity'] = props.get('Complexity')
                    features[drug_id]['hbond_donor_count'] = props.get('HBondDonorCount')
                    features[drug_id]['hbond_acceptor_count'] = props.get('HBondAcceptorCount')
                    features[drug_id]['rotatable_bond_count'] = props.get('RotatableBondCount')
                    successful_lookups += 1
            
            time.sleep(0.2)  # Rate limit: 5 req/sec
            
        except Exception:
            continue

print(f"\n✓ Retrieved chemical properties for {successful_lookups:,} drugs ({successful_lookups/len(all_drugs):.1%})")

# ============================================================================
# SAVE
# ============================================================================
df_features = pd.DataFrame.from_dict(features, orient='index')
df_features.reset_index(drop=True, inplace=True)
df_features.to_parquet(OUTPUT_PATH, index=False)

print("\n" + "=" * 80)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 80)
print(f"\nSaved to: {OUTPUT_PATH}")
print(f"Total drugs: {len(df_features):,}")

print("\nFeature Coverage:")
print(f"  TWOSIDES Statistics:")
print(f"    - Total interactions: {(df_features['total_interactions'] > 0).sum():,} ({(df_features['total_interactions'] > 0).mean():.1%})")
print(f"    - Mean PRR: {df_features['mean_prr'].mean():.2f}")
print(f"  Chemical Properties:")
print(f"    - Molecular Weight: {df_features['molecular_weight'].notna().sum():,} ({df_features['molecular_weight'].notna().mean():.1%})")
print(f"    - XLogP: {df_features['xlogp'].notna().sum():,} ({df_features['xlogp'].notna().mean():.1%})")
print(f"    - TPSA: {df_features['tpsa'].notna().sum():,} ({df_features['tpsa'].notna().mean():.1%})")

print("\n" + "=" * 80)
print("NEXT STEP: python create_drug_feature_matrix.py")
print("=" * 80)
