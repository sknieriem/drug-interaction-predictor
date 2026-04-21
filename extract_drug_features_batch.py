"""
Fast Chemical Property Extraction via PubChem PUG-REST
Uses batch requests (100 drugs at a time) - much faster than one-by-one
"""
import pandas as pd
import numpy as np
import requests
import json
import time
from pathlib import Path
from tqdm import tqdm

# Paths
DRUG_VOCAB_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_vocab.json"
OUTPUT_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_features_comprehensive.parquet"

print("=" * 80)
print("FAST CHEMICAL PROPERTY EXTRACTION - PUBCHEM BATCH API")
print("=" * 80)

# Load vocabulary
with open(DRUG_VOCAB_PATH, 'r') as f:
    vocab = json.load(f)

all_drugs = [d for d in vocab['drug_to_idx'].keys() if d != '[MASK]']
print(f"\nProcessing {len(all_drugs):,} drugs in batches of 100")

# Batch process
BATCH_SIZE = 100
features = {}

for i in tqdm(range(0, len(all_drugs), BATCH_SIZE), desc="Batches"):
    batch_drugs = all_drugs[i:i+BATCH_SIZE]
    
    # Try to get CIDs for this batch via RxNorm IDs
    # PubChem has RxNorm cross-references
    rxnorm_ids = ','.join(batch_drugs)
    
    try:
        # Search PubChem by RxNorm ID
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RxCUI/{rxnorm_ids}/cids/JSON"
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            if 'IdentifierList' in data:
                cids = data['IdentifierList'].get('CID', [])
                
                if cids:
                    # Get properties for these CIDs
                    cid_str = ','.join(map(str, cids))
                    props_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}/property/MolecularFormula,MolecularWeight,XLogP,TPSA,Complexity,HBondDonorCount,HBondAcceptorCount,RotatableBondCount/JSON"
                    
                    props_response = requests.get(props_url, timeout=30)
                    if props_response.status_code == 200:
                        props_data = props_response.json()
                        
                        # Map back to RxNorm IDs
                        for j, drug_id in enumerate(batch_drugs):
                            if j < len(props_data.get('PropertyTable', {}).get('Properties', [])):
                                props = props_data['PropertyTable']['Properties'][j]
                                features[drug_id] = {
                                    'rxnorm_id': drug_id,
                                    'molecular_weight': props.get('MolecularWeight'),
                                    'xlogp': props.get('XLogP'),
                                    'tpsa': props.get('TPSA'),
                                    'complexity': props.get('Complexity'),
                                    'hbond_donor_count': props.get('HBondDonorCount'),
                                    'hbond_acceptor_count': props.get('HBondAcceptorCount'),
                                    'rotatable_bond_count': props.get('RotatableBondCount'),
                                    'atc_codes': [],
                                    'atc_level1': None,
                                    'drug_classes': [],
                                    'known_interactions_count': 0
                                }
    except Exception as e:
        # Fill with defaults for this batch
        for drug_id in batch_drugs:
            if drug_id not in features:
                features[drug_id] = {
                    'rxnorm_id': drug_id,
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
                    'known_interactions_count': 0
                }
    
    # Rate limit: 5 requests per second
    time.sleep(0.2)

# Fill missing drugs
for drug_id in all_drugs:
    if drug_id not in features:
        features[drug_id] = {
            'rxnorm_id': drug_id,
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
            'known_interactions_count': 0
        }

# Save
df = pd.DataFrame.from_dict(features, orient='index')
df.reset_index(drop=True, inplace=True)
df.to_parquet(OUTPUT_PATH, index=False)

print(f"\n✓ Saved {len(df):,} drug features")
print(f"\nChemical Property Coverage:")
print(f"  Molecular Weight: {df['molecular_weight'].notna().sum():,} ({df['molecular_weight'].notna().mean():.1%})")
print(f"  XLogP: {df['xlogp'].notna().sum():,} ({df['xlogp'].notna().mean():.1%})")
print(f"  TPSA: {df['tpsa'].notna().sum():,} ({df['tpsa'].notna().mean():.1%})")

print("\n" + "=" * 80)
print("Next: python create_drug_feature_matrix.py")
