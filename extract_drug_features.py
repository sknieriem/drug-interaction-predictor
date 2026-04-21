"""
Comprehensive Drug Feature Extraction Pipeline
Fetches all available drug features from public APIs and databases
"""
import requests
import pandas as pd
import numpy as np
import json
import time
from pathlib import Path
from tqdm import tqdm
import pickle

# Paths
DRUG_VOCAB_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_vocab.json"
OUTPUT_DIR = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed"

class DrugFeatureExtractor:
    """Extract comprehensive drug features from multiple sources"""
    
    def __init__(self):
        self.features = {}
        self.failed_drugs = []
        
    def get_atc_codes(self, rxnorm_id):
        """Get ATC classification codes from RxNav API"""
        try:
            url = f"https://rxnav.nlm.nih.gov/REST/rxclass/class/byRxcui.json?rxcui={rxnorm_id}&relaSource=ATC"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if 'rxclassMinConceptList' in data and data['rxclassMinConceptList']:
                    atc_codes = []
                    for item in data['rxclassMinConceptList']['rxclassMinConcept']:
                        atc_codes.append({
                            'code': item.get('classId', ''),
                            'name': item.get('className', '')
                        })
                    return atc_codes
            return []
        except Exception as e:
            print(f"  Error getting ATC for {rxnorm_id}: {e}")
            return []
    
    def get_drug_classes(self, rxnorm_id):
        """Get therapeutic drug classes from RxNav"""
        try:
            url = f"https://rxnav.nlm.nih.gov/REST/rxclass/class/byRxcui.json?rxcui={rxnorm_id}&relaSource=MESH"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if 'rxclassMinConceptList' in data and data['rxclassMinConceptList']:
                    classes = []
                    for item in data['rxclassMinConceptList']['rxclassMinConcept']:
                        classes.append(item.get('className', ''))
                    return classes
            return []
        except Exception as e:
            return []
    
    def get_drug_interactions_rxnorm(self, rxnorm_id):
        """Get known interaction count from RxNorm"""
        try:
            url = f"https://rxnav.nlm.nih.gov/REST/interaction/interaction.json?rxcui={rxnorm_id}"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if 'interactionTypeGroup' in data:
                    count = 0
                    for group in data['interactionTypeGroup']:
                        if 'interactionType' in group:
                            for itype in group['interactionType']:
                                if 'interactionPair' in itype:
                                    count += len(itype['interactionPair'])
                    return count
            return 0
        except Exception as e:
            return 0
    
    def get_pubchem_properties(self, drug_name):
        """Get chemical properties from PubChem"""
        try:
            # Search by name
            search_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{drug_name}/cids/JSON"
            response = requests.get(search_url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if 'IdentifierList' in data and 'CID' in data['IdentifierList']:
                    cid = data['IdentifierList']['CID'][0]
                    
                    # Get properties
                    props_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/MolecularFormula,MolecularWeight,XLogP,TPSA,Complexity,HBondDonorCount,HBondAcceptorCount,RotatableBondCount/JSON"
                    props_response = requests.get(props_url, timeout=10)
                    
                    if props_response.status_code == 200:
                        props_data = props_response.json()
                        if 'PropertyTable' in props_data and 'Properties' in props_data['PropertyTable']:
                            return props_data['PropertyTable']['Properties'][0]
            return {}
        except Exception as e:
            return {}
    
    def extract_all_features(self, rxnorm_id, drug_name=None):
        """Extract all available features for a drug"""
        features = {
            'rxnorm_id': rxnorm_id,
            'atc_codes': [],
            'atc_level1': None,  # Anatomical main group
            'drug_classes': [],
            'known_interactions_count': 0,
            'molecular_weight': None,
            'xlogp': None,  # Lipophilicity
            'tpsa': None,  # Topological polar surface area
            'complexity': None,
            'hbond_donor_count': None,
            'hbond_acceptor_count': None,
            'rotatable_bond_count': None
        }
        
        # Get ATC codes
        atc_codes = self.get_atc_codes(rxnorm_id)
        if atc_codes:
            features['atc_codes'] = [a['code'] for a in atc_codes]
            # ATC level 1 is first character (anatomical group)
            if atc_codes[0]['code']:
                features['atc_level1'] = atc_codes[0]['code'][0]
        
        # Get drug classes
        features['drug_classes'] = self.get_drug_classes(rxnorm_id)
        
        # Get known interactions count
        features['known_interactions_count'] = self.get_drug_interactions_rxnorm(rxnorm_id)
        
        # Get PubChem properties (if drug name available)
        if drug_name:
            pubchem_props = self.get_pubchem_properties(drug_name)
            if pubchem_props:
                features['molecular_weight'] = pubchem_props.get('MolecularWeight')
                features['xlogp'] = pubchem_props.get('XLogP')
                features['tpsa'] = pubchem_props.get('TPSA')
                features['complexity'] = pubchem_props.get('Complexity')
                features['hbond_donor_count'] = pubchem_props.get('HBondDonorCount')
                features['hbond_acceptor_count'] = pubchem_props.get('HBondAcceptorCount')
                features['rotatable_bond_count'] = pubchem_props.get('RotatableBondCount')
        
        return features
    
    def process_all_drugs(self, drug_vocab_path, rate_limit_delay=0.5):
        """Process all drugs in vocabulary"""
        # Load vocabulary
        with open(drug_vocab_path, 'r') as f:
            vocab = json.load(f)
        
        drug_to_idx = vocab['drug_to_idx']
        all_drugs = list(drug_to_idx.keys())
        
        print(f"Processing {len(all_drugs):,} drugs...")
        print("This will take ~15-30 minutes due to API rate limits")
        
        for drug_id in tqdm(all_drugs, desc="Extracting features"):
            if drug_id == '[MASK]':
                continue
                
            features = self.extract_all_features(drug_id)
            self.features[drug_id] = features
            
            # Rate limiting
            time.sleep(rate_limit_delay)
            
            # Save checkpoint every 100 drugs
            if len(self.features) % 100 == 0:
                self.save_checkpoint()
        
        return self.features
    
    def save_checkpoint(self):
        """Save progress checkpoint"""
        checkpoint_path = Path(OUTPUT_DIR) / "drug_features_checkpoint.pkl"
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(self.features, f)
    
    def save_features(self, output_path):
        """Save features to file"""
        # Convert to DataFrame
        df = pd.DataFrame.from_dict(self.features, orient='index')
        df.index.name = 'rxnorm_id'
        df.reset_index(inplace=True)
        
        # Save as parquet
        df.to_parquet(output_path, index=False)
        print(f"\nSaved {len(df):,} drug features to {output_path}")
        
        # Print summary statistics
        print("\nFeature Coverage:")
        print(f"  ATC codes: {(df['atc_codes'].apply(len) > 0).sum():,} drugs ({(df['atc_codes'].apply(len) > 0).mean():.1%})")
        print(f"  Drug classes: {(df['drug_classes'].apply(len) > 0).sum():,} drugs ({(df['drug_classes'].apply(len) > 0).mean():.1%})")
        print(f"  Known interactions: {(df['known_interactions_count'] > 0).sum():,} drugs ({(df['known_interactions_count'] > 0).mean():.1%})")
        print(f"  Molecular weight: {df['molecular_weight'].notna().sum():,} drugs ({df['molecular_weight'].notna().mean():.1%})")
        print(f"  XLogP: {df['xlogp'].notna().sum():,} drugs ({df['xlogp'].notna().mean():.1%})")
        
        return df


def main():
    """Main execution"""
    print("=" * 80)
    print("COMPREHENSIVE DRUG FEATURE EXTRACTION")
    print("=" * 80)
    
    extractor = DrugFeatureExtractor()
    
    # Process all drugs
    features = extractor.process_all_drugs(DRUG_VOCAB_PATH)
    
    # Save features
    output_path = Path(OUTPUT_DIR) / "drug_features_comprehensive.parquet"
    df = extractor.save_features(output_path)
    
    print("\n" + "=" * 80)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"1. Review features: {output_path}")
    print(f"2. Add to patient sequences in preprocessing")
    print(f"3. Retrain with enriched features")


if __name__ == "__main__":
    main()
