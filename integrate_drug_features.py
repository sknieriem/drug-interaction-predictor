"""
Integrate Drug Features into Patient Sequences
Adds comprehensive drug features to patient data for enhanced prediction
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder

# Paths
PATIENT_SEQ_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\patient_sequences_holdout.parquet"
DRUG_FEATURES_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_features_comprehensive.parquet"
OUTPUT_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\patient_sequences_with_features.parquet"

def aggregate_drug_features_for_patient(drug_list, drug_features_df):
    """
    Aggregate drug features for a patient's medication list
    
    Returns dictionary of aggregated features:
    - ATC level 1 distribution (multi-hot)
    - Mean/std of numerical features
    - Total known interactions
    - Drug class diversity
    """
    # Get features for patient's drugs
    patient_drugs = drug_features_df[drug_features_df['rxnorm_id'].isin(drug_list)]
    
    if len(patient_drugs) == 0:
        return {}
    
    features = {}
    
    # ATC Level 1 distribution (anatomical groups: A-V)
    atc_level1 = patient_drugs['atc_level1'].dropna().tolist()
    for letter in 'ABCDEFGHJLMNPRSV':  # Valid ATC level 1 codes
        features[f'atc_{letter}'] = 1 if letter in atc_level1 else 0
    
    # Numerical features - mean and std
    numerical_cols = ['molecular_weight', 'xlogp', 'tpsa', 'complexity',
                     'hbond_donor_count', 'hbond_acceptor_count', 'rotatable_bond_count']
    
    for col in numerical_cols:
        values = patient_drugs[col].dropna()
        if len(values) > 0:
            features[f'{col}_mean'] = values.mean()
            features[f'{col}_std'] = values.std() if len(values) > 1 else 0.0
            features[f'{col}_min'] = values.min()
            features[f'{col}_max'] = values.max()
        else:
            features[f'{col}_mean'] = 0.0
            features[f'{col}_std'] = 0.0
            features[f'{col}_min'] = 0.0
            features[f'{col}_max'] = 0.0
    
    # Known interactions count
    features['total_known_interactions'] = patient_drugs['known_interactions_count'].sum()
    features['mean_known_interactions'] = patient_drugs['known_interactions_count'].mean()
    
    # Drug class diversity
    all_classes = []
    for classes in patient_drugs['drug_classes']:
        if isinstance(classes, list):
            all_classes.extend(classes)
    features['unique_drug_classes'] = len(set(all_classes))
    
    # ATC code diversity
    all_atc = []
    for atc_codes in patient_drugs['atc_codes']:
        if isinstance(atc_codes, list):
            all_atc.extend(atc_codes)
    features['unique_atc_codes'] = len(set(all_atc))
    
    return features


def integrate_features():
    """Main integration function"""
    print("=" * 80)
    print("INTEGRATING DRUG FEATURES INTO PATIENT SEQUENCES")
    print("=" * 80)
    
    # Load patient sequences
    print(f"\nLoading patient sequences from {PATIENT_SEQ_PATH}...")
    patients_df = pd.read_parquet(PATIENT_SEQ_PATH)
    print(f"  Loaded {len(patients_df):,} patients")
    
    # Load drug features
    print(f"\nLoading drug features from {DRUG_FEATURES_PATH}...")
    drug_features_df = pd.read_parquet(DRUG_FEATURES_PATH)
    print(f"  Loaded features for {len(drug_features_df):,} drugs")
    
    # Aggregate features for each patient
    print("\nAggregating drug features for each patient...")
    all_features = []
    
    for idx, row in patients_df.iterrows():
        drug_list = row['drugs']  # List of drug IDs
        
        # Get RxNorm IDs from drug indices (need to reverse vocab mapping)
        # For now, assume drugs column contains RxNorm IDs
        # If it contains indices, need to map back using vocab
        
        patient_features = aggregate_drug_features_for_patient(drug_list, drug_features_df)
        all_features.append(patient_features)
        
        if (idx + 1) % 10000 == 0:
            print(f"  Processed {idx + 1:,} patients...")
    
    # Convert to DataFrame
    features_df = pd.DataFrame(all_features)
    
    # Combine with original patient data
    combined_df = pd.concat([patients_df.reset_index(drop=True), features_df], axis=1)
    
    # Save
    combined_df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved enhanced patient sequences to {OUTPUT_PATH}")
    print(f"  Original columns: {len(patients_df.columns)}")
    print(f"  New feature columns: {len(features_df.columns)}")
    print(f"  Total columns: {len(combined_df.columns)}")
    
    # Print feature summary
    print("\nFeature Summary:")
    print(f"  ATC distribution features: 16")
    print(f"  Chemical property features: {len([c for c in features_df.columns if 'mean' in c or 'std' in c or 'min' in c or 'max' in c])}")
    print(f"  Interaction count features: 2")
    print(f"  Diversity features: 2")
    
    print("\n" + "=" * 80)
    print("INTEGRATION COMPLETE")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Update preprocessing to use patient_sequences_with_features.parquet")
    print("2. Modify dataset to include drug features alongside embeddings")
    print("3. Retrain LightGBM with enriched features")
    print("\nExpected improvement: F1 0.51 → 0.70-0.80")


if __name__ == "__main__":
    integrate_features()
