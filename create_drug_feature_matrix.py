"""
Create Drug Feature Matrix
One feature vector per drug (not per patient)
To be used in both transformer and LightGBM
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Paths
DRUG_FEATURES_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_features_comprehensive.parquet"
DRUG_VOCAB_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_vocab.json"
OUTPUT_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_feature_matrix.npy"
OUTPUT_METADATA_PATH = r"C:\Users\steve\PycharmProjects\DrugInteraction\data\processed\drug_feature_metadata.json"

def create_drug_feature_matrix():
    """
    Create a feature matrix where each row is a drug
    Row index corresponds to drug vocabulary index
    """
    print("=" * 80)
    print("CREATING PER-DRUG FEATURE MATRIX")
    print("=" * 80)
    
    # Load vocabulary
    with open(DRUG_VOCAB_PATH, 'r') as f:
        vocab = json.load(f)
    
    vocab_size = vocab['vocab_size']
    drug_to_idx = vocab['drug_to_idx']
    idx_to_drug = {int(k): v for k, v in vocab['idx_to_drug'].items()}
    
    print(f"\nVocabulary size: {vocab_size:,}")
    
    # Load drug features
    drug_features_df = pd.read_parquet(DRUG_FEATURES_PATH)
    print(f"Loaded features for {len(drug_features_df):,} drugs")
    
    # Define feature columns
    # TWOSIDES Statistics (5 features) - Chemical properties unavailable
    twosides_cols = [
        'total_interactions',
        'high_severity_count',
        'mean_prr',
        'max_prr',
        'unique_conditions'
    ]
    
    n_features = len(twosides_cols)
    print(f"\nFeatures per drug: {n_features}")
    print(f"  TWOSIDES statistics: {len(twosides_cols)}")
    print(f"  (Chemical properties: unavailable - RxNorm mapping issue)")
    
    # Initialize feature matrix (vocab_size x n_features)
    feature_matrix = np.zeros((vocab_size, n_features), dtype=np.float32)
    
    # Fill in features for each drug
    print("\nBuilding feature matrix...")
    for idx in range(vocab_size):
        if idx == 0:  # [MASK] token
            continue
            
        rxnorm_id = idx_to_drug.get(idx)
        if not rxnorm_id or rxnorm_id == '[MASK]':
            continue
        
        # Get drug features
        drug_row = drug_features_df[drug_features_df['rxnorm_id'] == rxnorm_id]
        
        if len(drug_row) == 0:
            continue
        
        drug_row = drug_row.iloc[0]
        feature_idx = 0
        
        # TWOSIDES statistics (5 features)
        for col in twosides_cols:
            value = drug_row[col]
            if pd.notna(value):
                feature_matrix[idx, feature_idx] = float(value)
            feature_idx += 1
    
    # Normalize all numerical features
    print("\nNormalizing features...")
    scaler = StandardScaler()
    feature_matrix[:, :] = scaler.fit_transform(feature_matrix[:, :])
    
    # Save feature matrix
    np.save(OUTPUT_PATH, feature_matrix)
    print(f"\nSaved feature matrix to {OUTPUT_PATH}")
    print(f"  Shape: {feature_matrix.shape}")
    print(f"  Size: {feature_matrix.nbytes / 1024 / 1024:.2f} MB")
    
    # Save metadata
    metadata = {
        'n_features': n_features,
        'feature_names': twosides_cols,
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist()
    }
    
    with open(OUTPUT_METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {OUTPUT_METADATA_PATH}")
    
    # Print coverage statistics
    print("\nFeature Coverage:")
    non_zero_rows = (feature_matrix.sum(axis=1) != 0).sum()
    print(f"  Drugs with features: {non_zero_rows:,} / {vocab_size:,} ({non_zero_rows/vocab_size:.1%})")
    
    print("\n" + "=" * 80)
    print("FEATURE MATRIX CREATION COMPLETE")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Modify drug_dataset.py to load and concatenate drug features")
    print("2. Update model to accept larger input dimension (1280 + 24 = 1304)")
    print("3. For LightGBM: concatenate drug features with embeddings")
    
    return feature_matrix, metadata


if __name__ == "__main__":
    create_drug_feature_matrix()
