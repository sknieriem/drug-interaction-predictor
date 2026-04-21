"""
Data Preprocessing with Hold-Out Drug Pairs Test
This version splits drug pairs into train/test BEFORE generating patients
to test true generalization to unseen drug combinations
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import config_drug as cfg

def load_and_split_twosides(path=cfg.TWOSIDES_PATH, test_size=0.2, random_state=42):
    """
    Load TWOSIDES and split drug pairs into train/test
    
    Returns:
        train_pairs_df: Drug pairs for training (80%)
        test_pairs_df: Drug pairs for testing (20%)
        all_drugs: Set of all unique drugs
    """
    print(f"Loading TWOSIDES from {path}...")
    df = pd.read_csv(path, engine='pyarrow')
    
    print(f"  Initial rows: {len(df):,}")
    
    # Convert PRR to float32, coercing errors (like duplicate headers) to NaN
    df['PRR'] = pd.to_numeric(df['PRR'], errors='coerce').astype('float32')
    
    # Drop rows where PRR is NaN (invalid data)
    initial_len = len(df)
    df = df.dropna(subset=['PRR']).copy()
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped:,} rows with invalid PRR values")
    
    # Calculate severity from PRR
    df['severity'] = np.clip(df['PRR'] / 5.0, 0, 1).astype('float32')
    df['is_interaction'] = (df['PRR'] > 2).astype(np.int8)
    
    print(f"  Loaded {len(df):,} drug-drug interactions")
    
    # Filter to common interactions
    print(f"\nFiltering to top {cfg.TOP_N_CONDITIONS if hasattr(cfg, 'TOP_N_CONDITIONS') else 100} conditions...")
    top_n = getattr(cfg, 'TOP_N_CONDITIONS', 100)
    top_conditions = df['condition_meddra_id'].value_counts().head(top_n).index
    df = df[df['condition_meddra_id'].isin(top_conditions)].copy()
    print(f"  Filtered to {len(df):,} interactions")
    
    # Build drug-pair lookup with max severity (vectorized)
    print("\nBuilding drug-pair lookup...")
    d1_arr = df['drug_1_rxnorn_id'].values
    d2_arr = df['drug_2_rxnorm_id'].values
    
    pair_keys = np.column_stack([
        np.minimum(d1_arr, d2_arr),
        np.maximum(d1_arr, d2_arr)
    ])
    
    df['pair_key'] = list(map(tuple, pair_keys))
    
    # Group by pair and take max severity
    pair_severity_df = df.groupby('pair_key')['severity'].max().reset_index()
    pair_severity_df.columns = ['pair_key', 'max_severity']
    
    print(f"  Found {len(pair_severity_df):,} unique drug pairs")
    
    # Split pairs into train/test
    train_pairs, test_pairs = train_test_split(
        pair_severity_df,
        test_size=test_size,
        random_state=random_state,
        stratify=(pair_severity_df['max_severity'] > cfg.SEVERITY_THRESHOLD).astype(int)
    )
    
    print(f"\nDrug pair split:")
    print(f"  Train pairs: {len(train_pairs):,}")
    print(f"  Test pairs: {len(test_pairs):,}")
    
    # Get all unique drugs
    all_drugs = set(df['drug_1_rxnorn_id'].unique()) | set(df['drug_2_rxnorm_id'].unique())
    print(f"  Unique drugs: {len(all_drugs):,}")
    
    # Create train/test dictionaries
    train_dict = dict(zip(train_pairs['pair_key'], train_pairs['max_severity']))
    test_dict = dict(zip(test_pairs['pair_key'], test_pairs['max_severity']))
    
    return train_dict, test_dict, all_drugs

def build_drug_vocabulary(all_drugs):
    """Create drug ID vocabulary"""
    print("\nBuilding drug vocabulary...")
    
    # Reserve ID 0 for [MASK] token
    drug_to_idx = {drug: idx + 1 for idx, drug in enumerate(sorted(all_drugs))}
    idx_to_drug = {idx: drug for drug, idx in drug_to_idx.items()}
    idx_to_drug[0] = '[MASK]'
    
    vocab = {
        'drug_to_idx': drug_to_idx,
        'idx_to_drug': idx_to_drug,
        'vocab_size': len(all_drugs) + 1
    }
    
    print(f"  Vocabulary size: {vocab['vocab_size']:,} (including [MASK])")
    
    # Save vocabulary
    with open(cfg.DRUG_VOCAB_PATH, 'w') as f:
        json.dump(vocab, f, indent=2)
    print(f"  Saved vocabulary to {cfg.DRUG_VOCAB_PATH}")
    
    return vocab

def create_patient_sequences_with_split(
    train_pairs_dict,
    test_pairs_dict,
    vocab,
    n_train_patients=800000,  # Scaled up to 800K
    n_test_patients=200000    # Scaled up to 200K
):
    """
    Generate patients using train pairs for training set
    and test pairs for test set
    """
    print(f"\nGenerating patient sequences...")
    print(f"  Train patients: {n_train_patients:,} (using train pairs)")
    print(f"  Test patients: {n_test_patients:,} (using test pairs)")
    
    drug_to_idx = vocab['drug_to_idx']
    all_drugs = np.array(list(drug_to_idx.keys()))
    
    def generate_patients(n_patients, pairs_dict, split_name):
        """Generate patients using specific drug pairs"""
        print(f"\n  Generating {split_name} patients...")
        
        # Pre-generate random data
        n_drugs_array = np.random.choice(
            range(cfg.MIN_DRUGS_PER_PATIENT, cfg.MAX_DRUGS_PER_PATIENT + 1),
            size=n_patients,
            p=cfg.DRUG_COUNT_PROBS
        )
        ages = np.random.randint(18, 91, size=n_patients)
        genders = np.random.choice([0, 1], size=n_patients)
        
        patients = []
        
        for i in range(n_patients):
            n_drugs = n_drugs_array[i]
            drug_list = np.random.choice(all_drugs, size=n_drugs, replace=False)
            
            # Calculate interaction risk using split-specific pairs
            risk_scores = []
            for j in range(len(drug_list)):
                for k in range(j + 1, len(drug_list)):
                    d1, d2 = sorted([drug_list[j], drug_list[k]])
                    pair_key = (d1, d2)
                    
                    if pair_key in pairs_dict:
                        risk_scores.append(pairs_dict[pair_key])
            
            target_severity = float(np.max(risk_scores)) if risk_scores else 0.0
            has_interaction = int(target_severity > cfg.SEVERITY_THRESHOLD)
            
            drug_indices = [drug_to_idx[d] for d in drug_list]
            
            patients.append({
                'patient_id': i,
                'drugs': drug_indices,
                'age': int(ages[i]),
                'gender': int(genders[i]),
                'n_drugs': n_drugs,
                'interaction_severity': target_severity,
                'has_interaction': has_interaction
            })
            
            if (i + 1) % 10000 == 0:
                print(f"    Generated {i + 1:,} patients...")
        
        df = pd.DataFrame(patients)
        print(f"  {split_name} statistics:")
        print(f"    Interaction rate: {df['has_interaction'].mean():.2%}")
        print(f"    Mean severity: {df['interaction_severity'].mean():.4f}")
        
        return df
    
    # Generate train and test patients separately
    train_df = generate_patients(n_train_patients, train_pairs_dict, "TRAIN")
    test_df = generate_patients(n_test_patients, test_pairs_dict, "TEST")
    
    # Add split indicator
    train_df['split'] = 'train'
    test_df['split'] = 'test'
    
    # Combine
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    
    return combined_df

def main():
    """Run hold-out pairs preprocessing pipeline"""
    print("=" * 80)
    print("DRUG INTERACTION PREPROCESSING - HOLD-OUT PAIRS TEST")
    print("=" * 80)
    
    # Load and split drug pairs
    train_pairs, test_pairs, all_drugs = load_and_split_twosides()
    
    # Build vocabulary
    vocab = build_drug_vocabulary(all_drugs)
    
    # Generate patients with split
    patient_df = create_patient_sequences_with_split(
        train_pairs,
        test_pairs,
        vocab,
        n_train_patients=80000,
        n_test_patients=20000
    )
    
    # Save
    output_path = cfg.PATIENT_SEQUENCES_PATH.replace('.parquet', '_holdout.parquet')
    patient_df.to_parquet(output_path, index=False, engine='pyarrow')
    print(f"\nSaved patient sequences to {output_path}")
    print(f"  File size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB")
    
    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"  1. Update config_drug.py VOCAB_SIZE to {vocab['vocab_size']}")
    print(f"  2. Run: python train_transformer_holdout.py")
    print(f"  3. This will test TRUE GENERALIZATION to unseen drug pairs!")

if __name__ == "__main__":
    main()
