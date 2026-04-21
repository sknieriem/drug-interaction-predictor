"""
Data Preprocessing: Generate Synthetic Patient Medication Sequences
Adapted from NBA pipeline for drug-drug interaction prediction
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
import config_drug as cfg

def load_twosides(path=cfg.TWOSIDES_PATH):
    """Load TWOSIDES dataset"""
    print(f"Loading TWOSIDES from {path}...")
    # Don't specify dtype - let pandas infer, then we'll clean it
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
    
    # Calculate severity from PRR (Proportional Reporting Ratio)
    # PRR > 2 indicates significant interaction
    df['severity'] = np.clip(df['PRR'] / 5.0, 0, 1).astype('float32')  # Normalize to 0-1
    df['is_interaction'] = (df['PRR'] > 2).astype(np.int8)  # Use int8 to save memory
    
    print(f"  Loaded {len(df):,} drug-drug interactions")
    print(f"  Unique drugs: {df['drug_1_rxnorn_id'].nunique() + df['drug_2_rxnorm_id'].nunique()}")
    print(f"  Interaction rate: {df['is_interaction'].mean():.2%}")
    
    return df

def filter_common_interactions(df, top_n_conditions=100):
    """Filter to most common side effects to reduce noise"""
    top_conditions = df['condition_meddra_id'].value_counts().head(top_n_conditions).index
    filtered = df[df['condition_meddra_id'].isin(top_conditions)].copy()
    print(f"  Filtered to {len(filtered):,} interactions with top {top_n_conditions} conditions")
    return filtered

def build_drug_vocabulary(df):
    """Create drug ID vocabulary"""
    all_drugs = set(df['drug_1_rxnorn_id'].unique()) | set(df['drug_2_rxnorm_id'].unique())
    
    # Reserve ID 0 for [MASK] token
    drug_to_idx = {drug: idx + 1 for idx, drug in enumerate(sorted(all_drugs))}
    idx_to_drug = {idx: drug for drug, idx in drug_to_idx.items()}
    idx_to_drug[0] = '[MASK]'
    
    vocab = {
        'drug_to_idx': drug_to_idx,
        'idx_to_drug': idx_to_drug,
        'vocab_size': len(all_drugs) + 1  # +1 for [MASK]
    }
    
    print(f"  Vocabulary size: {vocab['vocab_size']:,} (including [MASK])")
    
    # Save vocabulary
    with open(cfg.DRUG_VOCAB_PATH, 'w') as f:
        json.dump(vocab, f, indent=2)
    print(f"  Saved vocabulary to {cfg.DRUG_VOCAB_PATH}")
    
    return vocab

def create_patient_sequences(df, vocab, n_patients=cfg.N_SYNTHETIC_PATIENTS):
    """
    Generate synthetic patient medication lists from pairwise interaction data
    
    Returns DataFrame with columns:
    - patient_id: Unique patient identifier
    - drugs: List of drug IDs (remapped to vocab indices)
    - age: Patient age (18-90)
    - gender: 0=F, 1=M
    - n_drugs: Number of concurrent medications
    - interaction_severity: Max severity across all drug pairs
    - has_interaction: Binary indicator (1 if any pair has PRR > 2)
    """
    print(f"\nGenerating {n_patients:,} synthetic patient sequences...")
    
    # Build fast lookup dictionary for drug pairs -> max severity (fully vectorized!)
    print("  Building drug-pair lookup dictionary...")
    
    # Use numpy for vectorized pair creation
    d1_arr = df['drug_1_rxnorn_id'].values
    d2_arr = df['drug_2_rxnorm_id'].values
    
    # Create sorted pairs using numpy (much faster than apply)
    pair_keys = np.column_stack([
        np.minimum(d1_arr, d2_arr),
        np.maximum(d1_arr, d2_arr)
    ])
    
    # Convert to tuples for dictionary keys
    df['pair_key'] = list(map(tuple, pair_keys))
    
    # Group by pair and take max severity
    drug_pair_severity = df.groupby('pair_key')['severity'].max().to_dict()
    
    print(f"  Built lookup for {len(drug_pair_severity):,} unique drug pairs")
    
    drug_to_idx = vocab['drug_to_idx']
    all_drugs = np.array(list(drug_to_idx.keys()))  # Convert to numpy array for fast sampling
    
    # Pre-generate all random data (vectorized)
    print("  Generating patient data...")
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
        
        # Sample drugs without replacement (fast with numpy array)
        drug_list = np.random.choice(all_drugs, size=n_drugs, replace=False)
        
        # Calculate interaction risk using fast dictionary lookup
        risk_scores = []
        for j in range(len(drug_list)):
            for k in range(j + 1, len(drug_list)):
                d1, d2 = sorted([drug_list[j], drug_list[k]])
                pair_key = (d1, d2)
                
                # Fast O(1) lookup instead of O(n) dataframe query
                if pair_key in drug_pair_severity:
                    risk_scores.append(drug_pair_severity[pair_key])
        
        # Target: max severity across all pairs (0 if no known interactions)
        target_severity = float(np.max(risk_scores)) if risk_scores else 0.0
        has_interaction = int(target_severity > cfg.SEVERITY_THRESHOLD)
        
        # Remap drug IDs to vocabulary indices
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
            print(f"  Generated {i + 1:,} patients...")
    
    patient_df = pd.DataFrame(patients)
    
    print(f"\nDataset statistics:")
    print(f"  Total patients: {len(patient_df):,}")
    print(f"  Interaction rate: {patient_df['has_interaction'].mean():.2%}")
    print(f"  Mean severity: {patient_df['interaction_severity'].mean():.4f}")
    print(f"  Mean drugs per patient: {patient_df['n_drugs'].mean():.2f}")
    
    return patient_df

def save_patient_sequences(patient_df, path=cfg.PATIENT_SEQUENCES_PATH):
    """Save patient sequences to parquet"""
    patient_df.to_parquet(path, index=False, engine='pyarrow')
    print(f"\nSaved patient sequences to {path}")
    print(f"  File size: {Path(path).stat().st_size / 1024 / 1024:.2f} MB")

def main():
    """Run full preprocessing pipeline"""
    print("=" * 80)
    print("DRUG INTERACTION PREPROCESSING")
    print("=" * 80)
    
    # Load TWOSIDES
    twosides = load_twosides()
    
    # Filter to common interactions
    twosides_filtered = filter_common_interactions(twosides)
    
    # Build vocabulary
    vocab = build_drug_vocabulary(twosides_filtered)
    
    # Generate patient sequences
    patient_df = create_patient_sequences(twosides_filtered, vocab)
    
    # Save
    save_patient_sequences(patient_df)
    
    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"  1. Review {cfg.PATIENT_SEQUENCES_PATH}")
    print(f"  2. Update config_drug.py VOCAB_SIZE to {vocab['vocab_size']}")
    print(f"  3. Run: python train_transformer.py")

if __name__ == "__main__":
    main()
