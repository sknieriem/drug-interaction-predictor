"""
Drug Interaction Dataset
Adapted from NBA InMemoryLineupDataset for drug sequences
Now includes per-drug features (chemical properties, ATC codes, etc.)
"""
import torch
import numpy as np
import pandas as pd
import config_drug as cfg
from pathlib import Path

# Load drug feature matrix (once, globally)
DRUG_FEATURE_MATRIX_PATH = Path(cfg.DATA_DIR) / "processed" / "drug_feature_matrix.npy"
DRUG_FEATURE_MATRIX = None

def load_drug_features():
    """Load drug feature matrix (cached globally)"""
    global DRUG_FEATURE_MATRIX
    if DRUG_FEATURE_MATRIX is None:
        if DRUG_FEATURE_MATRIX_PATH.exists():
            DRUG_FEATURE_MATRIX = np.load(DRUG_FEATURE_MATRIX_PATH)
            print(f"Loaded drug feature matrix: {DRUG_FEATURE_MATRIX.shape} (5 TWOSIDES features per drug)")
        else:
            print(f"Warning: Drug feature matrix not found at {DRUG_FEATURE_MATRIX_PATH}")
            print("Run: python extract_drug_features_FINAL.py")
            print("Then: python create_drug_feature_matrix.py")
            # Create dummy features (all zeros) as fallback
            DRUG_FEATURE_MATRIX = np.zeros((cfg.VOCAB_SIZE, 5), dtype=np.float32)
    return DRUG_FEATURE_MATRIX

class DrugInteractionDataset(torch.utils.data.Dataset):
    """
    Dataset for drug interaction prediction
    
    Mirrors NBA InMemoryLineupDataset structure:
    - 25-token categorical sequence
    - 28 numeric features
    - MLM targets (masked drug tokens)
    - Regression target (interaction severity)
    - Classification target (has_interaction)
    """
    
    def __init__(self, df, config=None, sample_frac=1.0):
        """
        Args:
            df: DataFrame with columns [drugs, age, gender, n_drugs, interaction_severity, has_interaction]
            config: Config object (uses cfg module if None)
            sample_frac: Fraction of data to sample (for training efficiency)
        """
        super().__init__()
        self.config = config or cfg
        self.full_df = df
        self.sample_frac = sample_frac
        
        # Load drug feature matrix
        self.drug_features = load_drug_features()
        self.n_drug_features = self.drug_features.shape[1]  # Should be 24
        
        self._prepare_tensors(df if sample_frac >= 1.0 else df.sample(frac=sample_frac))
    
    def resample(self):
        """Resample training data (for data augmentation)"""
        sampled = self.full_df.sample(frac=self.sample_frac)
        self._prepare_tensors(sampled)
        return len(sampled)
    
    def _prepare_tensors(self, df):
        """
        Prepare tensors matching NBA format:
        - lineup_data: [batch, 25] categorical tokens
        - numeric_features: [batch, 28] float features
        - margin_raw: [batch] regression targets (severity)
        - act_ou: [batch] binary targets (has_interaction)
        """
        n_rows = len(df)
        
        # =====================================================================
        # CATEGORICAL TOKENS (25 positions)
        # =====================================================================
        # Positions 0-9: Drug IDs (pad with 0 if < 10 drugs)
        # Position 10: Gender (0 or 1)
        # Position 11: Age bin (0-8)
        # Position 12: Number of drugs
        # Positions 13-24: Padding (reserved for future context)
        
        self.lineup_data = torch.zeros((n_rows, 25), dtype=torch.long)
        
        for i, row in enumerate(df.itertuples()):
            drugs = row.drugs[:cfg.MAX_DRUGS_PER_PATIENT]  # Truncate if > 10
            
            # Drug IDs (positions 0-9)
            for j, drug_id in enumerate(drugs):
                self.lineup_data[i, j] = drug_id
            
            # Context tokens
            self.lineup_data[i, 10] = row.gender  # 0 or 1
            self.lineup_data[i, 11] = min(row.age // 10, 8)  # Age bins: 0-8
            self.lineup_data[i, 12] = row.n_drugs  # Number of drugs
            
            # Positions 13-24 remain 0 (padding)
        
        # =====================================================================
        # NUMERIC FEATURES (28 dimensions)
        # =====================================================================
        # Feature 0: Age normalized (0-1)
        # Feature 1: Gender (0 or 1)
        # Feature 2: Number of drugs normalized (0-1)
        # Features 3-12: Binary indicators for each drug slot (1 if filled, 0 if padded)
        # Features 13-27: Reserved (set to 0 for now)
        
        self.numeric_features = torch.zeros((n_rows, 28), dtype=torch.float32)
        
        for i, row in enumerate(df.itertuples()):
            # Age normalized to [0, 1]
            self.numeric_features[i, 0] = (row.age - 18) / (90 - 18)  # 18-90 → 0-1
            
            # Gender
            self.numeric_features[i, 1] = float(row.gender)
            
            # Number of drugs normalized
            self.numeric_features[i, 2] = (row.n_drugs - cfg.MIN_DRUGS_PER_PATIENT) / \
                                          (cfg.MAX_DRUGS_PER_PATIENT - cfg.MIN_DRUGS_PER_PATIENT)
            
            # Drug slot indicators (1 if drug present, 0 if padded)
            for j in range(cfg.MAX_DRUGS_PER_PATIENT):
                self.numeric_features[i, 3 + j] = 1.0 if j < row.n_drugs else 0.0
            
            # Features 13-27 reserved for future use (comorbidities, lab values, etc.)
            # Currently set to 0
        
        # =====================================================================
        # TARGETS
        # =====================================================================
        # Regression: Interaction severity (0-1)
        self.margin_raw = torch.from_numpy(
            df['interaction_severity'].values.astype(np.float32)
        )
        
        # Classification: Has significant interaction (0 or 1)
        self.act_ou = torch.from_numpy(
            df['has_interaction'].values.astype(np.int8)
        )
    
    def __len__(self):
        return len(self.lineup_data)
    
    def __getitem__(self, idx):
        """
        Returns dict matching NBA dataset format + drug features:
        - x: [25] categorical tokens (with MLM masking applied)
        - numeric: [28] numeric features
        - drug_features: [10, 5] per-drug features for the 10 drug slots
        - mlm_targets: [25] MLM targets (-100 for unmasked positions)
        - reg: scalar regression target (severity)
        - act_ou: scalar binary target (has_interaction)
        """
        x = self.lineup_data[idx].clone()
        
        # Get drug features for this patient's drugs (positions 0-9)
        drug_ids = x[:cfg.MAX_DRUGS_PER_PATIENT].numpy()  # [10]
        patient_drug_features = self.drug_features[drug_ids]  # [10, 24]
        patient_drug_features = torch.from_numpy(patient_drug_features)
        
        # MLM masking: Only mask drug positions (0-9), not context tokens
        mask = torch.rand(cfg.MAX_DRUGS_PER_PATIENT) < cfg.MASK_PROB
        
        # Create MLM targets (only for drug positions)
        mlm_targets = torch.full((25,), -100, dtype=torch.long)  # -100 = ignore
        mlm_targets[:cfg.MAX_DRUGS_PER_PATIENT] = x[:cfg.MAX_DRUGS_PER_PATIENT].clone()
        mlm_targets[:cfg.MAX_DRUGS_PER_PATIENT][~mask] = -100  # Only predict masked tokens
        
        # Apply masking to input
        x[:cfg.MAX_DRUGS_PER_PATIENT][mask] = cfg.MASK_TOKEN_ID
        
        return {
            'x': x,
            'numeric': self.numeric_features[idx],
            'drug_features': patient_drug_features,  # NEW: [10, 24]
            'mlm_targets': mlm_targets,
            'reg': self.margin_raw[idx],
            'act_ou': self.act_ou[idx]
        }


def test_dataset():
    """Test dataset creation with dummy data"""
    print("Testing DrugInteractionDataset...")
    
    # Create dummy patient data
    dummy_data = {
        'patient_id': [0, 1, 2],
        'drugs': [[1, 2, 3], [4, 5], [6, 7, 8, 9, 10]],
        'age': [45, 67, 82],
        'gender': [0, 1, 0],
        'n_drugs': [3, 2, 5],
        'interaction_severity': [0.3, 0.7, 0.9],
        'has_interaction': [0, 1, 1]
    }
    df = pd.DataFrame(dummy_data)
    
    # Create dataset
    dataset = DrugInteractionDataset(df)
    
    print(f"  Dataset size: {len(dataset)}")
    print(f"  Token tensor shape: {dataset.lineup_data.shape}")
    print(f"  Numeric features shape: {dataset.numeric_features.shape}")
    
    # Test __getitem__
    batch = dataset[0]
    print(f"\nSample batch:")
    print(f"  x shape: {batch['x'].shape}")
    print(f"  numeric shape: {batch['numeric'].shape}")
    print(f"  mlm_targets shape: {batch['mlm_targets'].shape}")
    print(f"  reg: {batch['reg'].item():.4f}")
    print(f"  act_ou: {batch['act_ou'].item()}")
    
    print("\n✓ Dataset test passed!")

if __name__ == "__main__":
    test_dataset()
