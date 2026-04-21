"""
Extract Embeddings from Trained Transformer
"""
import os
# Fix OpenMP conflict on Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

import config_drug as cfg

# Hold-out paths
HOLDOUT_SEQUENCES_PATH = cfg.PATIENT_SEQUENCES_PATH.replace(".parquet", "_holdout.parquet")
HOLDOUT_CHECKPOINT_PATH = cfg.CHECKPOINT_PATH.replace(".pt", "_holdout_best_auc.pt")
HOLDOUT_EMBEDDINGS_PATH = cfg.EMBEDDINGS_PATH.replace(".parquet", "_holdout.parquet")

from drug_dataset import DrugInteractionDataset
from model_drug import SOTARowTransformer

def extract_embeddings(checkpoint_path=None, output_path=None):
    """
    Extract pooled transformer embeddings for all patients
    
    Args:
        checkpoint_path: Path to trained model checkpoint
        output_path: Path to save embeddings parquet
    """
    checkpoint_path = checkpoint_path or HOLDOUT_CHECKPOINT_PATH
    output_path = output_path or HOLDOUT_EMBEDDINGS_PATH
    
    print("=" * 80)
    print("EXTRACTING EMBEDDINGS - HOLD-OUT PAIRS TEST")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load patient data
    print(f"\nLoading patient sequences from {HOLDOUT_SEQUENCES_PATH}...")
    patient_df = pd.read_parquet(HOLDOUT_SEQUENCES_PATH)
    print(f"  Loaded {len(patient_df):,} patients")
    
    # Create dataset (no sampling)
    dataset = DrugInteractionDataset(patient_df, sample_frac=1.0)
    
    # Windows compatibility: num_workers=0
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 4
    
    loader = DataLoader(
        dataset,
        batch_size=2048,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    class ModelConfig:
        vocab_size = ckpt.get('vocab_size', cfg.VOCAB_SIZE)
        n_embd = cfg.N_EMBD
        n_head = cfg.N_HEAD
        n_layer = cfg.N_LAYER
        dropout = cfg.DROPOUT
    
    model_config = ModelConfig()
    model = SOTARowTransformer(model_config).to(device)
    
    # Pre-initialize drug_feature_proj layer so load_state_dict works
    # It has 5 input features (TWOSIDES) and projects to n_embd
    model.drug_feature_proj = torch.nn.Linear(5, cfg.N_EMBD).to(device)
    
    model.load_state_dict(ckpt['model'])
    model.eval()
    
    print(f"  Model loaded (vocab_size={model_config.vocab_size})")
    
    # Extract embeddings
    print("\nExtracting embeddings...")
    all_embeddings = []
    all_patient_ids = []
    all_severities = []
    all_interactions = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Processing batches"):
            x = batch['x'].to(device)
            numeric = batch['numeric'].to(device)
            drug_features = batch['drug_features'].to(device)  # NEW: Get drug features
            
            # Forward pass to get pooled embedding
            # We need to modify the model forward to return x_pool
            # For now, we'll do a full forward pass and extract from internals
            
            # Run through transformer blocks
            B, T = x.size()
            
            # Get embeddings (same as model forward)
            idx_drugs = x[:, :10]
            idx_gender = x[:, 10]
            idx_age = x[:, 11]
            idx_n_drugs = x[:, 12]
            
            emb_drugs = model.wte(idx_drugs)
            
            # Add drug features
            drug_feat_proj = model.drug_feature_proj(drug_features)
            emb_drugs = emb_drugs + drug_feat_proj
            
            emb_gender = model.wte_gender(idx_gender).unsqueeze(1)
            emb_age = model.wte_age(idx_age).unsqueeze(1)
            emb_n_drugs = model.wte_n_drugs(idx_n_drugs).unsqueeze(1)
            
            tok_emb = torch.cat([emb_drugs, emb_gender, emb_age, emb_n_drugs], dim=1)
            padding = torch.zeros(B, 12, model.config.n_embd, device=x.device)
            tok_emb = torch.cat([tok_emb, padding], dim=1)
            
            pos = torch.arange(0, 25, dtype=torch.long, device=x.device)
            pos_emb = model.wpe(pos)
            
            numeric_emb = model.numeric_proj(numeric).unsqueeze(1).expand(-1, T, -1)
            
            h = tok_emb + pos_emb + numeric_emb
            h = model.drop(h)
            
            for block in model.blocks:
                h = block(h)
            h = model.ln_f(h)
            
            # Pool with attention
            attn_weights = torch.nn.functional.softmax(model.pool_attn(h).squeeze(-1), dim=1)
            x_pool = (h * attn_weights.unsqueeze(-1)).sum(dim=1)
            
            # Store embeddings
            all_embeddings.append(x_pool.cpu().numpy())
            all_severities.extend(batch['reg'].numpy())
            all_interactions.extend(batch['act_ou'].numpy())
    
    # Concatenate all embeddings
    embeddings = np.vstack(all_embeddings)
    print(f"\nExtracted embeddings shape: {embeddings.shape}")
    
    # Create output DataFrame efficiently with pd.concat
    # Convert embeddings to DataFrame
    emb_df = pd.DataFrame(
        embeddings,
        columns=[f'emb_{i}' for i in range(embeddings.shape[1])]
    )
    
    # Concatenate with original patient data
    output_df = pd.concat([patient_df.reset_index(drop=True), emb_df], axis=1)
    
    # Save
    output_df.to_parquet(output_path, index=False, engine='pyarrow')
    print(f"\nSaved embeddings to {output_path}")
    print(f"  Columns: {len(output_df.columns)} ({embeddings.shape[1]} embedding dims + metadata)")
    print(f"  File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    
    print("\n" + "=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"\nNext step: python train_lgbm.py")

if __name__ == "__main__":
    import os
    extract_embeddings()
