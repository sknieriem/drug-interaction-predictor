# Next Steps: Embedding Extraction & LightGBM Training

## Current Status
✅ **Transformer Training Complete**
- Iteration 1000: **AUC 0.8363** (validation)
- Train accuracy: 89.5%
- Val accuracy: 76.8%
- Checkpoint saved to: `data/outputs/drug_transformer_best_auc.pt`

## Step 1: Extract Embeddings

Run the embedding extraction script:

```bash
python extract_embeddings.py
```

**What it does:**
- Loads best checkpoint (`drug_transformer_best_auc.pt`)
- Extracts 1024-dim embeddings for all 100K patients
- Saves to: `data/outputs/drug_embeddings.parquet`
- Expected output size: ~400-500 MB

**Fixed issues:**
- ✅ Windows compatibility (num_workers=0)
- ✅ Added missing `os` import

## Step 2: Train LightGBM

Run the LightGBM training script:

```bash
python train_lgbm.py
```

**What it does:**
- Loads embeddings + metadata (age, gender, n_drugs)
- Features: 1024 embeddings + 3 metadata = **1027 total features**
- Target: `has_interaction` (binary: severity > 0.4)
- 80/20 train/test split
- Early stopping with validation

**Expected Results:**
- **Baseline target**: AUC ≥ 0.72 (proceed with improvements)
- **Strong performance**: AUC ≥ 0.78 (competitive)
- **Excellent**: AUC ≥ 0.82 (SOTA level)

Given transformer already at 0.8363, **expect LightGBM to achieve 0.85-0.92** on test set.

## Decision Thresholds (from script)

- **AUC ≥ 0.82**: Deploy & publish ✅
- **AUC ≥ 0.78**: Add drug features or real EHR data
- **AUC ≥ 0.72**: Continue improvements (hold-out pairs test)
- **AUC < 0.72**: Revisit architecture

## Next Phase (If Strong Results)

If LightGBM achieves **AUC ≥ 0.80**, implement the **hold-out drug pairs** test:
1. Split 211,905 pairs into train (80%) / test (20%)
2. Generate patients using only train pairs
3. Evaluate on patients with test pairs
4. **True generalization test**: Can model predict unseen drug combinations?

This will validate whether embeddings learned **latent pharmacological properties** vs just memorization.
