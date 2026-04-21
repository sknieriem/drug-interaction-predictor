# Hold-Out Pairs Test - Quick Start Guide

## What We're Testing

**Baseline**: AUC 0.8673 (patients can share drug pairs)
**Hold-Out**: Test on patients with **unseen drug pair combinations**

## Files Created

1. ✅ `preprocess_holdout.py` - Splits 211,905 pairs before patient generation
2. ✅ `create_holdout_scripts.py` - Generates modified train/extract/lgbm scripts
3. ⏳ Run generator to create:
   - `train_transformer_holdout.py`
   - `extract_embeddings_holdout.py`
   - `train_lgbm_holdout.py`

## Execution Steps

```bash
cd C:\Users\steve\PycharmProjects\DrugInteraction

# Step 1: Generate the modified scripts
python create_holdout_scripts.py

# Step 2: Run preprocessing (splits pairs, generates patients)
python preprocess_holdout.py

# Step 3: Train transformer on train pairs only
python train_transformer_holdout.py

# Step 4: Extract embeddings
python extract_embeddings_holdout.py

# Step 5: Train LightGBM and see results!
python train_lgbm_holdout.py
```

## Expected Timeline

- Preprocessing: ~2 min
- Training: ~10-15 min (1000 iterations)
- Embeddings: ~5 min
- LightGBM: ~1 min
- **Total: ~20-25 minutes**

## Success Criteria

- **AUC ≥ 0.75**: Excellent - TRUE generalization proven! 🎉
- **AUC 0.70-0.75**: Strong generalization
- **AUC 0.65-0.70**: Moderate generalization
- **AUC < 0.65**: Needs improvement

## What This Proves

If we hit ≥0.75 AUC, we've proven the model:
- ✅ Learned latent drug properties (not memorization)
- ✅ Can predict unseen drug combinations
- ✅ Generalizes to novel polypharmacy scenarios
- ✅ Ready for real-world deployment

This is the **real test** that matters!
