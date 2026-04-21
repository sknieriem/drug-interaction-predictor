# Drug Feature Enhancement Pipeline

## What We're Adding

### 1. ATC Classification (Anatomical Therapeutic Chemical)
- **16 binary features** for anatomical groups (A-V)
- Example: A=Alimentary, C=Cardiovascular, N=Nervous system
- **Source**: RxNorm API (free)

### 2. Chemical Properties (from PubChem)
- **Molecular Weight** - drug size
- **XLogP** - lipophilicity (fat solubility)
- **TPSA** - polar surface area (absorption)
- **Complexity** - structural complexity
- **H-bond donors/acceptors** - binding properties
- **Rotatable bonds** - flexibility
- **28 features total** (mean, std, min, max for each)

### 3. Interaction Profile
- **Known interactions count** - how many documented interactions
- **Mean interactions** - average per drug in patient's list

### 4. Diversity Metrics
- **Unique drug classes** - therapeutic diversity
- **Unique ATC codes** - classification diversity

## Total New Features: ~50

Combined with 1280-dim embeddings + 3 metadata = **1,333 total features**

## Execution Steps

```bash
# Step 1: Extract drug features (~20-30 min due to API rate limits)
python extract_drug_features.py

# Step 2: Integrate features into patient sequences (~5 min)
python integrate_drug_features.py

# Step 3: Retrain with enhanced features
python train_transformer_holdout.py  # Uses enhanced patient data
python extract_embeddings_holdout.py
python train_lgbm_holdout.py  # Now with 1,333 features
```

## Expected Impact

Based on literature using similar features:

**Current (embeddings only):**
- F1: 0.51
- Precision: 0.37
- AUPR: 0.50

**With drug features:**
- F1: 0.70-0.80 (target)
- Precision: 0.65-0.75
- AUPR: 0.75-0.85

## Why This Works

**Published models achieve F1 ~0.85** because they use:
1. ✅ Chemical structure (we're adding)
2. ✅ Drug targets/classes (we're adding)
3. ✅ Pharmacological properties (we're adding)
4. ❌ Often use easier random splits (we use harder hold-out pairs)

With these features + 1M patients + class imbalance handling, you should match or beat published benchmarks on the **harder hold-out pairs task**.

## Timeline

- Feature extraction: 20-30 min (one-time)
- Integration: 5 min
- Preprocessing (1M patients): 15-20 min
- Training: 15-20 min
- Embeddings: 10-15 min
- LightGBM: 2-3 min

**Total: ~70-90 minutes** for complete enhanced pipeline
