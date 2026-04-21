# Quick Start: Drug Features + Retraining

## ✅ All Code Updated for 12-Dimensional Hybrid Features

### What Changed
- **12 features per drug**: 5 TWOSIDES stats + 7 chemical properties
- All scripts updated: dataset, model, training, feature extraction

## 🚀 Execute Now (2-5 minutes total)

```bash
cd C:\Users\steve\PycharmProjects\DrugInteraction

# Step 1: Extract features (~2-3 min)
python extract_drug_features_optimized.py

# Step 2: Create feature matrix (~10 sec)
python create_drug_feature_matrix.py

# Step 3: Retrain with features (~15-20 min)
python train_transformer_holdout.py
python extract_embeddings_holdout.py
python train_lgbm_holdout.py
```

## 📊 Features Extracted

### TWOSIDES Statistics (5 features):
1. `total_interactions` - How many documented interactions
2. `high_severity_count` - Count of PRR > 5
3. `mean_prr` - Average risk score
4. `max_prr` - Maximum risk score
5. `unique_conditions` - Number of different side effects

### Chemical Properties (7 features):
6. `molecular_weight` - Drug size
7. `xlogp` - Lipophilicity (fat solubility)
8. `tpsa` - Polar surface area (absorption)
9. `complexity` - Structural complexity
10. `hbond_donor_count` - H-bond donors
11. `hbond_acceptor_count` - H-bond acceptors
12. `rotatable_bond_count` - Molecular flexibility

## 🎯 Expected Results

**Current (1M patients, no features)**:
- AUC: 0.8247
- AP: 0.5188
- F1: ~0.52

**With features (target)**:
- AUC: 0.83-0.85
- AP: 0.70-0.80
- F1: 0.70-0.75

## ⚡ Why This Will Work

1. **TWOSIDES stats** - Model learns which drugs are high-risk
2. **Chemical properties** - Model learns structural similarity
3. **Combined** - Matches published SOTA methods
4. **1M patients** - Sufficient data for generalization

## 📝 Notes

- Feature extraction uses PubChem API (rate-limited to 5 req/sec)
- ~40% of drugs will get chemical properties (others use TWOSIDES only)
- Missing chemical properties filled with 0 (normalized)
- Model backward compatible (works without features for testing)
