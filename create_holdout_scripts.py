"""
Create Hold-Out Pairs Test Scripts
Generates modified versions of train, extract, and lgbm scripts
"""
import os
import shutil

# Paths
base_dir = r"C:\Users\steve\PycharmProjects\DrugInteraction"

# 1. Copy and modify train_transformer.py
print("Creating train_transformer_holdout.py...")
with open(os.path.join(base_dir, "train_transformer.py"), 'r', encoding='utf-8') as f:
    content = f.read()

# Modifications for holdout version
content = content.replace(
    'print("DRUG INTERACTION TRANSFORMER TRAINING")',
    'print("DRUG INTERACTION TRANSFORMER TRAINING - HOLD-OUT PAIRS TEST")'
)

# Add path definitions at the top of the file (after imports)
import_section_end = content.find('import config_drug as cfg')
if import_section_end != -1:
    import_section_end = content.find('\n', import_section_end) + 1
    path_defs = '''
# Hold-out paths
HOLDOUT_SEQUENCES_PATH = cfg.PATIENT_SEQUENCES_PATH.replace(".parquet", "_holdout.parquet")
HOLDOUT_CHECKPOINT_PATH = cfg.CHECKPOINT_PATH.replace(".pt", "_holdout.pt")
HOLDOUT_CHECKPOINT_BEST_AUC = cfg.CHECKPOINT_PATH.replace(".pt", "_holdout_best_auc.pt")

'''
    content = content[:import_section_end] + path_defs + content[import_section_end:]

# Replace path references
content = content.replace(
    'print(f"\\nLoading patient sequences from {cfg.PATIENT_SEQUENCES_PATH}...")',
    'print(f"\\nLoading patient sequences from {HOLDOUT_SEQUENCES_PATH}...")'
)
content = content.replace(
    'patient_df = pd.read_parquet(cfg.PATIENT_SEQUENCES_PATH)',
    'patient_df = pd.read_parquet(HOLDOUT_SEQUENCES_PATH)'
)
content = content.replace(
    """# Train/val split
    train_df, val_df = train_test_split(
        patient_df,
        test_size=cfg.VAL_SPLIT,
        random_state=cfg.RANDOM_SEED,
        stratify=patient_df['has_interaction']
    )""",
    """# Train/val split using 'split' column
    train_df = patient_df[patient_df['split'] == 'train'].copy()
    val_df = patient_df[patient_df['split'] == 'test'].copy()"""
)
content = content.replace(
    'if os.path.exists(cfg.CHECKPOINT_PATH):',
    'if os.path.exists(HOLDOUT_CHECKPOINT_PATH):'
)
content = content.replace(
    'print(f"\\nLoading checkpoint from {cfg.CHECKPOINT_PATH}...")',
    'print(f"\\nLoading checkpoint from {HOLDOUT_CHECKPOINT_PATH}...")'
)
content = content.replace(
    'ckpt = torch.load(cfg.CHECKPOINT_PATH,',
    'ckpt = torch.load(HOLDOUT_CHECKPOINT_PATH,'
)
content = content.replace(
    '}, cfg.CHECKPOINT_PATH)',
    '}, HOLDOUT_CHECKPOINT_PATH)'
)
content = content.replace(
    "}, cfg.CHECKPOINT_PATH.replace('.pt', '_best_auc.pt'))",
    '}, HOLDOUT_CHECKPOINT_BEST_AUC)'
)

with open(os.path.join(base_dir, "train_transformer_holdout.py"), 'w', encoding='utf-8') as f:
    f.write(content)
print("✓ Created train_transformer_holdout.py")

# 2. Copy and modify extract_embeddings.py
print("\nCreating extract_embeddings_holdout.py...")
with open(os.path.join(base_dir, "extract_embeddings.py"), 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace(
    'print("EXTRACTING EMBEDDINGS")',
    'print("EXTRACTING EMBEDDINGS - HOLD-OUT PAIRS TEST")'
)

# Add path definitions
import_section_end = content.find('import config_drug as cfg')
if import_section_end != -1:
    import_section_end = content.find('\n', import_section_end) + 1
    path_defs = '''
# Hold-out paths
HOLDOUT_SEQUENCES_PATH = cfg.PATIENT_SEQUENCES_PATH.replace(".parquet", "_holdout.parquet")
HOLDOUT_CHECKPOINT_PATH = cfg.CHECKPOINT_PATH.replace(".pt", "_holdout_best_auc.pt")
HOLDOUT_EMBEDDINGS_PATH = cfg.EMBEDDINGS_PATH.replace(".parquet", "_holdout.parquet")

'''
    content = content[:import_section_end] + path_defs + content[import_section_end:]

# Replace path references
content = content.replace(
    'print(f"\\nLoading patient sequences from {cfg.PATIENT_SEQUENCES_PATH}...")',
    'print(f"\\nLoading patient sequences from {HOLDOUT_SEQUENCES_PATH}...")'
)
content = content.replace(
    'patient_df = pd.read_parquet(cfg.PATIENT_SEQUENCES_PATH)',
    'patient_df = pd.read_parquet(HOLDOUT_SEQUENCES_PATH)'
)
content = content.replace(
    'checkpoint_path = checkpoint_path or cfg.CHECKPOINT_PATH',
    'checkpoint_path = checkpoint_path or HOLDOUT_CHECKPOINT_PATH'
)
content = content.replace(
    'output_path = output_path or cfg.EMBEDDINGS_PATH',
    'output_path = output_path or HOLDOUT_EMBEDDINGS_PATH'
)
content = content.replace(
    'print(f"\\nLoading model from {checkpoint_path}...")',
    'print(f"\\nLoading model from {checkpoint_path}...")'  # Keep as is, uses variable
)
content = content.replace(
    'print(f"\\nSaved embeddings to {output_path}")',
    'print(f"\\nSaved embeddings to {output_path}")'  # Keep as is, uses variable
)

with open(os.path.join(base_dir, "extract_embeddings_holdout.py"), 'w', encoding='utf-8') as f:
    f.write(content)
print("✓ Created extract_embeddings_holdout.py")

# 3. Copy and modify train_lgbm.py
print("\nCreating train_lgbm_holdout.py...")
with open(os.path.join(base_dir, "train_lgbm.py"), 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace(
    'print("TRAINING LIGHTGBM ON EMBEDDINGS")',
    'print("TRAINING LIGHTGBM ON EMBEDDINGS - HOLD-OUT PAIRS TEST")'
)

# Add path definitions
import_section_end = content.find('import config_drug as cfg')
if import_section_end != -1:
    import_section_end = content.find('\n', import_section_end) + 1
    path_defs = '''
# Hold-out paths
HOLDOUT_EMBEDDINGS_PATH = cfg.EMBEDDINGS_PATH.replace(".parquet", "_holdout.parquet")
HOLDOUT_MODEL_PATH = cfg.LGBM_MODEL_PATH.replace(".pkl", "_holdout.pkl")

'''
    content = content[:import_section_end] + path_defs + content[import_section_end:]

# Replace path references
content = content.replace(
    'embeddings_path = embeddings_path or cfg.EMBEDDINGS_PATH',
    'embeddings_path = embeddings_path or HOLDOUT_EMBEDDINGS_PATH'
)
content = content.replace(
    'output_path = output_path or cfg.LGBM_MODEL_PATH',
    'output_path = output_path or HOLDOUT_MODEL_PATH'
)
content = content.replace(
    'print(f"\\nLoading embeddings from {embeddings_path}...")',
    'print(f"\\nLoading embeddings from {embeddings_path}...")'  # Keep as is, uses variable
)
content = content.replace(
    """# Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=cfg.RANDOM_SEED,
        stratify=y
    )""",
    """# Train/test split using 'split' column
    train_mask = df['split'] == 'train'
    test_mask = df['split'] == 'test'
    
    X_train = X[train_mask]
    X_test = X[test_mask]
    y_train = y[train_mask]
    y_test = y[test_mask]"""
)
# Update decision criteria for holdout test
content = content.replace(
    """if test_auc >= 0.82:
        print("✅ EXCELLENT: AUC ≥ 0.82 - Approaching SOTA!")
        print("   → Proceed with deployment and publication")
    elif test_auc >= 0.78:
        print("✅ STRONG: AUC ≥ 0.78 - Competitive with traditional ML")
        print("   → Consider adding drug features or real EHR data")
    elif test_auc >= 0.72:
        print("✅ PROMISING: AUC ≥ 0.72 - Clear signal detected")
        print("   → Continue pipeline improvements:")
        print("      - Add drug properties (ATC codes, targets)")
        print("      - Use real patient sequences (MIMIC-IV)")
        print("      - Hyperparameter tuning")
    else:
        print("⚠️  WEAK: AUC < 0.72 - Limited predictive power")
        print("   → Consider:")
        print("      - Checking data quality")
        print("      - Adding more features")
        print("      - Trying different architectures")""",
    """print("\\n🎯 HOLD-OUT PAIRS TEST - TRUE GENERALIZATION TO UNSEEN COMBINATIONS")
    print("=" * 80)
    if test_auc >= 0.75:
        print("✅ EXCELLENT: AUC ≥ 0.75 - TRUE GENERALIZATION PROVEN!")
        print("   → Model learned latent pharmacological properties")
        print("   → Can predict unseen drug combinations")
        print("   → Ready for deployment and publication")
    elif test_auc >= 0.70:
        print("✅ STRONG: AUC ≥ 0.70 - Good generalization")
        print("   → Model shows clear compositional learning")
        print("   → Consider Optuna tuning to push to 0.75+")
    elif test_auc >= 0.65:
        print("✅ PROMISING: AUC ≥ 0.65 - Moderate generalization")
        print("   → Model has learned some drug properties")
        print("   → Add drug features (ATC codes, targets, mechanisms)")
    else:
        print("⚠️  WEAK: AUC < 0.65 - Limited generalization")
        print("   → Model struggles with unseen combinations")
        print("   → Consider: drug chemical features, larger model, more data")
    
    print(f"\\n📊 Baseline AUC (all pairs): 0.8673")
    print(f"📊 Hold-out AUC (unseen pairs): {test_auc:.4f}")
    print(f"📊 Generalization gap: {0.8673 - test_auc:.4f}")"""
)

with open(os.path.join(base_dir, "train_lgbm_holdout.py"), 'w', encoding='utf-8') as f:
    f.write(content)
print("✓ Created train_lgbm_holdout.py")

print("\n" + "=" * 80)
print("ALL HOLD-OUT SCRIPTS CREATED!")
print("=" * 80)
print("\nNext steps:")
print("1. python preprocess_holdout.py")
print("2. python train_transformer_holdout.py")
print("3. python extract_embeddings_holdout.py")
print("4. python train_lgbm_holdout.py")
