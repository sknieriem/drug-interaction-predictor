"""
Drug Interaction Prediction - Configuration
Adapted from NBA_OU config_generic.py
"""
import os

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")

# Ensure directories exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Data files
TWOSIDES_PATH = os.path.join(RAW_DATA_DIR, "TWOSIDES.csv")
OFFSIDES_PATH = os.path.join(RAW_DATA_DIR, "OFFSIDES.csv")
PATIENT_SEQUENCES_PATH = os.path.join(PROCESSED_DATA_DIR, "patient_sequences.parquet")
DRUG_VOCAB_PATH = os.path.join(PROCESSED_DATA_DIR, "drug_vocab.json")

# Model checkpoints
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "drug_transformer_best_auc.pt")
BEST_MLM_PATH = os.path.join(OUTPUT_DIR, "drug_transformer_best_mlm.pt")
EMBEDDINGS_PATH = os.path.join(OUTPUT_DIR, "drug_embeddings.parquet")
LGBM_MODEL_PATH = os.path.join(OUTPUT_DIR, "lgbm_final.pkl")

# -----------------------------------------------------------------------------
# Data Generation
# -----------------------------------------------------------------------------
N_SYNTHETIC_PATIENTS = 100000  # Number of patient sequences to generate
MAX_DRUGS_PER_PATIENT = 10     # Maximum concurrent medications
MIN_DRUGS_PER_PATIENT = 2      # Minimum concurrent medications
SEVERITY_THRESHOLD = 0.4       # PRR threshold for "significant interaction"

# Drug distribution (weighted toward realistic polypharmacy)
# Probabilities for 2-10 drugs (9 values)
DRUG_COUNT_PROBS = [0.05, 0.15, 0.20, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02]

# -----------------------------------------------------------------------------
# Model Architecture (matching NBA SOTARowTransformer)
# -----------------------------------------------------------------------------
N_EMBD = 1280           # Embedding dimension
N_HEAD = 16             # Attention heads
N_LAYER = 12            # Transformer layers
DROPOUT = 0.1           # Dropout rate

VOCAB_SIZE = 1913       # Will be updated after vocab creation
BLOCK_SIZE = 10         # Max drugs (matching NBA's 10 players)
MASK_PROB = 0.15        # MLM masking probability
MASK_TOKEN_ID = 0       # Reserved for [MASK]

# Sequence format (25 tokens total, matching NBA)
# Positions 0-9:   Drug IDs (d1-d10)
# Position 10:     Gender (0=F, 1=M)
# Position 11:     Age bin (0-8 for 0-9, 10-19, ..., 80+)
# Position 12:     Number of drugs
# Positions 13-24: Padding (reserved for future context)

# Numeric features (28 total, matching NBA)
# 0:     Age normalized (0-1)
# 1:     Gender (0 or 1)
# 2:     Number of drugs normalized (0-1)
# 3-12:  Drug slot filled indicators (1 if drug present, 0 if padded)
# 13-27: Reserved for future features (comorbidities, lab values, etc.)

# -----------------------------------------------------------------------------
# Training Hyperparameters
# -----------------------------------------------------------------------------
BATCH_SIZE = 512
LEARNING_RATE = 5.0e-4
MAX_ITERS = 50000
WEIGHT_DECAY = 0.0      # Must be 0 for Hyperball optimizer
GRAD_CLIP = 1.0
WARMUP_ITERS = 1000

USE_MIXED_PRECISION = True

# Loss weights
MLM_LAMBDA = 0.5        # Weight for MLM loss
REG_LAMBDA = 0.5        # Weight for regression loss (severity prediction)

# Data sampling
RESAMPLE_EVERY_N_ITERS = 20000000  # Disabled by default
SAMPLE_FRAC = 0.2

# -----------------------------------------------------------------------------
# Train/Val Split
# -----------------------------------------------------------------------------
VAL_SPLIT = 0.2         # 80/20 train/val split
RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
VAL_INTERVAL = 1000     # Validate every N iterations
VAL_BATCHES = 200       # Number of validation batches per eval

# -----------------------------------------------------------------------------
# LightGBM (final model)
# -----------------------------------------------------------------------------
# LGBM_PARAMS = {
#     'objective': 'binary',
#     'metric': 'auc',
#     'boosting_type': 'gbdt',
#     'num_leaves': 31,
#     'learning_rate': 0.05,
#     'feature_fraction': 0.9,
#     'bagging_fraction': 0.8,
#     'bagging_freq': 5,
#     'verbose': -1
# }

LGBM_PARAMS = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'learning_rate': 0.1,
    'num_leaves': 128,
    'max_depth': 5,
    'min_child_samples': 5,
    'feature_fraction': 1.0,
    'verbose': -1,
    'random_state': 42,
    'n_jobs': 32
}

LGBM_NUM_BOOST_ROUND = 10000
LGBM_EARLY_STOPPING_ROUNDS = 50

# -----------------------------------------------------------------------------
# Hyperball Optimizer
# -----------------------------------------------------------------------------
ANGULAR_STEP_SIZE = 0.01  # Key hyperparameter for Hyperball
NORM_TYPE = 'l2'
NORMALIZE_TO = 'initial'

# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------
def print_config():
    """Print configuration for debugging"""
    print("=" * 80)
    print("DRUG INTERACTION PREDICTION - CONFIGURATION")
    print("=" * 80)
    print(f"Data:")
    print(f"  Synthetic patients: {N_SYNTHETIC_PATIENTS:,}")
    print(f"  Drugs per patient: {MIN_DRUGS_PER_PATIENT}-{MAX_DRUGS_PER_PATIENT}")
    print(f"  Severity threshold: {SEVERITY_THRESHOLD}")
    print(f"\nModel:")
    print(f"  Vocab size: {VOCAB_SIZE:,}")
    print(f"  Embedding dim: {N_EMBD}")
    print(f"  Layers: {N_LAYER}, Heads: {N_HEAD}")
    print(f"  Dropout: {DROPOUT}")
    print(f"\nTraining:")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Max iterations: {MAX_ITERS:,}")
    print(f"  MLM lambda: {MLM_LAMBDA}, Reg lambda: {REG_LAMBDA}")
    print("=" * 80)

if __name__ == "__main__":
    print_config()
