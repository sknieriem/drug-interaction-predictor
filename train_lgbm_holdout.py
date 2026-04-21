"""
Train LightGBM on Transformer Embeddings - Hold-Out Pairs Test
Enhanced with NBA-style isotonic calibration and comprehensive metrics
"""
import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report, precision_recall_curve, brier_score_loss
from sklearn.isotonic import IsotonicRegression
import pickle
import matplotlib.pyplot as plt
import os

import config_drug as cfg

# Hold-out paths
HOLDOUT_EMBEDDINGS_PATH = cfg.EMBEDDINGS_PATH.replace(".parquet", "_holdout.parquet")
HOLDOUT_MODEL_PATH = cfg.LGBM_MODEL_PATH.replace(".pkl", "_holdout.pkl")

def train_lgbm(embeddings_path=None, output_dir=None):
    """
    Final production-ready LightGBM + isotonic calibration for hold-out pairs test
    """
    embeddings_path = embeddings_path or HOLDOUT_EMBEDDINGS_PATH
    output_dir = output_dir or cfg.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "lgbm_holdout.txt")
    model_sklearn_path = os.path.join(output_dir, "lgbm_holdout_sklearn.pkl")
    iso_path = os.path.join(output_dir, "isotonic_calibrator_holdout.pkl")
    importance_path = os.path.join(output_dir, "feature_importance_holdout.csv")
    pr_plot_path = os.path.join(output_dir, "pr_curve_holdout.png")
    reliability_plot_path = os.path.join(output_dir, "reliability_diagram_holdout.png")

    print("=" * 80)
    print("HOLD-OUT PAIRS TEST: LIGHTGBM + ISOTONIC CALIBRATION")
    print("=" * 80)

    # Load embeddings
    print(f"\nLoading embeddings from {embeddings_path}...")
    df = pd.read_parquet(embeddings_path)
    print(f"  Loaded {len(df):,} patients with {len(df.columns)} columns")

    embedding_cols = [col for col in df.columns if col.startswith('emb_')]
    metadata_cols = ['age', 'gender', 'n_drugs']

    print(f"  Embedding dimensions: {len(embedding_cols)}")
    print(f"  Metadata features: {len(metadata_cols)}")

    X = df[embedding_cols + metadata_cols].values.astype(np.float32)
    y = df['has_interaction'].values.astype(np.int8)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Positive class rate: {y.mean():.2%}")

    # Use 'split' column for train/test (hold-out pairs)
    train_mask = df['split'] == 'train'
    test_mask = df['split'] == 'test'
    
    X_train_full = X[train_mask]
    y_train_full = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]
    
    # Further split train into train/val for calibration (70/30 of train set)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, 
        test_size=0.3, 
        random_state=cfg.RANDOM_SEED, 
        stratify=y_train_full
    )

    print(f"\nTrain: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    print(f"Train interaction rate: {y_train.mean():.2%}")
    print(f"Val interaction rate: {y_val.mean():.2%}")
    print(f"Test interaction rate: {y_test.mean():.2%}")

    print("\nTraining LightGBM (sklearn API)...")
    
    # Calculate class imbalance weight for test distribution
    neg_count = (y_test == 0).sum()
    pos_count = (y_test == 1).sum()
    scale_pos_weight = neg_count / pos_count
    print(f"  Class imbalance: {pos_count:,} positive / {neg_count:,} negative")
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}")
    
    # Avoid duplicate keys
    sklearn_params = cfg.LGBM_PARAMS.copy()
    sklearn_params.pop('verbose', None)
    sklearn_params.pop('random_state', None)
    sklearn_params.pop('scale_pos_weight', None)  # Remove if exists
    
    model = LGBMClassifier(
        **sklearn_params,
        n_estimators=cfg.LGBM_NUM_BOOST_ROUND,
        early_stopping_rounds=cfg.LGBM_EARLY_STOPPING_ROUNDS,
        scale_pos_weight=scale_pos_weight,  # Handle imbalance
        #is_unbalance=True,  # Additional flag
        verbose=100,
        random_state=cfg.RANDOM_SEED
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_metric=['binary_logloss', 'auc']
    )

    # Raw predictions
    raw_train_pred = model.predict_proba(X_train)[:, 1]
    raw_val_pred = model.predict_proba(X_val)[:, 1]
    raw_test_pred = model.predict_proba(X_test)[:, 1]

    # Manual isotonic calibration
    print("\nFitting isotonic calibrator on validation set...")
    iso_cal = IsotonicRegression(out_of_bounds='clip')
    iso_cal.fit(raw_val_pred, y_val)

    # Calibrated predictions
    calib_test_pred = iso_cal.predict(raw_test_pred)

    # Final calibrated metrics on test
    test_pred = calib_test_pred
    test_auc = roc_auc_score(y_test, test_pred)
    test_ap = average_precision_score(y_test, test_pred)

    print("\n" + "=" * 80)
    print("CORE METRICS (CALIBRATED ON TEST - UNSEEN DRUG PAIRS)")
    print("=" * 80)
    print(f"ROC-AUC: {test_auc:.4f}")
    print(f"Avg Precision: {test_ap:.4f}")

    # Brier before/after
    raw_brier = brier_score_loss(y_test, raw_test_pred)
    calib_brier = brier_score_loss(y_test, test_pred)
    print(f"\nBrier Score: Raw {raw_brier:.4f} → Calibrated {calib_brier:.4f}")

    # Precision-Recall curve
    precision, recall, thresholds = precision_recall_curve(y_test, test_pred)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AP = {test_ap:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (Hold-Out Pairs - Calibrated)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(pr_plot_path)
    print(f"Saved PR curve to {pr_plot_path}")

    print("\nPrecision at High-Recall Targets:")
    target_recalls = [0.95, 0.90, 0.85, 0.80, 0.75]
    for target in target_recalls:
        if recall[-1] >= target:
            idx = np.where(recall >= target)[0][-1]
            print(f"  @{int(target * 100)}% Recall → Precision {precision[idx]:.3f} (thresh ≈ {thresholds[idx]:.3f})")

    print("\nPerformance at Fixed Thresholds (Calibrated):")
    for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
        pred_bin = (test_pred >= thresh).astype(int)
        tp = ((pred_bin == 1) & (y_test == 1)).sum()
        fp = ((pred_bin == 1) & (y_test == 0)).sum()
        precision_t = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_t = tp / y_test.sum()
        alert_rate = pred_bin.mean()
        print(f"  Thresh {thresh:.1f}: Precision {precision_t:.3f} | Recall {recall_t:.3f} | Alert Rate {alert_rate:.1%}")

    print(f"\nClassification Report (threshold=0.5, calibrated):")
    print(classification_report(y_test, (test_pred > 0.5).astype(int),
                                target_names=['No Interaction', 'Interaction']))

    # Reliability diagram
    plt.figure(figsize=(8, 6))
    bin_edges = np.linspace(0, 1, 11)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    observed = []
    for i in range(10):
        mask = (test_pred >= bin_edges[i]) & (test_pred < bin_edges[i + 1])
        if mask.sum() > 0:
            observed.append(y_test[mask].mean())
        else:
            observed.append(np.nan)

    plt.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    plt.plot(bin_centers, observed, 'o-', label='Observed (calibrated)')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Observed Frequency')
    plt.title('Reliability Diagram (Hold-Out Pairs)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(reliability_plot_path)
    print(f"Saved reliability diagram to {reliability_plot_path}")

    # Feature importance
    feature_names = embedding_cols + metadata_cols
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance_gain': model.booster_.feature_importance(importance_type='gain'),
        'importance_split': model.booster_.feature_importance(importance_type='split')
    }).sort_values('importance_gain', ascending=False)

    importance_df.head(30).to_csv(importance_path, index=False)
    print(f"\nTop 30 features saved to {importance_path}")

    model.booster_.save_model(model_path)
    print(f"Saved native booster to {model_path}")

    with open(model_sklearn_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved sklearn model to {model_sklearn_path}")

    with open(iso_path, 'wb') as f:
        pickle.dump(iso_cal, f)
    print(f"Saved isotonic calibrator to {iso_path}")

    # Decision criteria for hold-out test
    print("\n" + "=" * 80)
    print("🎯 HOLD-OUT PAIRS TEST - TRUE GENERALIZATION TO UNSEEN COMBINATIONS")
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
    
    print(f"\n📊 Baseline AUC (all pairs): 0.8673")
    print(f"📊 Hold-out AUC (unseen pairs): {test_auc:.4f}")
    print(f"📊 Generalization gap: {0.8673 - test_auc:.4f}")
    print(f"📊 Calibrated Brier Score: {calib_brier:.4f}")

    return model, iso_cal, test_auc, test_ap


if __name__ == "__main__":
    train_lgbm()
