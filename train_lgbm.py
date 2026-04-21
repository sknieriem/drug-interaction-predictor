"""
Train LightGBM on Transformer Embeddings
Final production model for deployment
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
import pickle

import config_drug as cfg

def train_lgbm(embeddings_path=None, output_path=None):
    """
    Train LightGBM classifier on transformer embeddings

    Args:
        embeddings_path: Path to embeddings parquet
        output_path: Path to save trained model
    """
    embeddings_path = embeddings_path or cfg.EMBEDDINGS_PATH
    output_path = output_path or cfg.LGBM_MODEL_PATH

    print("=" * 80)
    print("TRAINING LIGHTGBM ON EMBEDDINGS")
    print("=" * 80)

    # Load embeddings
    print(f"\nLoading embeddings from {embeddings_path}...")
    df = pd.read_parquet(embeddings_path)
    print(f"  Loaded {len(df):,} patients with {len(df.columns)} columns")

    # Separate features and targets
    embedding_cols = [col for col in df.columns if col.startswith('emb_')]
    metadata_cols = ['age', 'gender', 'n_drugs']

    print(f"  Embedding dimensions: {len(embedding_cols)}")
    print(f"  Metadata features: {len(metadata_cols)}")

    # Feature matrix: embeddings + metadata
    X = df[embedding_cols + metadata_cols].values
    y = df['has_interaction'].values

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Positive class rate: {y.mean():.2%}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=cfg.RANDOM_SEED,
        stratify=y
    )

    print(f"\nTrain: {len(X_train):,} | Test: {len(X_test):,}")

    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    # Train model
    print("\nTraining LightGBM...")
    print(f"Parameters: {cfg.LGBM_PARAMS}")

    model = lgb.train(
        cfg.LGBM_PARAMS,
        train_data,
        num_boost_round=cfg.LGBM_NUM_BOOST_ROUND,
        valid_sets=[train_data, test_data],
        valid_names=['train', 'test'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=cfg.LGBM_EARLY_STOPPING_ROUNDS),
            lgb.log_evaluation(period=100)
        ]
    )

    # Evaluate
    print("\n" + "=" * 80)
    print("EVALUATION")
    print("=" * 80)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Metrics
    train_auc = roc_auc_score(y_train, y_pred_train)
    test_auc = roc_auc_score(y_test, y_pred_test)

    train_ap = average_precision_score(y_train, y_pred_train)
    test_ap = average_precision_score(y_test, y_pred_test)

    print(f"\nROC-AUC:")
    print(f"  Train: {train_auc:.4f}")
    print(f"  Test:  {test_auc:.4f}")

    print(f"\nAverage Precision:")
    print(f"  Train: {train_ap:.4f}")
    print(f"  Test:  {test_ap:.4f}")

    # Classification report (at 0.5 threshold)
    y_pred_binary = (y_pred_test > 0.5).astype(int)
    print(f"\nClassification Report (threshold=0.5):")
    print(classification_report(y_test, y_pred_binary, target_names=['No Interaction', 'Interaction']))

    # Feature importance
    print("\nTop 20 Most Important Features:")
    feature_names = embedding_cols + metadata_cols
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)

    print(importance_df.head(20).to_string(index=False))

    # Save model
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nSaved model to {output_path}")

    # Save feature importance
    importance_path = output_path.replace('.pkl', '_feature_importance.csv')
    importance_df.to_csv(importance_path, index=False)
    print(f"Saved feature importance to {importance_path}")

    # Decision criteria
    print("\n" + "=" * 80)
    print("DECISION CRITERIA")
    print("=" * 80)

    if test_auc >= 0.82:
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
        print("      - Trying different architectures")

    return model, test_auc

if __name__ == "__main__":
    train_lgbm()

