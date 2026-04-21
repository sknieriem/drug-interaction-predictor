# 💊 Drug-Drug Interaction Prediction with Transformer Embeddings

Predict polypharmacy risk (drug-drug interaction severity) using transformer embeddings + LightGBM, adapted from a proven sports analytics transformer architecture to the healthcare domain.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![Healthcare](https://img.shields.io/badge/Domain-Healthcare_ML-purple)

## 🎯 Problem

Polypharmacy — patients taking multiple drugs simultaneously — creates risk of adverse drug-drug interactions (DDIs). This system predicts interaction severity from the TWOSIDES clinical dataset, targeting clinical decision support.

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────────┐    ┌─────────────────┐
│  TWOSIDES Data  │───▶│  Patient Sequence     │───▶│  Transformer    │
│                 │    │  Generation           │    │  Pre-Training   │
│ • Drug pairs    │    │                       │    │                 │
│ • Side effects  │    │ • 100K synthetic      │    │ • MLM objective │
│ • Severity      │    │   patient records     │    │ • 1024-dim      │
└─────────────────┘    │ • 10 drug slots       │    │ • 12 layers     │
                       └──────────────────────┘    │ • 16 heads      │
                                                    └────────┬────────┘
                       ┌──────────────────────┐              │
                       │  LightGBM Classifier │◀─── Drug Embeddings
                       │                      │
                       │ • Final prediction   │
                       │ • ROC-AUC > 0.75     │
                       │ • Feature importance  │
                       └──────────────────────┘
```

## 🔬 Domain Adaptation

This system adapts a proven sports analytics transformer (originally built for NBA player prediction) to the drug interaction domain:

| Sports Domain | Drug Domain |
|---------------|-------------|
| 10 Players per lineup | 10 Drug slots per patient |
| Home/Away indicator | Gender (binary) |
| Team rest days | Age bin (0-8) |
| Games played (experience) | Number of concurrent drugs |
| Vegas line → predicted margin | Interaction severity score |
| Over/Under outcome | Has significant interaction (binary) |

**Key Insight:** The same attention mechanism that learns player-player interactions in basketball lineups can learn drug-drug interactions in medication regimens.

## 📊 Benchmarks (TWOSIDES Dataset)

| Approach | ROC-AUC | Notes |
|----------|---------|-------|
| Graph Neural Networks | 0.85-0.92 | Current SOTA |
| **This System (Target)** | **0.75-0.82** | **Transformer + LGBM** |
| Traditional ML (RF, XGBoost) | 0.70-0.78 | Baseline |
| Simple embeddings | 0.65-0.75 | Minimum viable |

## 📁 Project Structure

```
drug-interaction-predictor/
├── config_drug.py                  # Configuration
├── download_data.py                # TWOSIDES dataset acquisition
├── preprocess.py                   # Patient sequence generation
├── drug_dataset.py                 # PyTorch dataset class
├── model_drug.py                   # SOTARowTransformer (adapted)
├── train_transformer.py            # MLM + regression training
├── extract_embeddings.py           # Drug embedding extraction
├── train_lgbm.py                   # Final LightGBM classifier
├── extract_drug_features.py        # Molecular feature extraction
└── data/
    ├── raw/                        # TWOSIDES.csv
    ├── processed/                  # Patient sequences
    └── outputs/                    # Models and embeddings
```

## 🚀 Quick Start

```bash
pip install torch pandas numpy scikit-learn lightgbm pyarrow tqdm

# 1. Download TWOSIDES data
python download_data.py

# 2. Generate patient sequences
python preprocess.py

# 3. Train transformer (2-3 hours on GPU)
python train_transformer.py

# 4. Extract drug embeddings
python extract_embeddings.py

# 5. Train final classifier
python train_lgbm.py
```

## 🛠️ Technologies
Python, PyTorch, LightGBM, scikit-learn, Pandas, TWOSIDES clinical dataset

## 📝 License
MIT License

## 👤 Author
**Steve Knieriem** — Independent ML Engineer
[LinkedIn](https://www.linkedin.com/in/steve-knieriem-03b80476/)
