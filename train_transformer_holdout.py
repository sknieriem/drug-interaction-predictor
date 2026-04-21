"""
Train Drug Interaction Transformer
Adapted from Train_NBA_OU_MLM_HYPERBALL.py
"""
import math
import time
import os
import pandas as pd
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.optim.optimizer import Optimizer
from typing import Optional, Callable
from sklearn.model_selection import train_test_split

import config_drug as cfg

# Hold-out paths
HOLDOUT_SEQUENCES_PATH = cfg.PATIENT_SEQUENCES_PATH.replace(".parquet", "_holdout.parquet")
HOLDOUT_CHECKPOINT_PATH = cfg.CHECKPOINT_PATH.replace(".pt", "_holdout.pt")
HOLDOUT_CHECKPOINT_BEST_AUC = cfg.CHECKPOINT_PATH.replace(".pt", "_holdout_best_auc.pt")

from drug_dataset import DrugInteractionDataset
from model_drug import SOTARowTransformer

# -----------------------------------------------------------------------------
# Hyperball Optimizer (copied from NBA script)
# -----------------------------------------------------------------------------
class Hyperball(Optimizer):
    """
    Hyperball optimizer wrapper - implements angular gradient updates.
    """
    def __init__(
            self,
            base_optimizer: Optimizer,
            angular_step_size: float = 0.01,
            norm_type: str = 'l2',
            normalize_to: str = 'initial',
            fixed_norm_value: float = 1.0
    ):
        for group in base_optimizer.param_groups:
            if group.get('weight_decay', 0) != 0:
                print("WARNING: Hyperball expects base optimizer to have weight_decay=0")

        self.base_optimizer = base_optimizer
        self.angular_step_size = angular_step_size
        self.norm_type = norm_type
        self.normalize_to = normalize_to
        self.fixed_norm_value = fixed_norm_value

        if normalize_to == 'initial':
            self.initial_norms = {}
            for group_idx, group in enumerate(base_optimizer.param_groups):
                for param_idx, param in enumerate(group['params']):
                    if param.requires_grad:
                        key = (group_idx, param_idx)
                        with torch.no_grad():
                            if norm_type == 'l2':
                                self.initial_norms[key] = param.data.norm(2).item()
                            elif norm_type == 'inf':
                                self.initial_norms[key] = param.data.abs().max().item()

        self.param_groups = base_optimizer.param_groups
        self.state = base_optimizer.state

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = self.base_optimizer.step(closure)

        for group_idx, group in enumerate(self.base_optimizer.param_groups):
            for param_idx, param in enumerate(group['params']):
                if param.requires_grad and param.grad is not None:
                    key = (group_idx, param_idx)

                    if self.norm_type == 'l2':
                        current_norm = param.data.norm(2)
                    elif self.norm_type == 'inf':
                        current_norm = param.data.abs().max()
                    else:
                        raise ValueError(f"Unknown norm_type: {self.norm_type}")

                    if self.normalize_to == 'initial':
                        target_norm = self.initial_norms.get(key, 1.0)
                    elif self.normalize_to == 'fixed':
                        target_norm = self.fixed_norm_value
                    else:
                        raise ValueError(f"Unknown normalize_to: {self.normalize_to}")

                    if current_norm > 1e-8:
                        new_norm = current_norm * (1 - self.angular_step_size) + target_norm * self.angular_step_size
                        param.data.mul_(new_norm / current_norm)

        return loss

    def zero_grad(self, set_to_none: bool = True):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        state = {
            'base_optimizer': self.base_optimizer.state_dict(),
            'angular_step_size': self.angular_step_size,
            'norm_type': self.norm_type,
            'normalize_to': self.normalize_to,
            'fixed_norm_value': self.fixed_norm_value,
        }
        if hasattr(self, 'initial_norms'):
            state['initial_norms'] = self.initial_norms
        return state

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict['base_optimizer'])
        self.angular_step_size = state_dict['angular_step_size']
        self.norm_type = state_dict['norm_type']
        self.normalize_to = state_dict['normalize_to']
        self.fixed_norm_value = state_dict['fixed_norm_value']
        if 'initial_norms' in state_dict:
            self.initial_norms = state_dict['initial_norms']


# -----------------------------------------------------------------------------
# Learning Rate Schedule
# -----------------------------------------------------------------------------
def get_lr(it, max_iters, learning_rate, warmup_iters):
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > max_iters:
        return learning_rate * 0.1
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return learning_rate * 0.1 + coeff * (learning_rate * 0.9)


# -----------------------------------------------------------------------------
# Training Loop
# -----------------------------------------------------------------------------
def train():
    print("=" * 80)
    print("DRUG INTERACTION TRANSFORMER TRAINING - HOLD-OUT PAIRS TEST")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load patient sequences
    print(f"\nLoading patient sequences from {HOLDOUT_SEQUENCES_PATH}...")
    patient_df = pd.read_parquet(HOLDOUT_SEQUENCES_PATH)
    print(f"  Loaded {len(patient_df):,} patients")
    print(f"  Interaction rate: {patient_df['has_interaction'].mean():.2%}")
    
    # Train/val split using 'split' column
    train_df = patient_df[patient_df['split'] == 'train'].copy()
    val_df = patient_df[patient_df['split'] == 'test'].copy()
    print(f"  Train: {len(train_df):,} | Val: {len(val_df):,}")
    
    # Create datasets
    train_dataset = DrugInteractionDataset(train_df, sample_frac=cfg.SAMPLE_FRAC)
    val_dataset = DrugInteractionDataset(val_df, sample_frac=1.0)
    
    # Data loaders (num_workers=0 on Windows to avoid pickle errors)
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 4
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0)
    )
    
    # Create model
    print(f"\nInitializing model...")
    print(f"  Vocab size: {cfg.VOCAB_SIZE:,}")
    print(f"  Embedding dim: {cfg.N_EMBD}")
    print(f"  Layers: {cfg.N_LAYER}, Heads: {cfg.N_HEAD}")
    
    # Create config object for model
    class ModelConfig:
        vocab_size = cfg.VOCAB_SIZE
        n_embd = cfg.N_EMBD
        n_head = cfg.N_HEAD
        n_layer = cfg.N_LAYER
        dropout = cfg.DROPOUT
    
    model_config = ModelConfig()
    model = SOTARowTransformer(model_config).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    # Create optimizer
    try:
        base_opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.LEARNING_RATE,
            weight_decay=0.0,  # Must be 0 for Hyperball
            fused=True
        )
        print("  Using fused AdamW")
    except:
        base_opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.LEARNING_RATE,
            weight_decay=0.0
        )
        print("  Using standard AdamW")
    
    optimizer = Hyperball(
        base_opt,
        angular_step_size=cfg.ANGULAR_STEP_SIZE,
        norm_type=cfg.NORM_TYPE,
        normalize_to=cfg.NORMALIZE_TO
    )
    print(f"  ✓ Hyperball applied (angular_step_size={cfg.ANGULAR_STEP_SIZE})")
    
    scaler = GradScaler() if cfg.USE_MIXED_PRECISION else None
    
    # Load checkpoint if exists
    best_val_loss = float('inf')
    best_val_auc = 0.0
    iter_num = 0
    
    if os.path.exists(HOLDOUT_CHECKPOINT_PATH):
        print(f"\nLoading checkpoint from {HOLDOUT_CHECKPOINT_PATH}...")
        ckpt = torch.load(HOLDOUT_CHECKPOINT_PATH, map_location=device, weights_only=False)
        
        # Pre-initialize drug_feature_proj layer so load_state_dict works
        # It has 5 input features (TWOSIDES) and projects to n_embd
        model.drug_feature_proj = torch.nn.Linear(5, cfg.N_EMBD).to(device)
        
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        iter_num = ckpt.get('iter_num', 0)
        best_val_loss = ckpt.get('best_loss', float('inf'))
        best_val_auc = ckpt.get('best_auc', 0.0)
        print(f"  Resumed from iteration {iter_num}")
    
    # Training loop
    print("\n" + "=" * 80)
    print("STARTING TRAINING")
    print("=" * 80)
    
    model.train()
    t0 = time.time()
    train_iter = iter(train_loader)
    
    while iter_num < cfg.MAX_ITERS:
        # Get batch
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        
        x = batch['x'].to(device, non_blocking=True)
        numeric = batch['numeric'].to(device, non_blocking=True)
        drug_features = batch['drug_features'].to(device, non_blocking=True)  # NEW
        mlm_targets = batch['mlm_targets'].to(device, non_blocking=True)
        reg_targets = batch['reg'].to(device, non_blocking=True)
        act_ou_batch = batch['act_ou'].to(device, non_blocking=True)
        
        # Forward pass
        with autocast(enabled=cfg.USE_MIXED_PRECISION):
            _, reg_pred, l_mlm, l_reg = model(x, numeric, drug_features=drug_features, targets=mlm_targets, reg_targets=reg_targets)
            loss = cfg.MLM_LAMBDA * l_mlm + cfg.REG_LAMBDA * l_reg
            
            with torch.no_grad():
                pred_interaction = (reg_pred > cfg.SEVERITY_THRESHOLD).long()
                train_acc = (pred_interaction == act_ou_batch).float().mean().item()
        
        # Backward pass
        if cfg.USE_MIXED_PRECISION:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()
        
        # Update learning rate
        current_lr = get_lr(iter_num, cfg.MAX_ITERS, cfg.LEARNING_RATE, cfg.WARMUP_ITERS)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
        
        optimizer.zero_grad(set_to_none=True)
        
        # Logging
        if iter_num % 100 == 0:
            t1 = time.time()
            dt = (t1 - t0) * 1000 / 100
            print(f"[{iter_num:6d}] Loss: {loss.item():.4f} (MLM: {l_mlm.item():.4f} Reg: {l_reg.item():.4f}) "
                  f"Acc: {train_acc:.4f} | {dt:.0f}ms | lr: {current_lr:.2e}")
            t0 = t1
        
        # Validation
        if iter_num % cfg.VAL_INTERVAL == 0 and iter_num > 0:
            model.eval()
            v_reg_s, v_mlm_s, v_n = 0, 0, 0
            v_correct, v_total = 0, 0
            all_preds, all_targets = [], []
            
            with torch.no_grad():
                for i, vb in enumerate(val_loader):
                    if i >= cfg.VAL_BATCHES:
                        break
                    
                    vx = vb['x'].to(device, non_blocking=True)
                    vn = vb['numeric'].to(device, non_blocking=True)
                    vdf = vb['drug_features'].to(device, non_blocking=True)  # NEW
                    vr = vb['reg'].to(device, non_blocking=True)
                    vm = vb['mlm_targets'].to(device, non_blocking=True)
                    v_act_ou = vb['act_ou'].to(device, non_blocking=True)
                    
                    _, vl_reg_pred, vl_mlm, vl_reg = model(vx, vn, drug_features=vdf, targets=vm, reg_targets=vr)
                    
                    v_reg_s += vl_reg.item()
                    v_mlm_s += vl_mlm.item()
                    v_n += 1
                    
                    pred_interaction = (vl_reg_pred > cfg.SEVERITY_THRESHOLD).long()
                    v_correct += (pred_interaction == v_act_ou).sum().item()
                    v_total += v_act_ou.numel()
                    
                    # Collect for AUC
                    all_preds.extend(vl_reg_pred.cpu().numpy())
                    all_targets.extend(v_act_ou.cpu().numpy())
            
            avg_reg = v_reg_s / v_n
            avg_mlm = v_mlm_s / v_n
            val_loss = cfg.MLM_LAMBDA * avg_mlm + cfg.REG_LAMBDA * avg_reg
            val_acc = v_correct / v_total if v_total > 0 else 0.0
            
            # Calculate AUC
            from sklearn.metrics import roc_auc_score
            try:
                val_auc = roc_auc_score(all_targets, all_preds)
            except:
                val_auc = 0.0
            
            print(f"\n--- VAL: Loss={val_loss:.4f} (MLM={avg_mlm:.4f} Reg={avg_reg:.4f}) "
                  f"Acc={val_acc:.4f} AUC={val_auc:.4f} ---\n")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print("  ★ BEST LOSS")
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'iter_num': iter_num,
                    'best_loss': best_val_loss,
                    'best_auc': best_val_auc,
                    'vocab_size': cfg.VOCAB_SIZE
                }, HOLDOUT_CHECKPOINT_PATH)
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                print(f"  ★ BEST AUC: {val_auc:.4f}")
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'iter_num': iter_num,
                    'best_loss': best_val_loss,
                    'best_auc': best_val_auc,
                    'vocab_size': cfg.VOCAB_SIZE
                }, HOLDOUT_CHECKPOINT_BEST_AUC)
            
            model.train()
        
        iter_num += 1
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation AUC: {best_val_auc:.4f}")

if __name__ == "__main__":
    train()
