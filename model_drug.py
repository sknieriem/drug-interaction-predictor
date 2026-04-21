"""
Drug Interaction Model - SOTARowTransformer
Copied from Train_NBA_OU_MLM_HYPERBALL.py with minimal changes
"""
import torch
import torch.nn as nn
from torch.nn import functional as F
import config_drug as cfg

# -----------------------------------------------------------------------------
# Components (unchanged from NBA)
# -----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(var + self.eps)
        return self.weight * x_normed


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config.n_embd, 4 * config.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class FastCrossAttentionFusion(nn.Module):
    def __init__(self, n_embd, fusion_dim=384, out_dim=96):
        super().__init__()
        self.proj_h = nn.Linear(n_embd, fusion_dim)
        self.q_proj = nn.Linear(28, fusion_dim // 2)  # 28 features
        self.kv_proj = nn.Linear(fusion_dim, fusion_dim)
        self.out = nn.Linear(fusion_dim // 2, out_dim)

    def forward(self, numeric, player_emb):
        Q = self.q_proj(numeric).unsqueeze(1)
        h_proj = self.proj_h(player_emb)
        K, V = self.kv_proj(h_proj).chunk(2, dim=-1)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (K.shape[-1] ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_weights, V)
        return self.out(attn_out.squeeze(1))


# -----------------------------------------------------------------------------
# Main Model
# -----------------------------------------------------------------------------
class SOTARowTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Drug ID embeddings (was: Player ID embeddings)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)

        # Context Embeddings
        self.wte_gender = nn.Embedding(2, config.n_embd)  # Was: homeaway
        self.wte_age = nn.Embedding(9, config.n_embd)     # Was: team_rest (9 age bins)
        self.wte_n_drugs = nn.Embedding(11, config.n_embd)  # Was: games (0-10 drugs)

        # Positional embeddings for 25 positions
        self.wpe = nn.Embedding(25, config.n_embd)

        # Numeric projection: 28 features
        self.numeric_proj = nn.Sequential(
            nn.Linear(28, config.n_embd),
            nn.SiLU(),
            nn.Dropout(config.dropout)
        )

        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layer)
        ])

        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        hidden = config.n_embd * 2
        self.numeric_tower = nn.Sequential(
            nn.Linear(28, hidden),
            nn.SiLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden // 2, config.n_embd // 2),
            nn.SiLU(),
            nn.Dropout(0.3)
        )

        self.cross_attn_fusion = FastCrossAttentionFusion(config.n_embd, fusion_dim=384, out_dim=96)

        self.pool_attn = nn.Sequential(
            nn.Linear(config.n_embd, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        combined_dim = config.n_embd + 96
        self.reg_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(combined_dim, 128),
                nn.SiLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.Dropout(0.4),
                nn.Linear(64, 1)
            ),
            nn.Linear(combined_dim, 1)
        ])

        self.apply(self._init_weights)

        self.reg_loss_fn = WarmupWeightedMAELoss(
            warmup_iters=1000,
            tail_weight=0.5,
            tail_clip=2.0
        )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, numeric_features, drug_features=None, targets=None, reg_targets=None):
        """
        Args:
            idx: [B, 25] categorical tokens
                Positions 0-9: Drug IDs
                Position 10: Gender
                Position 11: Age bin
                Position 12: Number of drugs
                Positions 13-24: Padding
            numeric_features: [B, 28] numeric features
            drug_features: [B, 10, 24] per-drug features (NEW)
            targets: [B, 25] MLM targets (-100 for unmasked)
            reg_targets: [B] regression targets (severity)
        """
        B, T = idx.size()  # T == 25

        # Extract token positions
        idx_drugs = idx[:, :10]
        idx_gender = idx[:, 10]
        idx_age = idx[:, 11]
        idx_n_drugs = idx[:, 12]
        # Positions 13-24 are padding (ignored)

        # Embeddings
        emb_drugs = self.wte(idx_drugs)  # [B, 10, n_embd]
        
        # Concatenate drug features if available
        if drug_features is not None:
            # Project drug features to match embedding dimension
            if not hasattr(self, 'drug_feature_proj'):
                # Lazy initialization (for backward compatibility)
                self.drug_feature_proj = nn.Linear(5, self.config.n_embd).to(emb_drugs.device)  # 5 TWOSIDES features
            
            drug_feat_proj = self.drug_feature_proj(drug_features)  # [B, 10, n_embd]
            emb_drugs = emb_drugs + drug_feat_proj  # Add to embeddings
        
        emb_gender = self.wte_gender(idx_gender).unsqueeze(1)
        emb_age = self.wte_age(idx_age).unsqueeze(1)
        emb_n_drugs = self.wte_n_drugs(idx_n_drugs).unsqueeze(1)

        # Concatenate embeddings (only use positions 0-12, rest are padding)
        tok_emb = torch.cat([
            emb_drugs,      # Positions 0-9
            emb_gender,     # Position 10
            emb_age,        # Position 11
            emb_n_drugs     # Position 12
        ], dim=1)
        
        # Pad to 25 positions
        padding = torch.zeros(B, 12, self.config.n_embd, device=idx.device)
        tok_emb = torch.cat([tok_emb, padding], dim=1)

        pos = torch.arange(0, 25, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)

        numeric_emb = self.numeric_proj(numeric_features).unsqueeze(1).expand(-1, T, -1)

        x = tok_emb + pos_emb + numeric_emb
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)
        loss_mlm = None
        if targets is not None:
            loss_mlm = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)

        attn_weights = F.softmax(self.pool_attn(x).squeeze(-1), dim=1)
        x_pool = (x * attn_weights.unsqueeze(-1)).sum(dim=1)

        numeric_features_tower = self.numeric_tower(numeric_features)
        numeric_cross = self.cross_attn_fusion(numeric_features, x)

        combined = torch.cat([x_pool, numeric_cross], dim=-1)

        reg_preds = [head(combined).squeeze(-1) for head in self.reg_heads]
        reg_pred = torch.stack(reg_preds, dim=-1).mean(dim=-1)

        loss_reg = None
        if reg_targets is not None:
            loss_reg = self.reg_loss_fn(reg_pred, reg_targets)
            return logits, reg_pred, loss_mlm, loss_reg
        
        return logits, reg_pred, loss_mlm, loss_reg


class WarmupWeightedMAELoss(nn.Module):
    def __init__(self, warmup_iters: int = 5000, tail_weight: float = 0.5, tail_clip: float = 2.0):
        super().__init__()
        self.warmup_iters = warmup_iters
        self.tail_weight = tail_weight
        self.tail_clip = tail_clip
        self.register_buffer("step", torch.zeros(1))

    def forward(self, preds, targets):
        preds = preds.view(-1)
        targets = targets.view(-1)
        base_err = torch.abs(preds - targets)
        true_mag = torch.abs(targets)
        warm_scale = torch.clamp(self.step / self.warmup_iters, 0.0, 1.0)
        weights = 1.0 + warm_scale * self.tail_weight * torch.clamp(true_mag, 0.0, self.tail_clip)
        self.step += 1
        return (weights * base_err).mean()
