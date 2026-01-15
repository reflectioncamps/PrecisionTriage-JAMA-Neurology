"""
JEPA Trajectory Model for Syntropi Patient Twin
================================================

Joint-Embedding Predictive Architecture for disease trajectory prediction.

Pretext task: Given patient state at visits 1...t, predict state embedding at visit t+1
This learns:
1. Meaningful patient state representations
2. Disease progression dynamics
3. Individual trajectory patterns

Fine-tuning: Predict rapid cognitive decline from trajectory embedding

Architecture:
- Context Encoder: Encodes observed trajectory (visits 1...t)
- Target Encoder: Encodes future state (EMA of context encoder)
- Predictor: Predicts future embedding from context + time delta
- Risk Head: Predicts decline probability (fine-tuning)

Author: Syntropi AI
Date: January 2026
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import (
    TrajectoryDataLoader, PatientTrajectory,
    patient_level_split, cohort_split
)


class TrajectoryDataset(Dataset):
    """
    Dataset for JEPA trajectory learning.

    Each sample: (context trajectory, target state, time delta, event label)
    """

    def __init__(
        self,
        trajectories: List[PatientTrajectory],
        max_context_len: int = 5,
        mode: str = 'pretrain'  # 'pretrain' or 'finetune'
    ):
        self.trajectories = trajectories
        self.max_context_len = max_context_len
        self.mode = mode

        # Build sample index
        # For pretraining: each (patient, timepoint) where we have future observation
        # For finetuning: each patient (use full trajectory)
        self.samples = []

        if mode == 'pretrain':
            for traj_idx, traj in enumerate(trajectories):
                n_visits = traj.n_visits
                # Need at least 2 visits for context->target prediction
                for t in range(1, n_visits):
                    # Context: visits 0...t-1, Target: visit t
                    self.samples.append((traj_idx, t))
        else:
            # Finetune: one sample per patient
            for traj_idx in range(len(trajectories)):
                self.samples.append((traj_idx, -1))  # -1 means use full trajectory

        # Get dimensions
        if trajectories:
            self.n_raw_features = trajectories[0].visit_features.shape[1]
            self.n_traj_features = len(trajectories[0].trajectory_features)
        else:
            self.n_raw_features = 0
            self.n_traj_features = 0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        traj_idx, target_t = self.samples[idx]
        traj = self.trajectories[traj_idx]

        if self.mode == 'pretrain':
            # Context: visits 0...target_t-1
            context_end = target_t
            context_start = max(0, context_end - self.max_context_len)

            context_features = traj.visit_features[context_start:context_end].copy()
            context_mask = traj.feature_mask[context_start:context_end].copy()
            context_times = traj.visit_times[context_start:context_end].copy()

            # Target: visit target_t
            target_features = traj.visit_features[target_t].copy()
            target_mask = traj.feature_mask[target_t].copy()
            target_time = traj.visit_times[target_t]

            # Time delta (months to years)
            time_delta = (target_time - context_times[-1]) / 12.0 if len(context_times) > 0 else 0

            # Pad context if needed
            actual_len = len(context_features)
            if actual_len < self.max_context_len:
                pad_len = self.max_context_len - actual_len
                context_features = np.vstack([
                    np.zeros((pad_len, self.n_raw_features)),
                    context_features
                ])
                context_mask = np.vstack([
                    np.zeros((pad_len, self.n_raw_features)),
                    context_mask
                ])
                context_times = np.concatenate([
                    np.zeros(pad_len),
                    context_times
                ])

            # Attention mask (1 for real visits, 0 for padding)
            attn_mask = np.zeros(self.max_context_len)
            attn_mask[-actual_len:] = 1.0

        else:
            # Finetune: use full trajectory up to max_context_len
            n_visits = min(traj.n_visits, self.max_context_len)

            context_features = traj.visit_features[:n_visits].copy()
            context_mask = traj.feature_mask[:n_visits].copy()
            context_times = traj.visit_times[:n_visits].copy()

            # Pad if needed
            if n_visits < self.max_context_len:
                pad_len = self.max_context_len - n_visits
                context_features = np.vstack([
                    np.zeros((pad_len, self.n_raw_features)),
                    context_features
                ])
                context_mask = np.vstack([
                    np.zeros((pad_len, self.n_raw_features)),
                    context_mask
                ])
                context_times = np.concatenate([
                    np.zeros(pad_len),
                    context_times
                ])

            attn_mask = np.zeros(self.max_context_len)
            attn_mask[-n_visits:] = 1.0

            # No target for finetuning
            target_features = np.zeros(self.n_raw_features)
            target_mask = np.zeros(self.n_raw_features)
            time_delta = 0

        # Clean NaNs
        context_features = np.nan_to_num(context_features, nan=0.0)
        context_mask = np.nan_to_num(context_mask, nan=0.0)
        context_times = np.nan_to_num(context_times, nan=0.0)
        target_features = np.nan_to_num(target_features, nan=0.0)

        return {
            'context_features': torch.FloatTensor(context_features),
            'context_mask': torch.FloatTensor(context_mask),
            'context_times': torch.FloatTensor(context_times),
            'attn_mask': torch.FloatTensor(attn_mask),
            'target_features': torch.FloatTensor(target_features),
            'target_mask': torch.FloatTensor(target_mask),
            'time_delta': torch.FloatTensor([time_delta]),
            'event': torch.LongTensor([traj.event]),
            'event_time': torch.FloatTensor([traj.event_time / 12.0]),  # years
            'cohort': traj.cohort
        }


class TemporalPositionEncoding(nn.Module):
    """Encode visit times as positional information."""

    def __init__(self, d_model: int):
        super().__init__()
        self.time_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        # times: (batch, seq_len)
        times = times.unsqueeze(-1) / 60.0  # Normalize to ~5 years
        return self.time_proj(times)


class VisitEncoder(nn.Module):
    """Encode a single visit's features."""

    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model)
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Mask missing features
        x = features * mask
        return self.encoder(x)


class TrajectoryEncoder(nn.Module):
    """
    Encode a sequence of visits into a trajectory representation.
    Uses Transformer to capture temporal dependencies.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()

        self.visit_encoder = VisitEncoder(n_features, d_model)
        self.time_encoding = TemporalPositionEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # CLS token for sequence-level representation
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.d_model = d_model

    def forward(
        self,
        features: torch.Tensor,      # (batch, seq_len, n_features)
        mask: torch.Tensor,          # (batch, seq_len, n_features)
        times: torch.Tensor,         # (batch, seq_len)
        attn_mask: torch.Tensor      # (batch, seq_len) - 1 for real, 0 for pad
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            cls_embed: (batch, d_model) - sequence-level representation
            seq_embed: (batch, seq_len, d_model) - per-visit representations
        """
        batch_size, seq_len, _ = features.shape

        # Encode each visit
        visit_embeds = self.visit_encoder(features, mask)  # (batch, seq, d_model)

        # Add temporal encoding
        time_embeds = self.time_encoding(times)
        visit_embeds = visit_embeds + time_embeds

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, visit_embeds], dim=1)  # (batch, 1+seq, d_model)

        # Extend attention mask for CLS token
        cls_mask = torch.ones(batch_size, 1, device=attn_mask.device)
        extended_mask = torch.cat([cls_mask, attn_mask], dim=1)

        # Create key_padding_mask (True = ignore)
        key_padding_mask = (extended_mask == 0)

        # Transformer
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        cls_embed = x[:, 0, :]  # (batch, d_model)
        seq_embed = x[:, 1:, :]  # (batch, seq_len, d_model)

        return cls_embed, seq_embed


class JEPAPredictor(nn.Module):
    """
    Predict future state embedding from context embedding + time delta.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(d_model + 1, d_model),  # +1 for time delta
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(
        self,
        context_embed: torch.Tensor,  # (batch, d_model)
        time_delta: torch.Tensor       # (batch, 1)
    ) -> torch.Tensor:
        x = torch.cat([context_embed, time_delta], dim=-1)
        return self.predictor(x)


class JEPATrajectoryModel(nn.Module):
    """
    Full JEPA model for trajectory prediction.

    Pretraining:
    - Context encoder processes visits 1...t
    - Predictor predicts embedding of visit t+1
    - Target encoder (EMA) encodes actual visit t+1
    - Loss: MSE between predicted and target embeddings

    Fine-tuning:
    - Use context encoder to get trajectory embedding
    - Risk head predicts decline probability
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        ema_decay: float = 0.996
    ):
        super().__init__()

        self.d_model = d_model
        self.ema_decay = ema_decay

        # Context encoder (trained with gradients)
        self.context_encoder = TrajectoryEncoder(n_features, d_model, n_heads, n_layers)

        # Target encoder (EMA of context encoder)
        self.target_encoder = TrajectoryEncoder(n_features, d_model, n_heads, n_layers)

        # Initialize target as copy of context
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(),
                                 self.target_encoder.parameters()):
            p_tgt.data.copy_(p_ctx.data)
            p_tgt.requires_grad = False

        # Predictor
        self.predictor = JEPAPredictor(d_model)

        # Risk prediction head (for fine-tuning)
        self.risk_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(d_model // 2, 1)
        )

        self.n_features = n_features

    @torch.no_grad()
    def update_target_encoder(self):
        """Update target encoder with EMA of context encoder."""
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(),
                                 self.target_encoder.parameters()):
            p_tgt.data = self.ema_decay * p_tgt.data + (1 - self.ema_decay) * p_ctx.data

    def forward_pretrain(
        self,
        context_features: torch.Tensor,
        context_mask: torch.Tensor,
        context_times: torch.Tensor,
        attn_mask: torch.Tensor,
        target_features: torch.Tensor,
        target_mask: torch.Tensor,
        time_delta: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for JEPA pretraining.

        Returns:
            pred_embed: Predicted future state embedding
            target_embed: Actual future state embedding (from target encoder)
        """
        # Encode context trajectory
        context_embed, _ = self.context_encoder(
            context_features, context_mask, context_times, attn_mask
        )

        # Predict future embedding
        pred_embed = self.predictor(context_embed, time_delta)

        # Encode actual future state with target encoder
        # Create single-visit "sequence" for target
        target_features = target_features.unsqueeze(1)  # (batch, 1, n_feat)
        target_mask = target_mask.unsqueeze(1)
        target_times = context_times[:, -1:] + time_delta * 12  # Approximate
        target_attn = torch.ones(target_features.shape[0], 1, device=target_features.device)

        with torch.no_grad():
            target_embed, _ = self.target_encoder(
                target_features, target_mask, target_times, target_attn
            )

        return pred_embed, target_embed

    def forward_finetune(
        self,
        context_features: torch.Tensor,
        context_mask: torch.Tensor,
        context_times: torch.Tensor,
        attn_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for fine-tuning (risk prediction).

        Returns:
            risk_logit: Logit for decline risk
        """
        # Encode trajectory
        traj_embed, _ = self.context_encoder(
            context_features, context_mask, context_times, attn_mask
        )

        # Predict risk
        risk_logit = self.risk_head(traj_embed)
        return risk_logit

    def get_embedding(
        self,
        context_features: torch.Tensor,
        context_mask: torch.Tensor,
        context_times: torch.Tensor,
        attn_mask: torch.Tensor
    ) -> torch.Tensor:
        """Get trajectory embedding for downstream use."""
        traj_embed, _ = self.context_encoder(
            context_features, context_mask, context_times, attn_mask
        )
        return traj_embed


def pretrain_jepa(
    model: JEPATrajectoryModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    device: str = 'cpu'
) -> Dict:
    """JEPA pretraining: predict future state embeddings."""

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for batch in train_loader:
            context_features = batch['context_features'].to(device)
            context_mask = batch['context_mask'].to(device)
            context_times = batch['context_times'].to(device)
            attn_mask = batch['attn_mask'].to(device)
            target_features = batch['target_features'].to(device)
            target_mask = batch['target_mask'].to(device)
            time_delta = batch['time_delta'].to(device)

            optimizer.zero_grad()

            pred_embed, target_embed = model.forward_pretrain(
                context_features, context_mask, context_times, attn_mask,
                target_features, target_mask, time_delta
            )

            # JEPA loss: MSE in embedding space
            loss = F.mse_loss(pred_embed, target_embed.detach())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            model.update_target_encoder()

            train_losses.append(loss.item())

        scheduler.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                context_features = batch['context_features'].to(device)
                context_mask = batch['context_mask'].to(device)
                context_times = batch['context_times'].to(device)
                attn_mask = batch['attn_mask'].to(device)
                target_features = batch['target_features'].to(device)
                target_mask = batch['target_mask'].to(device)
                time_delta = batch['time_delta'].to(device)

                pred_embed, target_embed = model.forward_pretrain(
                    context_features, context_mask, context_times, attn_mask,
                    target_features, target_mask, time_delta
                )
                loss = F.mse_loss(pred_embed, target_embed)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        if (epoch + 1) % 5 == 0:
            print(f"Pretrain Epoch {epoch+1}/{epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}")

    return history


def finetune_jepa(
    model: JEPATrajectoryModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 20,
    lr: float = 1e-4,
    freeze_encoder_epochs: int = 5,
    device: str = 'cpu'
) -> Dict:
    """Fine-tune JEPA for decline risk prediction."""

    model = model.to(device)

    # Initially freeze encoder
    for param in model.context_encoder.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(model.risk_head.parameters(), lr=lr)

    history = {'train_loss': [], 'val_auc': []}
    best_val_auc = 0
    best_state = None

    for epoch in range(epochs):
        # Unfreeze encoder after warmup
        if epoch == freeze_encoder_epochs:
            for param in model.context_encoder.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr * 0.1)
            print(f"  Unfreezing encoder at epoch {epoch+1}")

        model.train()
        train_losses = []

        for batch in train_loader:
            context_features = batch['context_features'].to(device)
            context_mask = batch['context_mask'].to(device)
            context_times = batch['context_times'].to(device)
            attn_mask = batch['attn_mask'].to(device)
            event = batch['event'].float().to(device)

            optimizer.zero_grad()

            logit = model.forward_finetune(
                context_features, context_mask, context_times, attn_mask
            )
            loss = F.binary_cross_entropy_with_logits(logit.squeeze(), event.squeeze())

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        # Validation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                context_features = batch['context_features'].to(device)
                context_mask = batch['context_mask'].to(device)
                context_times = batch['context_times'].to(device)
                attn_mask = batch['attn_mask'].to(device)
                event = batch['event']

                logit = model.forward_finetune(
                    context_features, context_mask, context_times, attn_mask
                )
                prob = torch.sigmoid(logit).cpu().numpy()

                all_preds.extend(prob.flatten())
                all_labels.extend(event.numpy().flatten())

        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5

        train_loss = np.mean(train_losses)
        history['train_loss'].append(train_loss)
        history['val_auc'].append(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"Finetune Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f}, Val AUC: {val_auc:.3f}")

    # Load best model
    if best_state:
        model.load_state_dict(best_state)

    return history


def evaluate_model(
    model: JEPATrajectoryModel,
    test_loader: DataLoader,
    device: str = 'cpu'
) -> Dict:
    """Evaluate on test set."""

    model = model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    all_cohorts = []

    with torch.no_grad():
        for batch in test_loader:
            context_features = batch['context_features'].to(device)
            context_mask = batch['context_mask'].to(device)
            context_times = batch['context_times'].to(device)
            attn_mask = batch['attn_mask'].to(device)
            event = batch['event']
            cohorts = batch['cohort']

            logit = model.forward_finetune(
                context_features, context_mask, context_times, attn_mask
            )
            prob = torch.sigmoid(logit).cpu().numpy()

            all_preds.extend(prob.flatten())
            all_labels.extend(event.numpy().flatten())
            all_cohorts.extend(cohorts)

    from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    results = {
        'auc': roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5,
        'accuracy': accuracy_score(all_labels, (all_preds > 0.5).astype(int)),
        'precision': precision_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0),
        'recall': recall_score(all_labels, (all_preds > 0.5).astype(int), zero_division=0),
        'n_samples': len(all_labels),
        'n_events': sum(all_labels),
        'by_cohort': {}
    }

    # Per-cohort AUC
    for cohort in set(all_cohorts):
        mask = np.array([c == cohort for c in all_cohorts])
        if sum(mask) > 10 and len(set(all_labels[mask])) > 1:
            results['by_cohort'][cohort] = {
                'auc': roc_auc_score(all_labels[mask], all_preds[mask]),
                'n': sum(mask),
                'events': sum(all_labels[mask])
            }

    return results


if __name__ == '__main__':
    print("="*60)
    print("JEPA TRAJECTORY MODEL")
    print("="*60)

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    # Load data
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Split
    train_trajs, val_trajs, test_trajs = patient_level_split(trajectories)

    # Create datasets
    train_pretrain = TrajectoryDataset(train_trajs, max_context_len=5, mode='pretrain')
    val_pretrain = TrajectoryDataset(val_trajs, max_context_len=5, mode='pretrain')

    train_finetune = TrajectoryDataset(train_trajs, max_context_len=5, mode='finetune')
    val_finetune = TrajectoryDataset(val_trajs, max_context_len=5, mode='finetune')
    test_finetune = TrajectoryDataset(test_trajs, max_context_len=5, mode='finetune')

    print(f"\nDatasets:")
    print(f"  Pretrain train: {len(train_pretrain)} samples")
    print(f"  Pretrain val: {len(val_pretrain)} samples")
    print(f"  Finetune train: {len(train_finetune)} patients")
    print(f"  Finetune val: {len(val_finetune)} patients")
    print(f"  Test: {len(test_finetune)} patients")

    n_features = train_pretrain.n_raw_features
    print(f"  Features: {n_features}")

    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")

    model = JEPATrajectoryModel(
        n_features=n_features,
        d_model=128,
        n_heads=4,
        n_layers=3
    )

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Dataloaders
    train_loader_pre = DataLoader(train_pretrain, batch_size=64, shuffle=True)
    val_loader_pre = DataLoader(val_pretrain, batch_size=64, shuffle=False)
    train_loader_ft = DataLoader(train_finetune, batch_size=64, shuffle=True)
    val_loader_ft = DataLoader(val_finetune, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_finetune, batch_size=64, shuffle=False)

    # Pretrain
    print("\n" + "="*60)
    print("PHASE 1: JEPA PRETRAINING")
    print("="*60)
    pretrain_history = pretrain_jepa(model, train_loader_pre, val_loader_pre,
                                      epochs=20, device=device)

    # Finetune
    print("\n" + "="*60)
    print("PHASE 2: FINE-TUNING")
    print("="*60)
    finetune_history = finetune_jepa(model, train_loader_ft, val_loader_ft,
                                      epochs=15, device=device)

    # Evaluate
    print("\n" + "="*60)
    print("PHASE 3: EVALUATION")
    print("="*60)

    test_results = evaluate_model(model, test_loader, device=device)

    print(f"\nTest Results:")
    print(f"  AUC: {test_results['auc']:.3f}")
    print(f"  Accuracy: {test_results['accuracy']:.3f}")
    print(f"  Precision: {test_results['precision']:.3f}")
    print(f"  Recall: {test_results['recall']:.3f}")
    print(f"  N samples: {test_results['n_samples']}")
    print(f"  N events: {test_results['n_events']}")

    if test_results['by_cohort']:
        print(f"\nPer-cohort AUC:")
        for cohort, r in test_results['by_cohort'].items():
            print(f"  {cohort}: {r['auc']:.3f} (n={r['n']}, events={r['events']})")

    print(f"\n{'='*60}")
    print("COMPARISON TO BASELINE")
    print(f"{'='*60}")
    print(f"Cox C-index (baseline):     0.719")
    print(f"Baseline classifier:        0.744")
    print(f"JEPA trajectory (this):     {test_results['auc']:.3f}")
    print(f"Delta vs baseline:          {test_results['auc'] - 0.744:+.3f}")

    # Save
    save_dir = os.path.dirname(os.path.abspath(__file__))
    torch.save(model.state_dict(), os.path.join(save_dir, 'jepa_trajectory_model.pth'))
    print(f"\nModel saved to {save_dir}")
