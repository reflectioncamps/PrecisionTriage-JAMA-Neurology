"""
Domain Adaptation for Cross-Cohort Generalization
==================================================

Addresses the cross-cohort generalization gap:
- ADNI: 0.781 AUC
- OASIS3: 0.800 AUC
- A4: 0.626 AUC (much lower!)

Problem: A4 has different patient population and missing biomarkers.

Solution: Domain Adversarial Training (DANN)
- Add domain classifier that tries to predict cohort
- Train encoder to fool domain classifier (gradient reversal)
- Forces encoder to learn cohort-invariant features

Additional techniques:
1. Feature alignment: Align feature distributions across cohorts
2. Missing feature imputation: Learn to impute missing biomarkers
3. Balanced sampling: Ensure each batch has samples from all cohorts

Author: Syntropi AI
Date: January 2026
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import List, Tuple, Dict
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import (
    TrajectoryDataLoader, PatientTrajectory,
    patient_level_split, cohort_split
)
from jepa_trajectory import (
    TrajectoryDataset, TrajectoryEncoder, JEPAPredictor
)


class GradientReversalFunction(torch.autograd.Function):
    """
    Gradient Reversal Layer for domain adversarial training.
    Forward: identity
    Backward: negate gradients
    """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


class DomainAdaptiveJEPA(nn.Module):
    """
    JEPA with Domain Adversarial Training.

    Components:
    1. Trajectory Encoder (shared)
    2. Risk Predictor (task head)
    3. Domain Classifier (adversarial head with gradient reversal)
    4. Feature Reconstructor (auxiliary task for missing features)
    """

    def __init__(
        self,
        n_features: int,
        n_cohorts: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        domain_lambda: float = 0.1
    ):
        super().__init__()

        self.n_features = n_features
        self.n_cohorts = n_cohorts
        self.d_model = d_model
        self.domain_lambda = domain_lambda

        # Shared encoder
        self.encoder = TrajectoryEncoder(n_features, d_model, n_heads, n_layers)

        # Task head: risk prediction
        self.risk_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, 1)
        )

        # Domain classifier with gradient reversal
        self.gradient_reversal = GradientReversalLayer(domain_lambda)
        self.domain_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, n_cohorts)
        )

        # Feature reconstructor (predict masked features)
        self.feature_reconstructor = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_features)
        )

    def forward(
        self,
        context_features: torch.Tensor,
        context_mask: torch.Tensor,
        context_times: torch.Tensor,
        attn_mask: torch.Tensor,
        return_domain: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns:
            risk_logit: Risk prediction
            domain_logit: Cohort prediction (for adversarial training)
            embed: Trajectory embedding
        """
        # Encode trajectory
        embed, _ = self.encoder(context_features, context_mask, context_times, attn_mask)

        # Task prediction
        risk_logit = self.risk_head(embed)

        # Domain prediction (with gradient reversal)
        if return_domain:
            reversed_embed = self.gradient_reversal(embed)
            domain_logit = self.domain_classifier(reversed_embed)
        else:
            domain_logit = None

        return risk_logit, domain_logit, embed

    def reconstruct_features(
        self,
        embed: torch.Tensor,
        original_features: torch.Tensor,
        feature_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Reconstruct masked features from embedding.
        Loss computed only on actually missing features.
        """
        reconstructed = self.feature_reconstructor(embed)

        # Compute reconstruction loss only on missing features
        # feature_mask: 1 where available, 0 where missing
        missing_mask = 1 - feature_mask[:, 0, :]  # Use first timepoint mask

        if missing_mask.sum() == 0:
            return torch.tensor(0.0, device=embed.device)

        # MSE on missing features
        target = original_features[:, 0, :]  # First timepoint
        loss = F.mse_loss(
            reconstructed * missing_mask,
            target * missing_mask,
            reduction='sum'
        ) / (missing_mask.sum() + 1e-8)

        return loss


class DomainBalancedDataset(Dataset):
    """
    Dataset with cohort information for domain adaptation.
    """

    COHORT_TO_IDX = {'ADNI': 0, 'OASIS3': 1, 'A4': 2}

    def __init__(
        self,
        trajectories: List[PatientTrajectory],
        max_context_len: int = 5
    ):
        self.trajectories = trajectories
        self.max_context_len = max_context_len

        # Count per cohort
        self.cohort_counts = {}
        for t in trajectories:
            self.cohort_counts[t.cohort] = self.cohort_counts.get(t.cohort, 0) + 1

        # Get feature dimensions
        if trajectories:
            self.n_features = trajectories[0].visit_features.shape[1]
        else:
            self.n_features = 0

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]

        # Use all available visits as context
        n_visits = min(traj.n_visits, self.max_context_len)

        context_features = np.zeros((self.max_context_len, self.n_features))
        context_mask = np.zeros((self.max_context_len, self.n_features))
        context_times = np.zeros(self.max_context_len)
        attn_mask = np.zeros(self.max_context_len)

        # Fill in available visits
        for i in range(n_visits):
            context_features[i] = traj.visit_features[i]
            context_mask[i] = traj.feature_mask[i]
            context_times[i] = traj.visit_times[i]
            attn_mask[i] = 1.0

        # Clean NaNs
        context_features = np.nan_to_num(context_features, nan=0.0)

        cohort_idx = self.COHORT_TO_IDX.get(traj.cohort, 0)

        return {
            'context_features': torch.FloatTensor(context_features),
            'context_mask': torch.FloatTensor(context_mask),
            'context_times': torch.FloatTensor(context_times),
            'attn_mask': torch.FloatTensor(attn_mask),
            'event': torch.LongTensor([traj.event]),
            'cohort': traj.cohort,
            'cohort_idx': torch.LongTensor([cohort_idx])
        }

    def get_balanced_sampler(self) -> WeightedRandomSampler:
        """Create sampler that balances cohorts."""
        weights = []
        total = len(self.trajectories)

        for traj in self.trajectories:
            count = self.cohort_counts[traj.cohort]
            # Inverse frequency weighting
            weight = total / (len(self.cohort_counts) * count)
            weights.append(weight)

        return WeightedRandomSampler(weights, len(weights), replacement=True)


def train_domain_adaptive_jepa(
    model: DomainAdaptiveJEPA,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    domain_weight: float = 0.1,
    recon_weight: float = 0.01,
    device: str = 'cpu'
) -> Dict:
    """
    Train JEPA with domain adaptation.

    Loss = task_loss + domain_weight * domain_loss + recon_weight * recon_loss

    domain_loss: Cross-entropy for cohort classification
    The gradient reversal makes encoder learn to CONFUSE domain classifier.
    """

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    history = {
        'train_loss': [], 'val_auc': [],
        'domain_acc': [], 'task_loss': [], 'domain_loss': []
    }
    best_val_auc = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_losses = []
        task_losses = []
        domain_losses = []
        domain_correct = 0
        domain_total = 0

        for batch in train_loader:
            context_features = batch['context_features'].to(device)
            context_mask = batch['context_mask'].to(device)
            context_times = batch['context_times'].to(device)
            attn_mask = batch['attn_mask'].to(device)
            event = batch['event'].float().to(device)
            cohort_idx = batch['cohort_idx'].to(device)

            optimizer.zero_grad()

            # Forward pass
            risk_logit, domain_logit, embed = model(
                context_features, context_mask, context_times, attn_mask
            )

            # Task loss
            task_loss = F.binary_cross_entropy_with_logits(
                risk_logit.squeeze(), event.squeeze()
            )

            # Domain loss (adversarial)
            domain_loss = F.cross_entropy(
                domain_logit, cohort_idx.squeeze()
            )

            # Reconstruction loss
            recon_loss = model.reconstruct_features(
                embed, context_features, context_mask
            )

            # Total loss
            loss = task_loss + domain_weight * domain_loss + recon_weight * recon_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses.append(loss.item())
            task_losses.append(task_loss.item())
            domain_losses.append(domain_loss.item())

            # Domain accuracy
            domain_pred = domain_logit.argmax(dim=1)
            domain_correct += (domain_pred == cohort_idx.squeeze()).sum().item()
            domain_total += len(cohort_idx)

        scheduler.step()

        # Validation
        model.eval()
        all_preds, all_labels = [], []
        all_cohorts = []

        with torch.no_grad():
            for batch in val_loader:
                context_features = batch['context_features'].to(device)
                context_mask = batch['context_mask'].to(device)
                context_times = batch['context_times'].to(device)
                attn_mask = batch['attn_mask'].to(device)
                event = batch['event']
                cohorts = batch['cohort']

                risk_logit, _, _ = model(
                    context_features, context_mask, context_times, attn_mask,
                    return_domain=False
                )
                prob = torch.sigmoid(risk_logit).cpu().numpy()

                all_preds.extend(prob.flatten())
                all_labels.extend(event.numpy().flatten())
                all_cohorts.extend(cohorts)

        val_auc = roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5
        domain_acc = domain_correct / domain_total if domain_total > 0 else 0

        history['train_loss'].append(np.mean(train_losses))
        history['val_auc'].append(val_auc)
        history['domain_acc'].append(domain_acc)
        history['task_loss'].append(np.mean(task_losses))
        history['domain_loss'].append(np.mean(domain_losses))

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Task Loss: {np.mean(task_losses):.4f}, "
                  f"Domain Acc: {domain_acc:.2f}, Val AUC: {val_auc:.3f}")

    # Load best model
    if best_state:
        model.load_state_dict(best_state)

    return history


def evaluate_domain_adaptive(
    model: DomainAdaptiveJEPA,
    test_loader: DataLoader,
    device: str = 'cpu'
) -> Dict:
    """Evaluate domain-adaptive model."""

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

            risk_logit, _, _ = model(
                context_features, context_mask, context_times, attn_mask,
                return_domain=False
            )
            prob = torch.sigmoid(risk_logit).cpu().numpy()

            all_preds.extend(prob.flatten())
            all_labels.extend(event.numpy().flatten())
            all_cohorts.extend(cohorts)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    results = {
        'auc': roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5,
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
    print("DOMAIN ADAPTIVE JEPA")
    print("="*60)

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    # Load data
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Patient-level split
    train_trajs, val_trajs, test_trajs = patient_level_split(trajectories)

    # Create datasets
    train_ds = DomainBalancedDataset(train_trajs, max_context_len=5)
    val_ds = DomainBalancedDataset(val_trajs, max_context_len=5)
    test_ds = DomainBalancedDataset(test_trajs, max_context_len=5)

    print(f"\nDatasets:")
    print(f"  Train: {len(train_ds)} patients")
    print(f"  Val: {len(val_ds)} patients")
    print(f"  Test: {len(test_ds)} patients")
    print(f"  Features: {train_ds.n_features}")

    print(f"\nCohort distribution (train):")
    for cohort, count in train_ds.cohort_counts.items():
        print(f"  {cohort}: {count}")

    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")

    model = DomainAdaptiveJEPA(
        n_features=train_ds.n_features,
        n_cohorts=3,
        d_model=128,
        n_heads=4,
        n_layers=3,
        domain_lambda=0.3  # Strength of domain reversal
    )

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Create dataloaders with balanced sampling
    train_sampler = train_ds.get_balanced_sampler()
    train_loader = DataLoader(train_ds, batch_size=64, sampler=train_sampler)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # Train
    print("\n" + "="*60)
    print("TRAINING WITH DOMAIN ADAPTATION")
    print("="*60)

    history = train_domain_adaptive_jepa(
        model, train_loader, val_loader,
        epochs=30,
        lr=1e-3,
        domain_weight=0.1,
        recon_weight=0.01,
        device=device
    )

    # Evaluate
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)

    results = evaluate_domain_adaptive(model, test_loader, device=device)

    print(f"\nTest Results:")
    print(f"  AUC: {results['auc']:.3f}")
    print(f"  N samples: {results['n_samples']}")
    print(f"  N events: {results['n_events']}")

    if results['by_cohort']:
        print(f"\nPer-cohort AUC:")
        for cohort, r in sorted(results['by_cohort'].items()):
            print(f"  {cohort}: {r['auc']:.3f} (n={r['n']}, events={r['events']})")

    # Comparison
    print("\n" + "="*60)
    print("COMPARISON TO BASELINE")
    print("="*60)
    print(f"""
Model               | Overall | ADNI  | OASIS3 | A4
--------------------|---------|-------|--------|------
Baseline (no DANN)  | 0.745   | 0.781 | 0.800  | 0.626
Domain Adaptive     | {results['auc']:.3f}   | """, end="")

    for cohort in ['ADNI', 'OASIS3', 'A4']:
        if cohort in results['by_cohort']:
            print(f"{results['by_cohort'][cohort]['auc']:.3f}  | ", end="")
        else:
            print("N/A   | ", end="")
    print()

    # Domain classifier accuracy
    final_domain_acc = history['domain_acc'][-1]
    print(f"\nDomain classifier accuracy: {final_domain_acc:.2f}")
    print(f"  (Lower is better - means encoder learned cohort-invariant features)")
    print(f"  Random baseline: 0.33")

    # Save model
    save_dir = os.path.dirname(os.path.abspath(__file__))
    torch.save(model.state_dict(), os.path.join(save_dir, 'domain_adaptive_jepa.pth'))
    print(f"\nModel saved to {save_dir}")
