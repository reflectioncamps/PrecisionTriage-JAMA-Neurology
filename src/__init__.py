"""
Syntropi AI v2: JEPA Trajectory Model

Patient Twin for Alzheimer's Disease trajectory prediction.
"""

from .trajectory_data_loader import (
    TrajectoryDataLoader,
    PatientTrajectory,
    patient_level_split,
    cohort_split
)

from .jepa_trajectory import (
    JEPATrajectoryModel,
    TrajectoryDataset,
    TrajectoryEncoder,
    pretrain_jepa,
    finetune_jepa,
    evaluate_model
)

from .domain_adaptation import (
    DomainAdaptiveJEPA,
    DomainBalancedDataset,
    GradientReversalLayer,
    train_domain_adaptive_jepa,
    evaluate_domain_adaptive
)

__version__ = "2.0.0"
__author__ = "Syntropi AI"
