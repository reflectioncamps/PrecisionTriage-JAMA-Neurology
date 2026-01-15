"""
Trajectory Data Loader for Syntropi Patient Twin
=================================================

Loads longitudinal patient data and constructs trajectory features:
- Baseline values
- Rates of change (slopes)
- Acceleration patterns
- Time since baseline

For survival prediction (time-to-rapid-decline).

Key principles:
1. Patient-level splits (no leakage)
2. Cognitive scores define OUTCOME only, not used as input features
3. All available biomarkers/imaging as input
4. Proper temporal alignment

Author: Syntropi AI
Date: January 2026
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


@dataclass
class PatientTrajectory:
    """
    Complete patient trajectory for survival prediction.

    The Patient Twin: accumulates all visits and extracts trajectory features.
    """
    patient_id: str
    cohort: str

    # Raw longitudinal data
    visit_times: np.ndarray          # months from baseline
    visit_features: np.ndarray       # (n_visits, n_raw_features)
    feature_mask: np.ndarray         # (n_visits, n_raw_features) availability

    # Extracted trajectory features (computed from visits)
    trajectory_features: np.ndarray  # (n_trajectory_features,) - slopes, baselines, etc.
    trajectory_feature_names: List[str]

    # Outcome (survival)
    event: int                       # 1 if rapid decline occurred
    event_time: float                # months to event (or censoring)

    # Metadata
    n_visits: int
    follow_up_months: float
    baseline_cognitive: float        # For reference only


class TrajectoryDataLoader:
    """
    Load and process longitudinal data into trajectory features.

    Raw features (at each visit):
    - Demographics: age, sex, education, APOE4
    - MRI: hippocampus, entorhinal, ventricles, whole brain, etc.
    - Biomarkers: CSF Abeta/tau/ptau, plasma ptau/NfL/GFAP (when available)

    Trajectory features (extracted):
    - Baseline values for each raw feature
    - Rate of change (slope) for each raw feature
    - Variance/stability for each raw feature
    - Time span of observation
    - Number of visits
    """

    # Raw input features (NO cognitive - those define outcome)
    RAW_FEATURES = [
        # Demographics (static)
        'age', 'sex', 'education', 'apoe4',
        # MRI volumes (longitudinal)
        'Hippocampus_norm', 'Entorhinal_norm', 'Ventricles_norm',
        'WholeBrain_norm', 'MidTemp_norm', 'Fusiform_norm',
        # CSF biomarkers (ADNI only, usually baseline)
        'CSF_ABETA', 'CSF_TAU', 'CSF_PTAU',
        # Plasma biomarkers (when available)
        'PLASMA_PTAU181', 'PLASMA_NFL', 'PLASMA_GFAP',
        # Derived
        'TAU_ABETA_RATIO',
        # Next-gen blood biomarkers (FNIHBC - C2N Precivity)
        'PERCENT_PTAU217',     # %p-tau217 ratio (pTau217 / npTau217)
        'PLASMA_PTAU217',      # Absolute pTau217 concentration
        'PLASMA_ABETA_RATIO'   # Plasma Abeta42/Abeta40 ratio
    ]

    # Features that can have meaningful slopes (longitudinal)
    LONGITUDINAL_FEATURES = [
        'Hippocampus_norm', 'Entorhinal_norm', 'Ventricles_norm',
        'WholeBrain_norm', 'MidTemp_norm', 'Fusiform_norm'
    ]

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.adni_dir = os.path.join(base_dir, 'syntropi-ai-ADNI')
        self.oasis_dir = os.path.join(base_dir, 'syntropi-ai-OASIS3', 'OASIS3_data_files', 'scans')
        self.a4_dir = os.path.join(base_dir, 'syntropi-ai-A4', 'Clinical')

        self.raw_feature_names = self.RAW_FEATURES
        self.n_raw_features = len(self.RAW_FEATURES)

    def load_fnihbc(self) -> pd.DataFrame:
        """
        Load FNIHBC blood biomarker data with %p-tau217.

        FNIHBC contains C2N Precivity assay results:
        - pTau217_ratio: %p-tau217 (our key biomarker)
        - pTau217: absolute pTau217 concentration
        - Abeta_ratio: plasma Abeta42/Abeta40 ratio

        Data is in long format (one row per test per visit).
        Returns wide format (one row per patient per visit).
        """
        fnihbc_path = os.path.join(self.adni_dir, 'All_Subjects_FNIHBC_BLOOD_BIOMARKER_TRAJECTORIES_10Jan2026.csv')

        if not os.path.exists(fnihbc_path):
            print("  FNIHBC data not found - skipping %p-tau217")
            return pd.DataFrame()

        print("Loading FNIHBC blood biomarkers (%p-tau217)...")
        fnihbc = pd.read_csv(fnihbc_path)

        # Pivot from long to wide format
        # Keep only C2N Precivity tests (most relevant for %p-tau217)
        fnihbc = fnihbc[fnihbc['ASSAYPLATFORM'] == 'Precivity'].copy()

        # Create unique visit identifier
        fnihbc['visit_key'] = fnihbc['RID'].astype(str) + '_' + fnihbc['VISCODE2'].astype(str)

        # Pivot biomarkers to columns
        biomarker_map = {
            'pTau217_ratio': 'PERCENT_PTAU217',    # %p-tau217 (key marker)
            'pTau217': 'PLASMA_PTAU217',           # Absolute concentration
            'Abeta_ratio': 'PLASMA_ABETA_RATIO'    # Plasma Abeta42/40
        }

        pivoted = fnihbc.pivot_table(
            index=['RID', 'VISCODE2', 'EXAMDATE'],
            columns='TESTNAME',
            values='TESTVALUE',
            aggfunc='first'
        ).reset_index()

        # Rename columns
        for old_name, new_name in biomarker_map.items():
            if old_name in pivoted.columns:
                pivoted[new_name] = pd.to_numeric(pivoted[old_name], errors='coerce')

        # Parse visit months from VISCODE2
        pivoted['months'] = pivoted['VISCODE2'].apply(self._parse_viscode)

        print(f"  {pivoted['RID'].nunique()} patients, {len(pivoted)} samples with %p-tau217")

        # Show %p-tau217 statistics
        if 'PERCENT_PTAU217' in pivoted.columns:
            ptau_vals = pivoted['PERCENT_PTAU217'].dropna()
            print(f"  %p-tau217 range: {ptau_vals.min():.2f}% - {ptau_vals.max():.2f}%")
            print(f"  %p-tau217 median: {ptau_vals.median():.2f}%")

        return pivoted

    def load_adni(self) -> pd.DataFrame:
        """Load ADNI longitudinal data."""
        print("Loading ADNI...")

        merge = pd.read_csv(
            os.path.join(self.adni_dir, 'ADNIMERGE2025.csv'),
            low_memory=False
        )

        # Convert numeric
        numeric_cols = ['CDRSB', 'MMSE', 'ADAS13', 'Hippocampus', 'Entorhinal',
                        'Ventricles', 'ICV', 'WholeBrain', 'MidTemp', 'Fusiform',
                        'AGE', 'PTEDUCAT']
        for col in numeric_cols:
            if col in merge.columns:
                merge[col] = pd.to_numeric(merge[col], errors='coerce')

        # Parse visit months
        merge['months'] = merge['VISCODE'].apply(self._parse_viscode)

        # Normalize volumes by ICV
        for col in ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain', 'MidTemp', 'Fusiform']:
            if col in merge.columns and 'ICV' in merge.columns:
                merge[f'{col}_norm'] = merge[col] / merge['ICV'] * 1000

        # Demographics
        merge['sex'] = (merge['PTGENDER'] == 'Male').astype(float)
        merge['apoe4'] = merge['APOE4'].fillna(0).astype(float)
        merge['education'] = merge['PTEDUCAT'].astype(float)
        merge['age'] = merge['AGE'].astype(float)

        merge['cohort'] = 'ADNI'
        merge['patient_id'] = 'ADNI_' + merge['RID'].astype(str)

        # Merge FNIHBC blood biomarkers (%p-tau217)
        fnihbc = self.load_fnihbc()
        if len(fnihbc) > 0:
            # Merge on RID and visit code (months)
            # FNIHBC uses RID directly (as integer)
            merge['RID_int'] = merge['RID'].astype(int)

            # For each ADNI visit, find closest FNIHBC measurement
            fnihbc_cols = ['PERCENT_PTAU217', 'PLASMA_PTAU217', 'PLASMA_ABETA_RATIO']
            existing_cols = [c for c in fnihbc_cols if c in fnihbc.columns]

            if existing_cols:
                # Merge by RID and months (exact or closest)
                fnihbc_sub = fnihbc[['RID', 'months'] + existing_cols].copy()
                fnihbc_sub = fnihbc_sub.rename(columns={'RID': 'RID_int'})

                # Round months for matching (visits might not align perfectly)
                merge['months_round'] = (merge['months'] / 6).round() * 6
                fnihbc_sub['months_round'] = (fnihbc_sub['months'] / 6).round() * 6

                # Merge
                merge = merge.merge(
                    fnihbc_sub.drop(columns=['months']),
                    on=['RID_int', 'months_round'],
                    how='left'
                )

                # Count how many got %p-tau217
                n_with_ptau217 = merge['PERCENT_PTAU217'].notna().sum()
                print(f"  Merged FNIHBC: {n_with_ptau217} visits with %p-tau217")

                merge = merge.drop(columns=['RID_int', 'months_round'])
            else:
                merge = merge.drop(columns=['RID_int'])

        print(f"  {merge['patient_id'].nunique()} patients, {len(merge)} visits")
        return merge

    def load_oasis3(self) -> pd.DataFrame:
        """Load OASIS3 longitudinal data."""
        print("Loading OASIS3...")

        # CDR file has CDRSUM and MMSE
        cdr = pd.read_csv(os.path.join(
            self.oasis_dir, 'UDSb4-Form_B4__Global_Staging__CDR__Standard_and_Supplemental',
            'resources', 'csv', 'files', 'OASIS3_UDSb4_cdr.csv'
        ))

        # Demographics
        demo = pd.read_csv(os.path.join(
            self.oasis_dir, 'demo-demographics', 'resources', 'csv', 'files',
            'OASIS3_demographics.csv'
        ))

        # FreeSurfer
        fs = pd.read_csv(os.path.join(
            self.oasis_dir, 'FS-Freesurfer_output', 'resources', 'csv', 'files',
            'OASIS3_Freesurfer_output.csv'
        ))

        # Extract subject ID from CDR
        cdr['Subject'] = cdr['OASISID'].str.extract(r'(OAS\d+)')[0]

        # CDRSUM is the CDR Sum of Boxes
        cdr['CDRSB'] = pd.to_numeric(cdr['CDRSUM'], errors='coerce')
        cdr['MMSE'] = pd.to_numeric(cdr['MMSE'], errors='coerce')

        # Use days_to_visit for proper timepoints
        cdr['days'] = pd.to_numeric(cdr['days_to_visit'], errors='coerce')
        cdr['months'] = cdr['days'] / 30.44

        # FreeSurfer volumes - extract days from MR_session for matching
        fs['Subject'] = fs['MR_session'].str.extract(r'(OAS\d+)')[0]
        fs['fs_days'] = fs['MR_session'].str.extract(r'd(\d+)')[0].astype(float)

        fs_sub = fs[['Subject', 'fs_days', 'IntraCranialVol',
                     'Left-Hippocampus_volume', 'Right-Hippocampus_volume',
                     'Left-Lateral-Ventricle_volume', 'Right-Lateral-Ventricle_volume']].copy()
        fs_sub['Hippocampus'] = fs_sub['Left-Hippocampus_volume'] + fs_sub['Right-Hippocampus_volume']
        fs_sub['Ventricles'] = fs_sub['Left-Lateral-Ventricle_volume'] + fs_sub['Right-Lateral-Ventricle_volume']
        fs_sub['ICV'] = fs_sub['IntraCranialVol']
        fs_sub['Hippocampus_norm'] = fs_sub['Hippocampus'] / fs_sub['ICV'] * 1000
        fs_sub['Ventricles_norm'] = fs_sub['Ventricles'] / fs_sub['ICV'] * 1000

        # Demographics
        demo['Subject'] = demo['OASISID'].str.extract(r'(OAS\d+)')[0]
        demo_sub = demo[['Subject', 'AgeatEntry', 'GENDER', 'EDUC', 'APOE']].drop_duplicates('Subject')
        demo_sub['age'] = demo_sub['AgeatEntry'].astype(float)
        demo_sub['sex'] = (demo_sub['GENDER'] == 1).astype(float)
        demo_sub['education'] = demo_sub['EDUC'].astype(float)
        demo_sub['apoe4'] = demo_sub['APOE'].apply(
            lambda x: 1.0 if x in [24, 34, 44] else 0.0 if pd.notna(x) else np.nan
        )

        # Build merged dataframe using FreeSurfer visits as base (has MRI timing)
        merged = fs_sub[['Subject', 'fs_days', 'Hippocampus_norm', 'Ventricles_norm']].copy()
        merged['months'] = merged['fs_days'] / 30.44

        # For each FS scan, find nearest CDR assessment (within 180 days)
        # Join on Subject, then filter to closest CDR
        merged = merged.merge(
            cdr[['Subject', 'days', 'CDRSB', 'MMSE']],
            on='Subject',
            how='left',
            suffixes=('', '_cdr')
        )
        merged['day_diff'] = abs(merged['fs_days'] - merged['days'])
        # Keep only matches within 180 days and select closest
        merged = merged[merged['day_diff'] <= 180]
        merged = merged.sort_values('day_diff').drop_duplicates(['Subject', 'fs_days'], keep='first')

        # Add demographics
        merged = merged.merge(demo_sub[['Subject', 'age', 'sex', 'education', 'apoe4']],
                              on='Subject', how='left')

        merged['cohort'] = 'OASIS3'
        merged['patient_id'] = 'OASIS3_' + merged['Subject'].astype(str)

        print(f"  {merged['patient_id'].nunique()} patients, {len(merged)} visits")
        return merged

    def load_a4(self) -> pd.DataFrame:
        """Load A4 longitudinal data."""
        print("Loading A4...")

        subj = pd.read_csv(os.path.join(self.a4_dir, 'Derived Data', 'SUBJINFO.csv'))
        mmse = pd.read_csv(os.path.join(self.a4_dir, 'Raw Data', 'mmse.csv'))
        mri = pd.read_csv(os.path.join(self.a4_dir, 'External Data', 'imaging_volumetric_mri.csv'))

        # MMSE - VISCODE is in months
        mmse['MMSE'] = pd.to_numeric(mmse['MMSCORE'], errors='coerce')
        mmse['months'] = pd.to_numeric(mmse['VISCODE'], errors='coerce').fillna(0)

        # MRI - VISCODE is also in months
        mri['mri_months'] = pd.to_numeric(mri['VISCODE'], errors='coerce').fillna(0)
        mri['Hippocampus'] = mri['LeftHippocampus'] + mri['RightHippocampus']
        mri['Ventricles'] = mri['LeftLateralVentricle'] + mri['RightLateralVentricle']
        icv_col = 'EstimatedTotalIntraCranialVol' if 'EstimatedTotalIntraCranialVol' in mri.columns else None
        mri['ICV'] = mri[icv_col] if icv_col else 1500000
        mri['Hippocampus_norm'] = mri['Hippocampus'] / mri['ICV'] * 1000
        mri['Ventricles_norm'] = mri['Ventricles'] / mri['ICV'] * 1000

        # Build merged using MRI visits as base (to get longitudinal MRI data)
        merged = mri[['BID', 'mri_months', 'Hippocampus_norm', 'Ventricles_norm']].copy()
        merged = merged.rename(columns={'mri_months': 'months'})

        # For each MRI scan, find nearest MMSE (within 6 months)
        merged = merged.merge(
            mmse[['BID', 'months', 'MMSE']],
            on='BID',
            how='left',
            suffixes=('', '_mmse')
        )
        merged['month_diff'] = abs(merged['months'] - merged['months_mmse'])
        # Keep matches within 6 months and select closest
        merged = merged[merged['month_diff'] <= 6]
        merged = merged.sort_values('month_diff').drop_duplicates(['BID', 'months'], keep='first')
        merged = merged.drop(columns=['months_mmse', 'month_diff'])

        # Demographics
        subj_sub = subj[['BID', 'AGEYR', 'SEX', 'EDCCNTU', 'APOEGNPRSNFLG']].copy()
        subj_sub['age'] = subj_sub['AGEYR'].astype(float)
        subj_sub['sex'] = (subj_sub['SEX'] == 1).astype(float)
        subj_sub['education'] = subj_sub['EDCCNTU'].astype(float)
        subj_sub['apoe4'] = subj_sub['APOEGNPRSNFLG'].astype(float)
        merged = merged.merge(subj_sub[['BID', 'age', 'sex', 'education', 'apoe4']],
                              on='BID', how='left')

        merged['cohort'] = 'A4'
        merged['patient_id'] = 'A4_' + merged['BID'].astype(str)
        merged['CDRSB'] = np.nan

        print(f"  {merged['patient_id'].nunique()} patients, {len(merged)} visits")
        return merged

    def _parse_viscode(self, viscode: str) -> float:
        """Parse ADNI visit code to months."""
        if pd.isna(viscode):
            return 0
        viscode = str(viscode).lower()
        if viscode in ['bl', 'sc', 'scmri']:
            return 0
        elif viscode.startswith('m'):
            try:
                return float(viscode[1:])
            except:
                return np.nan
        elif viscode.startswith('y'):
            try:
                return float(viscode[1:]) * 12
            except:
                return np.nan
        return np.nan

    def extract_trajectory_features(
        self,
        times: np.ndarray,
        features: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract trajectory features from longitudinal observations.

        For each raw feature:
        - Baseline value
        - Slope (rate of change per year)
        - Variance (stability)

        Plus global trajectory features:
        - Number of visits
        - Follow-up duration
        - Mean time between visits
        """
        n_visits, n_features = features.shape

        trajectory_feats = []
        trajectory_names = []

        # Per-feature trajectory statistics
        for j, feat_name in enumerate(self.raw_feature_names):
            feat_vals = features[:, j]
            feat_mask = mask[:, j]

            available_idx = np.where(feat_mask > 0)[0]

            if len(available_idx) >= 1:
                # Baseline value (first available)
                baseline = feat_vals[available_idx[0]]
                trajectory_feats.append(baseline)
                trajectory_names.append(f'{feat_name}_baseline')

                # Slope (if longitudinal feature and multiple timepoints)
                if feat_name in self.LONGITUDINAL_FEATURES and len(available_idx) >= 2:
                    t_avail = times[available_idx]
                    v_avail = feat_vals[available_idx]

                    # Linear regression slope (per year)
                    if t_avail[-1] - t_avail[0] > 0:
                        slope, _, _, _, _ = stats.linregress(t_avail / 12.0, v_avail)
                        trajectory_feats.append(slope)
                    else:
                        trajectory_feats.append(0.0)
                    trajectory_names.append(f'{feat_name}_slope')

                    # Variance (stability)
                    variance = np.var(v_avail) if len(v_avail) > 1 else 0.0
                    trajectory_feats.append(variance)
                    trajectory_names.append(f'{feat_name}_var')
                else:
                    # No slope/variance for static features or insufficient data
                    if feat_name in self.LONGITUDINAL_FEATURES:
                        trajectory_feats.extend([0.0, 0.0])
                        trajectory_names.extend([f'{feat_name}_slope', f'{feat_name}_var'])
            else:
                # Feature not available
                trajectory_feats.append(0.0)
                trajectory_names.append(f'{feat_name}_baseline')
                if feat_name in self.LONGITUDINAL_FEATURES:
                    trajectory_feats.extend([0.0, 0.0])
                    trajectory_names.extend([f'{feat_name}_slope', f'{feat_name}_var'])

        # Global trajectory features
        trajectory_feats.append(float(n_visits))
        trajectory_names.append('n_visits')

        follow_up = times[-1] - times[0] if len(times) > 1 else 0
        trajectory_feats.append(follow_up / 12.0)  # years
        trajectory_names.append('follow_up_years')

        mean_interval = follow_up / (n_visits - 1) if n_visits > 1 else 0
        trajectory_feats.append(mean_interval / 12.0)  # years
        trajectory_names.append('mean_visit_interval')

        return np.array(trajectory_feats), trajectory_names

    def define_event(
        self,
        times: np.ndarray,
        cdrsb: np.ndarray,
        mmse: np.ndarray
    ) -> Tuple[int, float]:
        """
        Define rapid decline event from cognitive trajectory.

        Event: CDRSB increase >= 2 OR MMSE decrease >= 3 from baseline
        Event time: First time this threshold is crossed

        Returns:
            event: 1 if declined, 0 if censored
            event_time: months to event or last observation
        """
        # Use CDRSB if available
        if not np.all(np.isnan(cdrsb)):
            cog = cdrsb
            threshold = 2.0  # CDRSB increase
            higher_is_worse = True
        elif not np.all(np.isnan(mmse)):
            cog = mmse
            threshold = 3.0  # MMSE decrease
            higher_is_worse = False
        else:
            # No cognitive data
            return 0, times[-1] if len(times) > 0 else 0

        # Find first non-nan as baseline
        baseline_idx = np.where(~np.isnan(cog))[0]
        if len(baseline_idx) == 0:
            return 0, times[-1]

        baseline_val = cog[baseline_idx[0]]
        baseline_time = times[baseline_idx[0]]

        # Look for event
        for i in baseline_idx[1:]:
            if higher_is_worse:
                change = cog[i] - baseline_val
            else:
                change = baseline_val - cog[i]

            if change >= threshold:
                return 1, times[i]

        # Censored at last observation
        return 0, times[-1]

    def create_trajectories(
        self,
        df: pd.DataFrame,
        min_visits: int = 2
    ) -> List[PatientTrajectory]:
        """Create PatientTrajectory objects from raw data."""

        # Compute cohort-wise standardization parameters
        scalers = {}
        for feat in self.raw_feature_names:
            if feat in df.columns:
                for cohort in df['cohort'].unique():
                    vals = df.loc[df['cohort'] == cohort, feat].dropna()
                    if len(vals) > 10:
                        scalers[(feat, cohort)] = (vals.mean(), vals.std() if vals.std() > 0 else 1)

        trajectories = []

        for patient_id, group in df.groupby('patient_id'):
            group = group.sort_values('months').drop_duplicates('months')
            group = group.dropna(subset=['months'])

            if len(group) < min_visits:
                continue

            times = group['months'].values
            cohort = group['cohort'].iloc[0]
            n_visits = len(times)

            # Build raw feature matrix
            features = np.zeros((n_visits, self.n_raw_features))
            mask = np.zeros((n_visits, self.n_raw_features))

            for j, feat in enumerate(self.raw_feature_names):
                if feat in group.columns:
                    vals = group[feat].values.copy()
                    # Standardize
                    if (feat, cohort) in scalers:
                        mean, std = scalers[(feat, cohort)]
                        vals = (vals - mean) / std
                    available = ~np.isnan(vals)
                    features[available, j] = vals[available]
                    mask[available, j] = 1.0

            # Skip if too few features
            if mask.mean() < 0.1:
                continue

            # Extract trajectory features
            traj_features, traj_names = self.extract_trajectory_features(times, features, mask)

            # Define outcome
            cdrsb = group['CDRSB'].values if 'CDRSB' in group.columns else np.full(n_visits, np.nan)
            mmse = group['MMSE'].values if 'MMSE' in group.columns else np.full(n_visits, np.nan)
            event, event_time = self.define_event(times, cdrsb, mmse)

            # Baseline cognitive for reference
            if not np.all(np.isnan(cdrsb)):
                baseline_cog = cdrsb[~np.isnan(cdrsb)][0] if any(~np.isnan(cdrsb)) else 0
            elif not np.all(np.isnan(mmse)):
                baseline_cog = 30 - mmse[~np.isnan(mmse)][0] if any(~np.isnan(mmse)) else 0
            else:
                baseline_cog = 0

            traj = PatientTrajectory(
                patient_id=patient_id,
                cohort=cohort,
                visit_times=times,
                visit_features=features,
                feature_mask=mask,
                trajectory_features=np.nan_to_num(traj_features, nan=0.0),
                trajectory_feature_names=traj_names,
                event=event,
                event_time=event_time,
                n_visits=n_visits,
                follow_up_months=times[-1] - times[0],
                baseline_cognitive=baseline_cog
            )
            trajectories.append(traj)

        return trajectories

    def load_all(self) -> Tuple[List[PatientTrajectory], Dict]:
        """Load all cohorts and create trajectories."""

        print("="*60)
        print("TRAJECTORY DATA LOADER")
        print("="*60)

        adni = self.load_adni()
        oasis = self.load_oasis3()
        a4 = self.load_a4()

        # Ensure columns exist
        all_cols = ['patient_id', 'cohort', 'months', 'CDRSB', 'MMSE'] + self.raw_feature_names
        for col in all_cols:
            for df in [adni, oasis, a4]:
                if col not in df.columns:
                    df[col] = np.nan

        combined = pd.concat([
            adni[all_cols], oasis[all_cols], a4[all_cols]
        ], ignore_index=True)

        trajectories = self.create_trajectories(combined, min_visits=2)

        # Get feature names from first trajectory
        if trajectories:
            traj_feat_names = trajectories[0].trajectory_feature_names
            n_traj_features = len(traj_feat_names)
        else:
            traj_feat_names = []
            n_traj_features = 0

        # Stats
        stats = {
            'n_patients': len(trajectories),
            'n_events': sum(t.event for t in trajectories),
            'n_raw_features': self.n_raw_features,
            'n_trajectory_features': n_traj_features,
            'trajectory_feature_names': traj_feat_names,
            'by_cohort': {}
        }

        for cohort in ['ADNI', 'OASIS3', 'A4']:
            ct = [t for t in trajectories if t.cohort == cohort]
            if ct:
                stats['by_cohort'][cohort] = {
                    'n_patients': len(ct),
                    'n_events': sum(t.event for t in ct),
                    'event_rate': sum(t.event for t in ct) / len(ct),
                    'mean_visits': np.mean([t.n_visits for t in ct]),
                    'mean_followup': np.mean([t.follow_up_months for t in ct])
                }

        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"Patients: {stats['n_patients']}")
        print(f"Events: {stats['n_events']} ({stats['n_events']/stats['n_patients']*100:.1f}%)")
        print(f"Raw features: {stats['n_raw_features']}")
        print(f"Trajectory features: {stats['n_trajectory_features']}")
        print(f"\nBy cohort:")
        for cohort, s in stats['by_cohort'].items():
            print(f"  {cohort}: {s['n_patients']} patients, {s['n_events']} events "
                  f"({s['event_rate']*100:.1f}%), {s['mean_visits']:.1f} visits, "
                  f"{s['mean_followup']:.1f}mo followup")

        return trajectories, stats


def patient_level_split(
    trajectories: List[PatientTrajectory],
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 42
) -> Tuple[List, List, List]:
    """Patient-level train/val/test split."""
    np.random.seed(seed)

    patient_ids = list(set(t.patient_id for t in trajectories))
    np.random.shuffle(patient_ids)

    n_test = int(len(patient_ids) * test_frac)
    n_val = int(len(patient_ids) * val_frac)

    test_ids = set(patient_ids[:n_test])
    val_ids = set(patient_ids[n_test:n_test + n_val])
    train_ids = set(patient_ids[n_test + n_val:])

    train = [t for t in trajectories if t.patient_id in train_ids]
    val = [t for t in trajectories if t.patient_id in val_ids]
    test = [t for t in trajectories if t.patient_id in test_ids]

    print(f"\nPatient-Level Split:")
    print(f"  Train: {len(train)} ({sum(t.event for t in train)} events)")
    print(f"  Val: {len(val)} ({sum(t.event for t in val)} events)")
    print(f"  Test: {len(test)} ({sum(t.event for t in test)} events)")

    return train, val, test


def cohort_split(
    trajectories: List[PatientTrajectory],
    test_cohort: str = 'A4',
    val_frac: float = 0.15
) -> Tuple[List, List, List]:
    """Split by cohort for cross-cohort generalization testing."""
    np.random.seed(42)

    test = [t for t in trajectories if t.cohort == test_cohort]
    remaining = [t for t in trajectories if t.cohort != test_cohort]

    np.random.shuffle(remaining)
    n_val = int(len(remaining) * val_frac)
    val = remaining[:n_val]
    train = remaining[n_val:]

    print(f"\nCohort Split (test={test_cohort}):")
    print(f"  Train: {len(train)} ({sum(t.event for t in train)} events)")
    print(f"  Val: {len(val)} ({sum(t.event for t in val)} events)")
    print(f"  Test: {len(test)} ({sum(t.event for t in test)} events)")

    return train, val, test


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    print(f"\nTrajectory features ({stats['n_trajectory_features']}):")
    for i, name in enumerate(stats['trajectory_feature_names']):
        print(f"  {i+1:2d}. {name}")

    # Test splits
    train, val, test = patient_level_split(trajectories)
    train_c, val_c, test_c = cohort_split(trajectories, test_cohort='A4')
