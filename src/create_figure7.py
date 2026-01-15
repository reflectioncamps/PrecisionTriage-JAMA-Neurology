"""
Create Figure 7: Representative MRI Images
Shows brain slices for 4 representative cases.
Uses the native orientation of each acquisition to show the best view.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pydicom
import os

# Define paths
DOWNLOAD_DIR = Path(r'C:\Users\hbpar\Downloads\Trajectory_BioDiscovery\ADNI')
OUTPUT_DIR = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results\figures')

# Subject mapping for Figure 7
SUBJECTS = {
    'A': {
        'ptid': '037_S_4214',
        'label': 'A. Ventricular-Predominant',
        'description': 'Enlarged ventricles, preserved hippocampus',
        'diagnosis': 'LMCI',
        'age': 74,
        'amyloid': 'Negative',
        'apoe4': 0
    },
    'B': {
        'ptid': '023_S_6334',
        'label': 'B. Global Neurodegeneration',
        'description': 'Diffuse atrophy pattern',
        'diagnosis': 'LMCI',
        'age': 73,
        'amyloid': 'Negative',
        'apoe4': 0
    },
    'C': {
        'ptid': '023_S_4115',
        'label': 'C. Minimal Atrophy',
        'description': 'Preserved brain volume',
        'diagnosis': 'LMCI',
        'age': 67,
        'amyloid': 'Negative',
        'apoe4': 0
    },
    'D': {
        'ptid': '023_S_4501',
        'label': 'D. AD-Typical (A+ Comparison)',
        'description': 'Hippocampal atrophy, amyloid positive',
        'diagnosis': 'AD',
        'age': 79,
        'amyloid': 'Positive',
        'apoe4': 1
    }
}


def load_dicom_series(subject_dir):
    """Load DICOM series and return volume with metadata."""
    dicom_files = []

    # Find all DICOM files
    for root, dirs, files in os.walk(subject_dir):
        for file in files:
            if file.endswith('.dcm'):
                dicom_files.append(os.path.join(root, file))

    if not dicom_files:
        return None, None

    print(f"  Found {len(dicom_files)} DICOM files")

    # Read first file to get series info
    first_ds = pydicom.dcmread(dicom_files[0])

    # Determine series type
    try:
        series_desc = first_ds.SeriesDescription
    except:
        series_desc = ""

    is_sagittal = 'Sagittal' in series_desc or 'sagittal' in series_desc
    print(f"  Series: {series_desc}")
    print(f"  Type: {'Sagittal' if is_sagittal else 'MPRAGE (standard)'}")

    # Read all slices
    slices_with_pos = []
    for f in dicom_files:
        try:
            ds = pydicom.dcmread(f)
            try:
                pos = float(ds.ImagePositionPatient[0] if is_sagittal else ds.ImagePositionPatient[2])
            except:
                pos = int(ds.InstanceNumber)
            slices_with_pos.append((pos, ds))
        except:
            continue

    # Sort
    slices_with_pos.sort(key=lambda x: x[0])
    slices = [s[1] for s in slices_with_pos]

    # Build 3D volume
    rows = int(first_ds.Rows)
    cols = int(first_ds.Columns)
    n_slices = len(slices)

    volume = np.zeros((n_slices, rows, cols), dtype=np.float32)

    for i, ds in enumerate(slices):
        try:
            volume[i, :, :] = ds.pixel_array.astype(np.float32)
        except:
            pass

    print(f"  Volume shape: {volume.shape}")

    return volume, is_sagittal


def normalize_image(img, percentile_low=1, percentile_high=99):
    """Normalize image intensity for display."""
    if img is None:
        return None
    low = np.percentile(img, percentile_low)
    high = np.percentile(img, percentile_high)
    if high - low > 0:
        img_norm = np.clip((img - low) / (high - low), 0, 1)
    else:
        img_norm = img
    return img_norm


def get_best_slice(volume, is_sagittal, slice_fraction=0.5):
    """
    Get the best display slice.
    For sagittal: mid-sagittal slice
    For MPRAGE: mid-axial slice (shows ventricles well)

    Standard radiological orientation:
    - Sagittal: nose LEFT, top of head at TOP
    - Axial: anterior at TOP, left on right side
    """
    if volume is None:
        return None

    mid_idx = int(volume.shape[0] * slice_fraction)
    img = volume[mid_idx, :, :]

    # Do NOT flip - keep original orientation (superior at top)
    # The DICOM is already in correct radiological orientation

    return img


def create_figure7():
    """Create the 4-panel Figure 7."""

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()

    panels = ['A', 'B', 'C', 'D']

    for idx, panel in enumerate(panels):
        ax = axes[idx]
        subject = SUBJECTS[panel]
        ptid = subject['ptid']

        print(f"\nProcessing Panel {panel}: {ptid}")

        # Find subject directory
        subject_dir = DOWNLOAD_DIR / ptid

        if not subject_dir.exists():
            ax.text(0.5, 0.5, f'{ptid}\nNot downloaded',
                   ha='center', va='center', fontsize=12,
                   transform=ax.transAxes)
            ax.set_facecolor('lightgray')
            ax.set_title(subject['label'], fontsize=14, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        # Load DICOM
        volume, is_sagittal = load_dicom_series(subject_dir)

        if volume is not None:
            # Get best slice
            # For sagittal: 0.5 (middle)
            # For axial: 0.5 to show a clear brain cross-section with ventricles
            slice_frac = 0.5
            display_slice = get_best_slice(volume, is_sagittal, slice_fraction=slice_frac)

            # Normalize
            display_norm = normalize_image(display_slice)

            # Display
            ax.imshow(display_norm, cmap='gray', aspect='equal')

            # Add view indicator - all are mid-sagittal views
            ax.text(0.02, 0.02, "Sagittal", color='white', fontsize=9,
                   transform=ax.transAxes, va='bottom',
                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

        else:
            ax.text(0.5, 0.5, 'Could not load DICOM',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_facecolor('lightgray')

        # Add labels
        ax.set_title(subject['label'], fontsize=14, fontweight='bold', pad=10)

        # Subtitle with clinical info
        subtitle = f"{subject['diagnosis']}, Age {subject['age']}, "
        subtitle += "A+" if subject['amyloid'] == 'Positive' else "A-"
        ax.set_xlabel(subtitle, fontsize=11)

        ax.set_xticks([])
        ax.set_yticks([])

        # Add thin border
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(0.5)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.12, wspace=0.08)

    # Save
    output_path = OUTPUT_DIR / 'figure7_representative_mri.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(OUTPUT_DIR / 'figure7_representative_mri.pdf', bbox_inches='tight', facecolor='white')
    print(f"\nSaved: {output_path}")

    plt.close()

    # Generate caption
    caption = """Figure 7. Representative T1-weighted MRI images from amyloid-negative cognitive
decliners with low traditional risk factors, demonstrating heterogeneous
atrophy patterns.

(A) Ventricular-predominant atrophy: 74-year-old with LMCI showing marked
ventricular enlargement (axial view) with relatively preserved cortical volume,
suggesting vascular or normal pressure hydrocephalus contribution.

(B) Global neurodegeneration: 73-year-old with LMCI demonstrating diffuse
cortical and subcortical atrophy (sagittal view).

(C) Minimal atrophy: 67-year-old with LMCI showing relatively preserved brain
parenchyma (sagittal view), suggesting cognitive decline may be functional,
psychiatric, or early in disease course.

(D) AD-typical pattern (amyloid-positive comparison): 79-year-old with AD
showing characteristic atrophy pattern (axial view) associated with
Alzheimer's pathology.

All subjects in panels A-C are amyloid-negative by PET (AV45 SUVR <1.11) and
APOE4-negative, representing the population that would benefit from alternative
diagnostic workup rather than amyloid PET confirmation.

Abbreviations: LMCI, late mild cognitive impairment; AD, Alzheimer's disease;
A+, amyloid-positive; A-, amyloid-negative.
"""

    with open(OUTPUT_DIR / 'figure7_caption.txt', 'w') as f:
        f.write(caption)

    print("Caption saved to: figure7_caption.txt")

    return fig


if __name__ == '__main__':
    # Check what's available
    print("Checking downloaded subjects...")
    for panel, subject in SUBJECTS.items():
        ptid = subject['ptid']
        subject_dir = DOWNLOAD_DIR / ptid
        if subject_dir.exists():
            print(f"  Panel {panel}: {ptid} - FOUND")
        else:
            print(f"  Panel {panel}: {ptid} - NOT FOUND")

    print("\nCreating Figure 7...")
    create_figure7()
