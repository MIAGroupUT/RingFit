"""
nnU-Net segmentation of a CT scan (1 = lumen, 2 = ILT), used as step 00 of the pipeline.
Step 04 calls ensure_mask(): an existing mask is used as is, a missing one is predicted on the fly.

Standalone:
  python src/00_nnunet_segment.py --scan <scan.nii.gz> --mask <out mask.nii.gz> [--model-dir <nnUNet results dir>] [--device cuda|cpu]

  --scan       CT volume (.nii/.nii.gz/.mhd)
  --mask       where the segmentation is written; an existing file is kept unless --overwrite
  --model-dir  nnU-Net results folder, searched recursively for the nnUNetTrainer__* folder (default: MODEL_DIR below)
  --folds      folds to ensemble (default: 0)
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

# Used when the script is run without arguments; CLI flags override them.
MODEL_DIR = os.path.expanduser("~/nnUNet/nnUNet_results_001")
FOLDS = (0,)
CHECKPOINT = "checkpoint_final.pth"


def find_trainer_dir(model_dir):
    cands = sorted(p for p in Path(model_dir).rglob("*") if p.is_dir() and "nnUNetTrainer" in p.name)
    if not cands:
        raise RuntimeError(f"No nnUNetTrainer folder found under {model_dir}")
    return cands[0]


def predict_mask(scan, mask, model_dir=MODEL_DIR, device=None, folds=FOLDS):
    import torch  # imported here so that importing this module stays cheap
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    scan, mask = Path(scan), Path(mask)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = find_trainer_dir(model_dir)
    print(f"[nnUNet] trainer {trainer}, device {device}, folds {tuple(folds)}")

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                device=torch.device(device), verbose=False)
    predictor.initialize_from_trained_model_folder(str(trainer), use_folds=tuple(folds), checkpoint_name=CHECKPOINT)

    mask.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=mask.parent) as tmp:
        output_stem = Path(tmp) / "prediction"
        predictor.predict_from_files(
            [[str(scan)]], [str(output_stem)], save_probabilities=False, overwrite=True,
            num_processes_preprocessing=1, num_processes_segmentation_export=1,
        )
        prediction = Path(f"{output_stem}{predictor.dataset_json['file_ending']}")
        if not prediction.is_file():
            raise RuntimeError(f"nnU-Net did not write {prediction}")
        shutil.move(str(prediction), str(mask))
    print(f"[nnUNet] saved {mask}")
    return mask


def ensure_mask(scan, mask, model_dir=MODEL_DIR, device=None, folds=FOLDS, overwrite=False, allow_nnunet=True):
    """Return the path of the mask: the existing one, or a freshly predicted one at that path."""
    if Path(mask).exists() and not overwrite:
        return mask
    if not allow_nnunet:
        raise FileNotFoundError(f"mask {mask} not found (nnU-Net inference disabled)")
    print(f"[nnUNet] no mask at {mask}: segmenting {scan}")
    return predict_mask(scan, mask, model_dir, device, folds)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--mask", required=True, help="output mask path")
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"], help="default: cuda if available")
    ap.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ensure_mask(args.scan, args.mask, args.model_dir, args.device, args.folds, args.overwrite)


if __name__ == "__main__":
    main()
