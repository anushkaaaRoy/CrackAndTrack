import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable

import numpy as np


DEFAULT_EPOCHS = 100
DEFAULT_BATCH = 8
DEFAULT_IMGSZ = 640
DEFAULT_SEED = 42
DEFAULT_PROJECT = "experiments/results"
DEFAULT_PATIENCE = 20


def _require_resume_checkpoint(path: str | Path) -> Path:
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"Resume checkpoint not found: {checkpoint}")
    return checkpoint


def _validate_resumable_state(checkpoint: dict[str, Any], path: Path) -> None:
    if checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
        raise SystemExit(
            f"Checkpoint is not resumable: {path}. Use an interrupted run's last.pt with optimizer state; "
            "this script will not silently start a new training run."
        )


def _validate_pothole_dataset(
    data_path: Path,
    check_det_dataset: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    if not data_path.is_file():
        raise SystemExit(f"Dataset configuration not found: {data_path}")
    data = check_det_dataset(str(data_path), autodownload=False)
    names = data["names"]
    class_zero = names.get(0, names.get("0")) if isinstance(names, dict) else names[0]
    if len(names) != 1 or str(class_zero).strip().casefold() != "pothole":
        raise SystemExit("Expected exactly one dataset class named 'pothole' (D40 mapped to class 0).")
    for split in ("train", "val", "test"):
        split_path = data.get(split)
        if split_path is None:
            raise SystemExit(f"Dataset split '{split}' is missing from {data_path}")
        paths = split_path if isinstance(split_path, list) else [split_path]
        if not paths or any(not Path(path).exists() for path in paths):
            raise SystemExit(f"Dataset split '{split}' does not resolve from {data_path}")
    return data


def main():
    parser = argparse.ArgumentParser(description="Train a pothole detector using the verified RDD2022 split")
    parser.add_argument("--data", help="Portable RDD2022 India data_colab.yaml")
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--model",
        default="yolo26s.pt",
        help="Pretrained starting weights for a new run: yolo26s.pt (primary) or yolov8n.pt (baseline)",
    )
    model_source.add_argument(
        "--resume",
        metavar="CHECKPOINT",
        help="Resume an interrupted run from a checkpoint such as weights/last.pt; restores saved settings and output directory",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", help="Auto-select CUDA when available; otherwise CPU")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--project")
    parser.add_argument("--name")
    parser.add_argument("--patience", type=int)
    args = parser.parse_args()

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.data.utils import check_det_dataset
    except ImportError as exc:
        raise SystemExit(f"Missing training dependency: {exc}. Install compatible torch and ultralytics.")

    if args.resume:
        checkpoint_path = _require_resume_checkpoint(args.resume)
        fresh_run_options = (
            "epochs",
            "batch",
            "imgsz",
            "device",
            "seed",
            "project",
            "name",
            "patience",
        )
        supplied_options = [name for name in fresh_run_options if getattr(args, name) is not None]
        if supplied_options:
            raise SystemExit(
                f"--resume restores the checkpoint's training configuration; remove fresh-run options: "
                f"{', '.join('--' + name.replace('_', '-') for name in supplied_options)}"
            )

        model = YOLO(str(checkpoint_path))
        checkpoint = model.ckpt or {}
        _validate_resumable_state(checkpoint, checkpoint_path)
        names = model.names
        class_zero = names.get(0, names.get("0")) if isinstance(names, dict) else names[0]
        if len(names) != 1 or str(class_zero).strip().casefold() not in {"pothole", "d40"}:
            raise SystemExit("Resume checkpoint must be a single-class pothole/D40 model.")

        saved_train_args = checkpoint.get("train_args") or {}
        saved_data = saved_train_args.get("data") or model.overrides.get("data")
        if not saved_data:
            raise SystemExit(f"Resume checkpoint does not contain its dataset configuration: {checkpoint_path}")
        data_path = Path(saved_data).expanduser()
        if not data_path.is_absolute():
            data_path = (Path.cwd() / data_path).resolve()
        if args.data and Path(args.data).expanduser().resolve() != data_path.resolve():
            raise SystemExit(
                f"--resume uses the dataset saved in the checkpoint ({data_path}); "
                "start a new run to use a different dataset configuration."
            )
        _validate_pothole_dataset(data_path, check_det_dataset)
        model.train(resume=True)
        run_dir = checkpoint_path.parent.parent if checkpoint_path.parent.name == "weights" else checkpoint_path.parent
        print(json.dumps({
            "mode": "resume",
            "checkpoint": str(checkpoint_path),
            "run_directory": str(run_dir),
            "dataset_yaml": str(data_path.resolve()),
            "ultralytics_version": ultralytics.__version__,
            "torch_version": torch.__version__,
        }, indent=2))
        return

    if not args.data:
        parser.error("--data is required for a new training run.")
    data_path = Path(args.data).expanduser()
    data = _validate_pothole_dataset(data_path, check_det_dataset)
    names = data["names"]

    epochs = DEFAULT_EPOCHS if args.epochs is None else args.epochs
    batch = DEFAULT_BATCH if args.batch is None else args.batch
    imgsz = DEFAULT_IMGSZ if args.imgsz is None else args.imgsz
    seed = DEFAULT_SEED if args.seed is None else args.seed
    project = args.project or DEFAULT_PROJECT
    patience = DEFAULT_PATIENCE if args.patience is None else args.patience
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    if (device.isdigit() or device.startswith("cuda")) and not torch.cuda.is_available():
        raise SystemExit("CUDA device 0 was requested, but this PyTorch runtime has no CUDA. Use Colab GPU or --device cpu.")

    model_id = Path(args.model).stem
    run_name = args.name or f"rdd2022_india_{model_id}"
    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        seed=seed,
        deterministic=True,
        patience=patience,
        project=project,
        name=run_name,
        exist_ok=False,
        plots=True,
    )
    run_dir = Path(results.save_dir)
    configuration = {
        "model": args.model,
        "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_used": device,
        "dataset_yaml": str(data_path.resolve()),
        "train_split": str(data["train"]),
        "validation_split": str(data["val"]),
        "held_out_test_split": str(data["test"]),
        "class_names": names,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "seed": seed,
        "patience": patience,
    }
    (run_dir / "crackandtrack_config.json").write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    print(json.dumps({
        **configuration,
        "run_directory": str(run_dir),
        "best_checkpoint": str(run_dir / "weights" / "best.pt"),
        "last_checkpoint": str(run_dir / "weights" / "last.pt"),
    }, indent=2))


if __name__ == "__main__":
    main()
