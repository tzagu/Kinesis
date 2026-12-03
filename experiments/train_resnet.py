"""Controlled training on public data, optionally mixed with custom captures.

AI assistance: developed with OpenAI Codex; experiment provenance is saved per run.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import CLASSES
from src.data.dataset import GestureDataset, load_rows, sample_weights
from src.data.manifest import write_json
from src.models.metrics import classification_metrics, combine_metrics
from src.models.resnet import PREPROCESSING, build_model


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.long)
    loss_sum = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
            indices = (labels * len(CLASSES) + logits.argmax(1)).cpu()
            confusion += torch.bincount(indices, minlength=len(CLASSES)**2).reshape(confusion.shape)
    metrics = classification_metrics(confusion)
    metrics["loss"] = loss_sum / metrics["images"]
    return metrics


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed/dataset-v3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=("baseline", "adapted"), default="baseline")
    parser.add_argument("--architecture", choices=("resnet18", "yolo26n-cls"), default="resnet18")
    parser.add_argument("--pretrained-file", type=Path, help="Pinned official YOLO ImageNet weights")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--custom-fraction", type=float, default=0.2)
    parser.add_argument("--limit-per-class", type=int, default=0, help="Small pipeline check only; 0 uses all images")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.patience) < 1 or args.batch_size < 2:
        parser.error("epochs, threads and patience must be positive; batch size must be >=2")
    if args.workers < 0 or args.limit_per_class < 0 or args.lr <= 0:
        parser.error("Invalid workers, sample limit or learning rate")
    if not 0 <= args.custom_fraction < 1:
        parser.error("custom fraction must be in [0, 1)")
    if args.experiment == "adapted" and args.custom_fraction == 0:
        parser.error("An adapted run needs a positive custom fraction")
    if args.output.exists():
        parser.error("Run directory already exists; choose a new name")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; refusing an accidental CPU training run")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    dataset_class, model_builder, preprocessing = GestureDataset, build_model, PREPROCESSING
    if args.architecture == 'yolo26n-cls':
        from src.models import yolo
        dataset_class, preprocessing = yolo.YoloGestureDataset, yolo.PREPROCESSING
        model_builder = lambda pretrained: yolo.build_model(pretrained, args.pretrained_file)
    public_rows = load_rows(args.manifest_dir, "hagrid", "train", args.limit_per_class)
    training_rows = list(public_rows)
    if args.experiment == "adapted":
        training_rows += load_rows(args.manifest_dir, "custom", "train", args.limit_per_class)
    weights = sample_weights(training_rows, args.custom_fraction if args.experiment == "adapted" else 0)
    # Match sampled examples per epoch between baseline and adaptation experiments.
    samples_per_epoch = max(len(public_rows), args.batch_size)
    if samples_per_epoch % args.batch_size == 1:
        samples_per_epoch -= 1  # BatchNorm needs at least two examples in the last batch.
    sampler = WeightedRandomSampler(weights, samples_per_epoch, replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers,
                          pin_memory=args.device == "cuda", worker_init_fn=seed_worker,
                          generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(dataset_class(args.data_root, training_rows, True),
                              sampler=sampler, **loader_options)
    val_loaders = {
        source: DataLoader(dataset_class(args.data_root, load_rows(
            args.manifest_dir, source, "val", args.limit_per_class)), **loader_options)
        for source in ("hagrid", "custom")
    }
    model = model_builder(pretrained=args.weights == "imagenet").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    use_amp = args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    args.output.mkdir(parents=True)
    manifest_digest = hashlib.sha256((args.manifest_dir / "manifest.csv").read_bytes()).hexdigest()
    dataset_metadata = json.loads((args.manifest_dir / "metadata.json").read_text())
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({"classes": list(CLASSES), "preprocessing": preprocessing,
                   "manifest_sha256": manifest_digest, "samples_per_epoch": samples_per_epoch,
                   "dataset_protocol": dataset_metadata.get("custom_split"),
                   "selection": "mean public/custom validation macro F1; no test data",
                   "pipeline_check_only": bool(args.limit_per_class or args.weights == "none"),
                   "python": platform.python_version(), "torch": str(torch.__version__),
                   "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
                   "device_name": torch.cuda.get_device_name(0) if use_amp else platform.processor(),
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    config['parameter_count'] = sum(p.numel() for p in model.parameters())
    if args.architecture == 'yolo26n-cls':
        config.update(ultralytics_version=yolo.VERSION, pretrained_url=yolo.WEIGHTS_URL,
                      pretrained_sha256=yolo.WEIGHTS_SHA256 if args.weights == 'imagenet' else None,
                      training_recipe='Kinesis controlled recipe; not Ultralytics default trainer')
    code_root = Path(__file__).resolve().parents[1]
    config["code_sha256"] = {
        path.relative_to(code_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("src", "experiments")
        for path in sorted((code_root / folder).rglob("*.py"))
    }
    write_json(args.output / "config.json", config)
    best_score, best_epoch, stale, started = -1.0, 0, 0, time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = torch.nn.functional.cross_entropy(model(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.item() * len(labels)
            seen += len(labels)
        validation = {source: evaluate(model, loader, device) for source, loader in val_loaders.items()}
        score = sum(v["macro_f1"] for v in validation.values()) / len(validation)
        # Preserve source-balanced selection; pooled reporting is dominated by HaGRID's size.
        validation["combined"] = combine_metrics(list(validation.values()))
        history = {"epoch": epoch, "train_loss": loss_total / seen,
                   "validation": validation, "selection_score": score,
                   "elapsed_seconds": time.monotonic() - started}
        with (args.output / "history.jsonl").open("a") as file:
            file.write(json.dumps(history) + "\n")
        improved = score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        checkpoint = {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "scaler_state": scaler.state_dict(), "epoch": epoch,
                      "classes": list(CLASSES), "preprocessing": preprocessing,
                      "config": config, "best_score": best_score}
        checkpoint['architecture'] = args.architecture
        if args.architecture == 'yolo26n-cls':
            checkpoint['model_yaml'] = model.network.yaml
        save_checkpoint(args.output / "last.pt", checkpoint)
        if improved:
            save_checkpoint(args.output / "best.pt", checkpoint)
        print(f"Epoch {epoch}: loss={history['train_loss']:.4f}, "
              f"public F1={validation['hagrid']['macro_f1']:.4f}, "
              f"custom F1={validation['custom']['macro_f1']:.4f}, "
              f"combined F1={validation['combined']['macro_f1']:.4f}", flush=True)
        if stale >= args.patience:
            break
    write_json(args.output / "summary.json", {
        "best_epoch": best_epoch, "best_validation_score": best_score,
        "epochs_completed": epoch, "elapsed_seconds": time.monotonic() - started,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if use_amp else 0,
        "pipeline_check_only": config["pipeline_check_only"],
    })
    print(f"Finished. Best checkpoint: {args.output / 'best.pt'}")


if __name__ == "__main__":
    main()
