"""Explicit evaluation command; training never loads test manifests."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.train_resnet import evaluate
from src.data.dataset import GestureDataset, load_rows
from src.data.manifest import write_json
from src.models.resnet import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed/dataset-v3"))
    parser.add_argument("--source", choices=("hagrid", "custom", "combined"), required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit-per-class", type=int, default=0)
    args = parser.parse_args()
    if args.threads < 1 or args.limit_per_class < 0:
        parser.error("Invalid thread count or sample limit")
    if args.output.exists():
        parser.error("Output already exists")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model, checkpoint = load_model(args.checkpoint, device)
    digest = hashlib.sha256((args.manifest_dir / "manifest.csv").read_bytes()).hexdigest()
    if digest != checkpoint["config"]["manifest_sha256"]:
        parser.error("Evaluation dataset differs from the checkpoint's frozen dataset")
    sources = ("hagrid", "custom") if args.source == "combined" else (args.source,)
    rows = [row for source in sources for row in load_rows(
        args.manifest_dir, source, args.split, args.limit_per_class)]
    result = evaluate(model, DataLoader(GestureDataset(args.data_root, rows), batch_size=32), device)
    result.update({"source": args.source, "split": args.split,
                   "checkpoint": str(args.checkpoint), "epoch": checkpoint["epoch"],
                   "pipeline_check_only": bool(args.limit_per_class or checkpoint["config"]["pipeline_check_only"])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f"{args.source} {args.split}: accuracy={result['accuracy']:.4f}, macro F1={result['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
