"""Evaluate a frozen classifier, preserving source/cohort results and predictions.

AI assistance: developed with OpenAI Codex for the assignment comparison.
"""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import PIL
import torch
import torchvision
from torch.utils.data import DataLoader

from src.config import CLASSES
from src.data.dataset import GestureDataset, load_rows
from src.data.manifest import contained_path, write_csv, write_json
from src.models.metrics import classification_metrics, combine_metrics
from src.models.resnet import load_model as load_resnet


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_classifier(path, device):
    metadata = torch.load(path, map_location='cpu', weights_only=True)
    architecture = metadata.get('architecture', 'resnet18')
    del metadata
    if architecture == 'resnet18':
        model, checkpoint = load_resnet(path, device)
        return model, checkpoint, GestureDataset
    if architecture == 'yolo26n-cls':
        from src.models.yolo import load_model, YoloGestureDataset
        model, checkpoint = load_model(path, device)
        return model, checkpoint, YoloGestureDataset
    raise ValueError(f'Unsupported architecture: {architecture}')


def metrics_from_predictions(predictions):
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    for row in predictions:
        matrix[CLASSES.index(row['label'])][CLASSES.index(row['predicted'])] += 1
    return classification_metrics(matrix)


def predict(model, dataset, device, batch_size=32):
    predictions, loss = [], 0.0
    with torch.inference_mode():
        for images, labels in DataLoader(dataset, batch_size=batch_size, num_workers=0):
            logits = model(images.to(device))
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite evaluation logits')
            loss += torch.nn.functional.cross_entropy(logits, labels.to(device), reduction='sum').item()
            probs = logits.softmax(1).cpu().tolist()
            offset = len(predictions)
            for index, probability in enumerate(probs):
                row = dataset.rows[offset + index]
                guess = max(range(len(CLASSES)), key=probability.__getitem__)
                predictions.append(dict(image_path=row['image_path'], label=row['label'],
                    predicted=CLASSES[guess], confidence=probability[guess],
                    **{f'p_{label}': probability[i] for i, label in enumerate(CLASSES)}))
    result = metrics_from_predictions(predictions)
    result['loss'] = loss / len(predictions)
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest-dir', type=Path, default=Path('data/processed/dataset-v4'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--limit-per-class', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Evaluation output already exists')
    if args.threads < 1 or args.limit_per_class < 0:
        parser.error('Invalid thread/sample limit')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    model, checkpoint, dataset_class = load_classifier(args.checkpoint, device)
    manifest_sha = digest(args.manifest_dir / 'manifest.csv')
    if manifest_sha != checkpoint['config']['manifest_sha256']:
        parser.error('Evaluation differs from the frozen training dataset')
    metadata = json.loads((args.manifest_dir / 'metadata.json').read_text())
    for name, expected in metadata['sha256'].items():
        if digest(args.manifest_dir / name) != expected:
            parser.error(f'Manifest checksum mismatch: {name}')
    rows_by_source = {source: load_rows(args.manifest_dir, source, args.split, args.limit_per_class)
                      for source in ('hagrid', 'custom')}
    for rows in rows_by_source.values():
        for row in rows:
            if digest(contained_path(args.data_root, row['image_path'])) != row['sha256']:
                raise ValueError(f'Image checksum mismatch: {row["image_path"]}')
    args.output.mkdir(parents=True)
    results, all_predictions = {}, {}
    for source, rows in rows_by_source.items():
        name = f'{source}-{args.split}'
        results[name], predictions = predict(model, dataset_class(args.data_root, rows), device)
        all_predictions[source] = predictions
        write_csv(args.output / f'{name}-predictions.csv', predictions, tuple(predictions[0]))
        print(f'{name}: accuracy={results[name]["accuracy"]:.6f}, '
              f'macro F1={results[name]["macro_f1"]:.6f}', flush=True)
    results[f'combined-{args.split}'] = combine_metrics(list(results.values()))
    for cohort in ('previous', 'added'):
        path = args.manifest_dir / f'custom_{cohort}_{args.split}.csv'
        if path.exists():
            with path.open(newline='') as file:
                names = {row['image_path'] for row in csv.DictReader(file)}
            subset = [p for p in all_predictions['custom'] if p['image_path'] in names]
            if subset:
                results[f'custom-{cohort}-{args.split}'] = metrics_from_predictions(subset)
    report = dict(architecture=checkpoint.get('architecture', 'resnet18'), classes=list(CLASSES),
        checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
        epoch=checkpoint['epoch'], manifest_sha256=manifest_sha, split=args.split,
        pipeline_check_only=bool(args.limit_per_class or checkpoint['config']['pipeline_check_only']),
        parameter_count=sum(p.numel() for p in model.parameters()),
        parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
        checkpoint_bytes=args.checkpoint.stat().st_size,
        environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                         torchvision=str(torchvision.__version__), pillow=PIL.__version__, device=args.device),
        cohorts=results,
        custom_participant_note='Two people captured under shared P001 ID; identities not recorded per image. '
                                'Mixed-session/capture-group evaluation; not person-disjoint.',
        metric_note='Unthresholded per-image argmax predictions; not live command success rates.')
    write_json(args.output / 'metrics.json', report)
    class_rows = [dict(cohort=cohort, label=label, **scores) for cohort, result in results.items()
                  for label, scores in result['per_class'].items()]
    write_csv(args.output / 'per-class.csv', class_rows, tuple(class_rows[0]))
    print(f'Evaluation saved to {args.output}', flush=True)


if __name__ == '__main__':
    main()
