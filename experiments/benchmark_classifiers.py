"""CPU batch-one latency for report comparison; never opens the webcam or VLC.

AI assistance: developed with OpenAI Codex. Model-only and preprocessing plus
inference timings are separate; neither is a measured live-camera frame rate.
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torchvision

from experiments.evaluate_comparison import load_classifier
from src.data.dataset import load_rows
from src.data.manifest import contained_path, write_json


def summarize(values):
    return dict(mean_ms=float(np.mean(values)), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), min_ms=min(values), max_ms=max(values),
                samples=len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest-dir', type=Path, default=Path('data/processed/dataset-v4'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or min(args.threads, args.warmup, args.iterations, args.rounds) < 1:
        parser.error('Output must be new and all counts positive')
    torch.set_num_threads(args.threads)
    rows = load_rows(args.manifest_dir, 'custom', 'val', limit_per_class=1)
    images = []
    for row in rows:
        with Image.open(contained_path(args.data_root, row['image_path'])) as image:
            images.append(ImageOps.exif_transpose(image).convert('RGB').copy())
    models = []
    for path in args.checkpoint:
        model, checkpoint, dataset = load_classifier(path, torch.device('cpu'))
        transform = dataset(args.data_root, rows).transform
        models.append(dict(model=model, transform=transform, tensors=[transform(im).unsqueeze(0) for im in images],
                           checkpoint=str(path), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           architecture=checkpoint.get('architecture', 'resnet18'), epoch=checkpoint['epoch'],
                           parameters=sum(p.numel() for p in model.parameters()),
                           parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                           model_only_ms=[], preprocessing_and_inference_ms=[]))
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        for round_index in range(args.rounds):
            for item in models[::1 if round_index % 2 == 0 else -1]:
                model, transform, tensors = item['model'], item['transform'], item['tensors']
                for i in range(args.warmup):
                    model(tensors[i % len(tensors)]).softmax(1).argmax(1).item()
                for i in range(args.iterations):
                    start = time.perf_counter()
                    model(tensors[i % len(tensors)])
                    item['model_only_ms'].append((time.perf_counter()-start)*1000)
                    start = time.perf_counter()
                    model(transform(images[i % len(images)]).unsqueeze(0)).softmax(1).argmax(1).item()
                    item['preprocessing_and_inference_ms'].append((time.perf_counter()-start)*1000)
                print(item['architecture'], 'round', round_index+1, 'complete', flush=True)
    cpu = platform.processor()
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        cpu = next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith('model name')), cpu)
    for item in models:
        for name in ('model', 'transform', 'tensors'):
            del item[name]
        item['model_only'] = summarize(item['model_only_ms'])
        item['preprocessing_and_inference'] = summarize(item['preprocessing_and_inference_ms'])
    result = dict(environment=dict(cpu=cpu, logical_cpus=os.cpu_count(), python=platform.python_version(),
        torch=str(torch.__version__), torchvision=str(torchvision.__version__), device='cpu',
        threads=torch.get_num_threads(), batch_size=1, dtype='float32', backend='PyTorch eager; unfused'),
        warmup_per_round=args.warmup, iterations_per_round=args.iterations, rounds=args.rounds,
        input_cohort='One existing custom validation image per class, decoded into memory before timing.',
        timing_note='Model-only excludes preprocessing. Pipeline timing includes PIL letterboxing, tensor '
                    'conversion, model-specific normalization, forward pass, softmax and argmax. '
                    'Both exclude camera capture, JPEG decoding, rendering and VLC calls. Not live FPS.',
        manifest_sha256=hashlib.sha256((args.manifest_dir/'manifest.csv').read_bytes()).hexdigest(), models=models)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print('Benchmark saved:', args.output, flush=True)


if __name__ == '__main__':
    main()
