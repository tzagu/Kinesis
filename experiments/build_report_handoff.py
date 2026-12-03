"""Build shareable report tables, figures and evidence from saved experiment records.

AI assistance: developed with OpenAI Codex. Never trains models or edits frozen
datasets. Only generated files inside the requested output folder are refreshed.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/kinesis-report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.config import CLASSES
from src.models.metrics import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'resnet18_baseline_v3': 'baseline-full-dataset-v3-29033502',
    'resnet18_adapted_v3': 'adapted-full-dataset-v3-29037237',
    'resnet18_adapted_v4': 'adapted-full-dataset-v4-29061396',
}
NAMES = {'resnet18_baseline_v3': 'ResNet18 public baseline (v3)',
         'resnet18_adapted_v3': 'ResNet18 adapted (v3)',
         'resnet18_adapted_v4': 'ResNet18 adapted (v4)',
         'yolo26n_cls_v4': 'YOLO26n-cls adapted (v4)'}
CORRECTION = ('Custom data contains two people taking turns under the shared P001 ID. '
              'Person identity was not recorded per image. Frozen historical JSON files '
              'say one participant because they count IDs; do not repeat that as a human count. '
              'Custom splits mix sessions and are not person-disjoint.')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def validate_metrics(result):
    calculated = classification_metrics(result['confusion_matrix'])
    for key in ('images', 'accuracy', 'macro_f1', 'balanced_accuracy'):
        if not np.isclose(calculated[key], result[key], atol=1e-12, rtol=0):
            raise ValueError(f'Metric disagrees with confusion matrix: {key}')
    for label in CLASSES:
        for key, value in calculated['per_class'][label].items():
            if not np.isclose(value, result['per_class'][label][key], atol=1e-12, rtol=0):
                raise ValueError(f'Per-class metric mismatch: {label}/{key}')
    return calculated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/report_handoff')
    parser.add_argument('--yolo-run', type=Path, help='Downloaded full run with evaluation/metrics.json')
    parser.add_argument('--yolo-cpu-evaluation', type=Path, help='Independent local test evaluation to verify Nibi predictions')
    parser.add_argument('--benchmark', type=Path, default=ROOT / 'data/processed/test_results_v4/cpu-benchmark-resnet18.json')
    args = parser.parse_args()
    if args.yolo_cpu_evaluation and not args.yolo_run:
        parser.error('--yolo-cpu-evaluation requires --yolo-run')
    out = args.output.resolve()
    for folder in ('tables', 'figures', 'evidence'):
        (out / folder).mkdir(parents=True, exist_ok=True)
    evidence_index = []

    def evidence(source, name):
        target = out / 'evidence' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        evidence_index.append(dict(file=target.relative_to(out).as_posix(), sha256=digest(target),
                                   original=str(Path(source).relative_to(ROOT)) if Path(source).is_relative_to(ROOT) else str(source)))

    metadata = {}
    for version in ('v3', 'v4'):
        directory = ROOT / f'data/processed/dataset-{version}'
        metadata[version] = read(directory / 'metadata.json')
        for name, expected in metadata[version]['sha256'].items():
            if digest(directory / name) != expected:
                raise ValueError(f'Frozen dataset checksum mismatch: {version}/{name}')
        evidence(directory / 'metadata.json', f'dataset-{version}-metadata.json')
    manifest_sha = metadata['v4']['sha256']['manifest.csv']
    with (ROOT / 'data/processed/dataset-v4/manifest.csv').open(newline='') as file:
        manifest = list(csv.DictReader(file))
    # Check that the aggregate records match the actual frozen partition.
    count = Counter((r['source'], r['split'], r['label']) for r in manifest)
    for source in ('hagrid', 'custom'):
        for split in ('train', 'val', 'test'):
            for label in CLASSES:
                assert count[source, split, label] == metadata['v4']['summary'][source][split]['classes'][label]
    for field, source in [('participant_id', 'hagrid'), ('split_group', 'custom')]:
        sets = [{r[field] for r in manifest if r['source'] == source and r['split'] == split}
                for split in ('train', 'val', 'test')]
        assert not any(sets[i] & sets[j] for i in range(3) for j in range(i+1, 3))

    dataset_rows, class_counts = [], []
    for version, meta in metadata.items():
        for source in ('hagrid', 'custom', 'combined'):
            for split in ('train', 'val', 'test'):
                item = meta['summary'][source][split]
                dataset_rows.append(dict(dataset=version, source=source, split=split, images=item['images']))
                for label in CLASSES:
                    class_counts.append(dict(dataset=version, source=source, split=split, label=label,
                                             images=item['classes'][label]))
    write_csv(out / 'tables/dataset-sizes.csv', dataset_rows)
    write_csv(out / 'tables/dataset-class-counts.csv', class_counts)
    write_csv(out / 'tables/custom-sessions.csv', [dict(session=session, **counts,
              total=sum(counts.values())) for session, counts in metadata['v4']['custom_session_counts'].items()])
    write_csv(out / 'tables/gesture-mapping.csv', [dict(class_id=i, label=label,
              public_labels=', '.join(k for k, v in metadata['v4']['hagrid_mapping'].items() if v == label)
              or 'unsupported public gestures',
              custom_pose=['neutral / hands lowered', 'thumbs up', 'open palm', 'peace / two raised fingers',
                           'one raised index finger', 'finger to lips', 'OK sign'][i])
              for i, label in enumerate(CLASSES)])

    v3path = ROOT / 'data/processed/test_results_v3/comparison.json'
    v4path = ROOT / 'data/processed/test_results_v4/comparison.json'
    v3, v4 = read(v3path), read(v4path)
    evidence(v3path, 'resnet-v3-comparison.json')
    evidence(v4path, 'resnet-v4-comparison.json')
    results = []
    for key, model in v3['models'].items():
        for cohort, metric in model['test'].items():
            results.append((f'resnet18_{key}_v3', 'v3', f'{cohort}-test', metric))
    aliases = {'custom-all-test': 'custom-test', 'combined-all-test': 'combined-test'}
    for version, model in v4['models'].items():
        for cohort, metric in model['test'].items():
            results.append((f'resnet18_adapted_{version}', 'v4', aliases.get(cohort, cohort), metric))
    runs = {key: ROOT / 'checkpoints' / run for key, run in RUNS.items()}
    cpu_verification = None
    if args.yolo_run:
        path = args.yolo_run.resolve()
        yolo = read(path / 'evaluation/metrics.json')
        if (yolo['architecture'] != 'yolo26n-cls' or yolo['classes'] != list(CLASSES) or yolo['pipeline_check_only'] or
                yolo['split'] != 'test' or yolo['manifest_sha256'] != manifest_sha or
                digest(path / 'best.pt') != yolo['checkpoint_sha256']):
            raise ValueError('YOLO result is not the expected full v4 test evaluation')
        for source in ('hagrid', 'custom'):
            with (path / f'evaluation/{source}-test-predictions.csv').open(newline='') as file:
                predictions = list(csv.DictReader(file))
            expected = {r['image_path']: r['label'] for r in manifest if r['source'] == source and r['split'] == 'test'}
            assert len(predictions) == len(expected)
            assert {r['image_path']: r['label'] for r in predictions} == expected
            matrix = np.zeros((7, 7), dtype=int)
            for row in predictions:
                probabilities = [float(row[f'p_{label}']) for label in CLASSES]
                assert all(np.isfinite(probabilities)) and all(0 <= p <= 1 for p in probabilities)
                assert np.isclose(sum(probabilities), 1, rtol=0, atol=1e-5)
                assert CLASSES[int(np.argmax(probabilities))] == row['predicted']
                assert np.isclose(float(row['confidence']), max(probabilities), rtol=0, atol=1e-7)
                matrix[CLASSES.index(row['label']), CLASSES.index(row['predicted'])] += 1
            assert matrix.tolist() == yolo['cohorts'][f'{source}-test']['confusion_matrix']
        for cohort in ('previous', 'added'):
            with (ROOT / f'data/processed/dataset-v4/custom_{cohort}_test.csv').open(newline='') as file:
                names = {r['image_path'] for r in csv.DictReader(file)}
            matrix = np.zeros((7, 7), dtype=int)
            for row in predictions:  # The last source above is the complete custom set.
                if row['image_path'] in names:
                    matrix[CLASSES.index(row['label']), CLASSES.index(row['predicted'])] += 1
            assert matrix.tolist() == yolo['cohorts'][f'custom-{cohort}-test']['confusion_matrix']
        assert (np.array(yolo['cohorts']['hagrid-test']['confusion_matrix']) +
                np.array(yolo['cohorts']['custom-test']['confusion_matrix'])).tolist() == yolo['cohorts']['combined-test']['confusion_matrix']
        if args.yolo_cpu_evaluation:
            cpu_path = args.yolo_cpu_evaluation.resolve()
            cpu = read(cpu_path / 'metrics.json')
            for key in ('architecture', 'classes', 'checkpoint_sha256', 'epoch', 'manifest_sha256', 'split', 'pipeline_check_only'):
                assert cpu[key] == yolo[key], f'CPU verification mismatch: {key}'
            assert cpu['environment'] == v4['environment'], 'CPU evaluation must match the recorded ResNet environment'
            checks = []
            for source in ('hagrid', 'custom'):
                maps = []
                for directory in (path / 'evaluation', cpu_path):
                    with (directory / f'{source}-test-predictions.csv').open(newline='') as file:
                        rows = list(csv.DictReader(file))
                        mapping = {r['image_path']: r for r in rows}
                        assert len(mapping) == len(rows)
                        maps.append(mapping)
                cluster, local = maps
                assert cluster.keys() == local.keys()
                assert all(cluster[n]['label'] == local[n]['label'] for n in cluster)
                differences = sum(cluster[n]['predicted'] != local[n]['predicted'] for n in cluster)
                matrix = np.zeros((7, 7), dtype=int)
                for row in local.values():
                    probabilities = [float(row[f'p_{label}']) for label in CLASSES]
                    assert all(np.isfinite(probabilities)) and all(0 <= p <= 1 for p in probabilities)
                    assert np.isclose(sum(probabilities), 1, rtol=0, atol=1e-5)
                    assert CLASSES[int(np.argmax(probabilities))] == row['predicted']
                    matrix[CLASSES.index(row['label']), CLASSES.index(row['predicted'])] += 1
                assert matrix.tolist() == cpu['cohorts'][f'{source}-test']['confusion_matrix']
                checks.append(dict(source=source, images=len(cluster), changed_predictions=differences,
                     corrected_predictions=sum(cluster[n]['predicted'] != cluster[n]['label'] and local[n]['predicted'] == local[n]['label'] for n in cluster),
                     regressed_predictions=sum(cluster[n]['predicted'] == cluster[n]['label'] and local[n]['predicted'] != local[n]['label'] for n in cluster),
                     maximum_probability_difference=max(abs(float(cluster[n][f'p_{c}'])-float(local[n][f'p_{c}']))
                                                        for n in cluster for c in CLASSES)))
            for cohort in yolo['cohorts']:
                validate_metrics(cpu['cohorts'][cohort])
                assert cpu['cohorts'][cohort]['images'] == yolo['cohorts'][cohort]['images']
            cpu_verification = dict(checkpoint_sha256=yolo['checkpoint_sha256'], manifest_sha256=manifest_sha,
                cluster_environment=yolo['environment'], local_environment=cpu['environment'],
                cohorts=checks, all_test_labels_match=not any(c['changed_predictions'] for c in checks),
                report_metric_source='local CPU evaluation, matching the ResNet evaluation environment',
                note='CPU and Nibi predictions were compared per image. Backend and library versions differ; '
                     'a single cause of numerical differences was not isolated. No retraining or selection changes.')
            evidence(cpu_path / 'metrics.json', 'yolo-v4-cpu-evaluation.json')
            verification_path = out / 'evidence/yolo-cpu-verification.json'
            verification_path.write_text(json.dumps(cpu_verification, indent=2) + '\n')
            evidence_index.append(dict(file='evidence/yolo-cpu-verification.json', sha256=digest(verification_path),
                                       original='Derived from Nibi and local evaluation prediction CSVs by this generator'))
            # Use the same local CPU evaluation environment as the ResNet records.
            # Preserve the original Nibi evaluation as separate, immutable evidence.
            yolo = cpu
        for cohort, metric in yolo['cohorts'].items():
            results.append(('yolo26n_cls_v4', 'v4', cohort, metric))
        runs['yolo26n_cls_v4'] = path
        evidence(path / 'evaluation/metrics.json', 'yolo-v4-evaluation.json')
        if (path / 'environment.lock.txt').exists():
            evidence(path / 'environment.lock.txt', 'yolo-environment.lock.txt')
        if (path / 'modules.txt').exists():
            evidence(path / 'modules.txt', 'yolo-modules.txt')

    metric_rows, per_class, matrix_rows = [], [], []
    for key, version, cohort, metric in results:
        computed = validate_metrics(metric)
        metric_rows.append(dict(model=key, evaluation_dataset=version, cohort=cohort,
             images=computed['images'], correct=sum(metric['confusion_matrix'][i][i] for i in range(7)),
             accuracy=computed['accuracy'], macro_precision=np.mean([p['precision'] for p in computed['per_class'].values()]),
             macro_recall=computed['balanced_accuracy'], macro_f1=computed['macro_f1']))
        for label in CLASSES:
            per_class.append(dict(model=key, evaluation_dataset=version, cohort=cohort, label=label,
                                  **computed['per_class'][label]))
        for i, label in enumerate(CLASSES):
            for j, predicted in enumerate(CLASSES):
                matrix_rows.append(dict(model=key, evaluation_dataset=version, cohort=cohort,
                     true_label=label, predicted_label=predicted, images=metric['confusion_matrix'][i][j]))
    write_csv(out / 'tables/test-metrics.csv', metric_rows)
    write_csv(out / 'tables/test-per-class.csv', per_class)
    write_csv(out / 'tables/confusion-matrices.csv', matrix_rows)

    histories, run_rows, curves = {}, [], []
    for key, directory in runs.items():
        config, summary = read(directory / 'config.json'), read(directory / 'summary.json')
        history = [json.loads(line) for line in (directory / 'history.jsonl').read_text().splitlines()]
        histories[key] = history
        assert not summary['pipeline_check_only']
        selected = max(history, key=lambda row: row['selection_score'])
        assert selected['epoch'] == summary['best_epoch']
        assert np.isclose(selected['selection_score'], summary['best_validation_score'], rtol=0, atol=1e-12)
        expected_sha = (v3['models']['baseline']['checkpoint_sha256'] if key == 'resnet18_baseline_v3' else
                        v4['models']['v3']['checkpoint_sha256'] if key == 'resnet18_adapted_v3' else
                        v4['models']['v4']['checkpoint_sha256'] if key == 'resnet18_adapted_v4' else yolo['checkpoint_sha256'])
        assert digest(directory / 'best.pt') == expected_sha
        for name in ('config.json', 'history.jsonl', 'summary.json'):
            evidence(directory / name, f'{key}/{name}')
        run_rows.append(dict(model=key, job_id=config['slurm_job_id'], seed=config['seed'],
             selected_epoch=summary['best_epoch'], epochs_completed=summary['epochs_completed'],
             validation_macro_f1_public=selected['validation']['hagrid']['macro_f1'],
             validation_macro_f1_custom=selected['validation']['custom']['macro_f1'],
             selection_score=summary['best_validation_score'], training_loop_seconds=summary['elapsed_seconds'],
             peak_torch_gpu_allocated_bytes=summary['peak_gpu_memory_bytes'],
             parameters=config.get('parameter_count', 11180103), checkpoint_bytes=(directory / 'best.pt').stat().st_size,
             checkpoint_sha256=expected_sha, training_manifest_sha256=config['manifest_sha256']))
        for row in history:
            curves.append(dict(model=key, epoch=row['epoch'], training_loss=row['train_loss'],
                  public_val_macro_f1=row['validation']['hagrid']['macro_f1'],
                  custom_val_macro_f1=row['validation']['custom']['macro_f1'],
                  combined_val_macro_f1=row['validation']['combined']['macro_f1'],
                  selection_score=row['selection_score'], elapsed_seconds=row['elapsed_seconds']))
    write_csv(out / 'tables/training-runs.csv', run_rows)
    write_csv(out / 'tables/training-curves.csv', curves)

    benchmark = read(args.benchmark) if args.benchmark.exists() else None
    latency = []
    if benchmark:
        assert benchmark['manifest_sha256'] == manifest_sha
        for model in benchmark['models']:
            if model['checkpoint_sha256'] not in {r['checkpoint_sha256'] for r in run_rows}:
                raise ValueError('Benchmark contains a different checkpoint')
            for scope in ('model_only', 'preprocessing_and_inference'):
                latency.append(dict(architecture=model['architecture'], scope=scope, **model[scope]))
        evidence(args.benchmark.resolve(), 'cpu-benchmark.json')
    write_csv(out / 'tables/cpu-latency.csv', latency)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 220, 'svg.fonttype': 'none'})
    captions = []

    def save(fig, name, caption):
        fig.savefig(out / f'figures/{name}.png', bbox_inches='tight')
        fig.savefig(out / f'figures/{name}.svg', bbox_inches='tight')
        plt.close(fig)
        captions.append((name, caption))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout='constrained')
    for axis, source, title in zip(axes, ('hagrid', 'custom'), ('HaGRID subset', 'Custom captures')):
        bottom = np.zeros(7)
        for split, color in zip(('train', 'val', 'test'), ('#246488', '#e5a23e', '#63a58c')):
            values = [metadata['v4']['summary'][source][split]['classes'][c] for c in CLASSES]
            axis.bar(CLASSES, values, bottom=bottom, color=color, label=split)
            bottom += values
        axis.set(title=title, ylabel='Images')
        axis.tick_params(axis='x', rotation=35)
        axis.legend(frameon=False)
    save(fig, 'dataset-v4', 'Final dataset counts by class and split. The two panels use different vertical scales. '
         'All curated custom images are retained; class balancing occurs through training sampling.')

    for key, history in histories.items():
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout='constrained')
        epochs = [r['epoch'] for r in history]
        axes[0].plot(epochs, [r['train_loss'] for r in history], color='#246488')
        axes[0].set(xlabel='Epoch', ylabel='Cross-entropy', title='Training loss')
        for source, color in zip(('hagrid', 'custom'), ('#246488', '#e5a23e')):
            axes[1].plot(epochs, [r['validation'][source]['macro_f1'] for r in history], label=source, color=color)
        axes[1].plot(epochs, [r['selection_score'] for r in history], '--', color='#444444', label='Selection mean')
        best = next(r['selected_epoch'] for r in run_rows if r['model'] == key)
        axes[1].axvline(best, color='#777777', linestyle=':', label=f'Selected: {best}')
        axes[1].set(xlabel='Epoch', ylabel='Validation macro F1', ylim=(0, 1.02))
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle(NAMES[key])
        save(fig, f'learning-{key}', f'{NAMES[key]} training and validation history. The checkpoint is selected by '
             'the arithmetic mean of public and custom validation macro F1. Test performance does not select epochs.')

    for key in ('resnet18_adapted_v4', 'yolo26n_cls_v4'):
        if key not in runs:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), layout='constrained')
        for axis, cohort, title in zip(axes, ('hagrid-test', 'custom-test'), ('HaGRID test', 'Custom test')):
            metric = next(m for k, v, c, m in results if k == key and v == 'v4' and c == cohort)
            matrix = np.array(metric['confusion_matrix'])
            percentages = matrix / matrix.sum(axis=1, keepdims=True) * 100
            axis.imshow(percentages, cmap='Blues', vmin=0, vmax=100)
            for i in range(7):
                for j in range(7):
                    axis.text(j, i, f'{matrix[i,j]}\n{percentages[i,j]:.0f}%', ha='center', va='center',
                              fontsize=7.5, color='white' if percentages[i,j] > 55 else '#17232e')
            axis.set(xticks=range(7), yticks=range(7), xticklabels=CLASSES, yticklabels=CLASSES,
                     xlabel='Predicted class', ylabel='True class', title=f'{title} (n={metric["images"]:,})')
            axis.tick_params(axis='x', rotation=40)
        fig.suptitle(NAMES[key])
        save(fig, f'confusion-{key}', f'{NAMES[key]} test confusion matrices. Rows are true labels; columns are predictions. '
             'Cells show image counts and row percentages; colors use the same 0–100% scale. These are unthresholded image predictions.')

    def comparison_plot(name, keys, version, cohorts, labels, caption):
        fig, axis = plt.subplots(figsize=(9, 4.2), layout='constrained')
        x = np.arange(len(cohorts)); width = .7 / len(keys)
        for i, key in enumerate(keys):
            values = [100 * next(r['macro_f1'] for r in metric_rows if r['model'] == key and
                      r['evaluation_dataset'] == version and r['cohort'] == c) for c in cohorts]
            bars = axis.bar(x + (i - (len(keys)-1)/2)*width, values, width,
                            color=('#246488', '#e5a23e')[i], label=NAMES[key])
            axis.bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
        axis.set(xticks=x, xticklabels=labels, ylabel='Test macro F1 (%)', ylim=(0, 110))
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.12), frameon=False, ncol=2, fontsize=8)
        save(fig, name, caption)

    comparison_plot('custom-data-ablation-v3', ('resnet18_baseline_v3', 'resnet18_adapted_v3'), 'v3',
        ('hagrid-test', 'custom-test', 'combined-test'), ('Public (4,787)', 'Custom (107)', 'Pooled (4,894)'),
        'Public-only training versus custom-adapted ResNet18 on identical v3 test splits. Both models select '
        'checkpoints using public and custom validation. This comparison isolates the training-data strategy within a single seed.')
    comparison_plot('additional-captures-v4', ('resnet18_adapted_v3', 'resnet18_adapted_v4'), 'v4',
        ('custom-previous-test', 'custom-added-test', 'custom-test', 'hagrid-test'),
        ('Earlier custom (107)', 'Added custom (131)', 'All custom (238)', 'Public (4,787)'),
        'v3 and v4 adapted ResNet18 evaluated on identical cohorts. Added custom images improve results on the new capture '
        'conditions, with a small regression on earlier custom and public images. Added-test images come from a session also present in training.')
    if args.yolo_run:
        comparison_plot('resnet-vs-yolo-v4', ('resnet18_adapted_v4', 'yolo26n_cls_v4'), 'v4',
            ('hagrid-test', 'custom-test', 'combined-test'), ('Public (4,787)', 'Custom (238)', 'Pooled (5,025)'),
            'ResNet18 and YOLO26n classification under the same Kinesis training recipe and v4 test partitions. '
            'Both start with ImageNet weights. This compares two selected models, not extensively tuned architecture families.')
        paired = {m['architecture']: m for m in benchmark['models']} if benchmark else {}
        if {'resnet18', 'yolo26n-cls'} <= paired.keys():
            fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), layout='constrained')
            run_pair = [next(r for r in run_rows if r['model'] == k)
                        for k in ('resnet18_adapted_v4', 'yolo26n_cls_v4')]
            scopes = [([r['parameters']/1e6 for r in run_pair], 'Parameters (millions)'),
                      ([r['peak_torch_gpu_allocated_bytes']/2**20 for r in run_pair], 'Peak GPU allocation (MiB)'),
                      ([paired[a]['preprocessing_and_inference']['median_ms'] for a in ('resnet18', 'yolo26n-cls')],
                       'Median CPU pipeline (ms)')]
            for axis, (values, title) in zip(axes, scopes):
                bars = axis.bar(('ResNet18', 'YOLO26n-cls'), values, color=('#246488', '#e5a23e'))
                axis.bar_label(bars, fmt='%.2f', padding=3, fontsize=9)
                axis.set(title=title, ylim=(0, max(values)*1.18))
            save(fig, 'model-resource-comparison', 'Resource comparison of the final v4 models. GPU allocation is the peak '
                 'PyTorch-allocated tensor memory during training, not reserved or total GPU memory. CPU pipeline latency '
                 'includes preprocessing and classification, excludes camera/display/VLC, and uses the same paired benchmark session.')

    final_keys = ['resnet18_adapted_v4'] + (['yolo26n_cls_v4'] if args.yolo_run else [])
    final_rows = [r for r in metric_rows if r['model'] in final_keys and r['evaluation_dataset'] == 'v4'
                  and r['cohort'] in ('hagrid-test', 'custom-test', 'combined-test')]
    final_rows.sort(key=lambda r: (final_keys.index(r['model']),
                                  ('hagrid-test', 'custom-test', 'combined-test').index(r['cohort'])))
    results_text = '# Verified results for the report\n\nGenerated from saved evidence; edit the final report, not this generated file.\n\n'
    results_text += ('**YOLO full training and test results included.**\n\n' if args.yolo_run else
                     '**YOLO results pending. Training is prepared; no full YOLO run has been imported.**\n\n')
    results_text += CORRECTION + '\n\n## Final model test metrics\n\n'
    results_text += table(['Model', 'Test cohort', 'N', 'Correct', 'Accuracy %', 'Macro P %', 'Macro R %', 'Macro F1 %'],
        [[NAMES[r['model']], r['cohort'], r['images'], r['correct']] +
         [f'{100*r[k]:.2f}' for k in ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')] for r in final_rows])
    results_text += '\n\nAll scores use the selected checkpoint and per-image argmax, without the live confidence or temporal gate. '
    results_text += 'Public and custom cohorts should be reported separately: public images account for 95.26% of the pooled test set.\n\n'
    if cpu_verification:
        changed = sum(c['changed_predictions'] for c in cpu_verification['cohorts'])
        results_text += (f'**The comparison table uses the local CPU evaluation for both models.** An independent YOLO '
            f'reload evaluated all 5,025 test images using Python/Torch/torchvision/Pillow versions matching the saved '
            f'ResNet evaluation. {changed} predicted labels differed from the original Nibi evaluation. '
            'The per-source counts are recorded below. Backend and library versions differ; the specific cause of '
            'the numerical changes was not isolated. The checkpoint, images and class labels were unchanged.\n\n')
        results_text += table(['Source', 'Images', 'Changed labels', 'Corrected', 'Regressed'],
            [[c['source'], c['images'], c['changed_predictions'], c['corrected_predictions'], c['regressed_predictions']]
             for c in cpu_verification['cohorts']]) + '\n\n'
        original = read(args.yolo_run.resolve() / 'evaluation/metrics.json')
        results_text += table(['YOLO evaluation', 'Public accuracy %', 'Public macro F1 %', 'Custom accuracy %', 'Custom macro F1 %'],
            [[label] + [f'{100*record["cohorts"][cohort][score]:.2f}' for cohort in ('hagrid-test', 'custom-test')
                         for score in ('accuracy', 'macro_f1')]
             for label, record in (('Nibi CUDA (archived)', original), ('Local CPU (report)', yolo))]) + '\n\n'
        results_text += ('See `evidence/yolo-cpu-verification.json`, `yolo-v4-evaluation.json` (Nibi), and '
                         '`yolo-v4-cpu-evaluation.json` (final report metrics).\n\n')
    if args.yolo_run:
        rrun, yrun = (next(r for r in run_rows if r['model'] == k)
                      for k in ('resnet18_adapted_v4', 'yolo26n_cls_v4'))
        resource_rows = [dict(measure='Trainable parameters', unit='count', resnet18=rrun['parameters'], yolo26n_cls=yrun['parameters']),
            dict(measure='Float32 parameters only', unit='MiB', resnet18=rrun['parameters']*4/2**20, yolo26n_cls=yrun['parameters']*4/2**20),
            dict(measure='Training checkpoint on disk (includes optimizer)', unit='MiB', resnet18=rrun['checkpoint_bytes']/2**20, yolo26n_cls=yrun['checkpoint_bytes']/2**20),
            dict(measure='Peak allocated GPU tensor memory', unit='MiB', resnet18=rrun['peak_torch_gpu_allocated_bytes']/2**20, yolo26n_cls=yrun['peak_torch_gpu_allocated_bytes']/2**20),
            dict(measure='Full training loop', unit='minutes', resnet18=rrun['training_loop_seconds']/60, yolo26n_cls=yrun['training_loop_seconds']/60)]
        if {'resnet18', 'yolo26n-cls'} <= paired.keys():
            for scope in ('model_only', 'preprocessing_and_inference'):
                for statistic in ('median_ms', 'p95_ms'):
                    resource_rows.append(dict(measure=f'{scope}: {statistic}', unit='ms',
                        resnet18=paired['resnet18'][scope][statistic], yolo26n_cls=paired['yolo26n-cls'][scope][statistic]))
        write_csv(out / 'tables/model-resource-comparison.csv', resource_rows)
        results_text += '## ResNet versus YOLO: interpretation\n\n'
        for cohort in ('hagrid-test', 'custom-test', 'combined-test'):
            pair = [next(r for r in final_rows if r['model'] == key and r['cohort'] == cohort) for key in final_keys]
            results_text += (f'- {cohort}: ResNet macro F1 {pair[0]["macro_f1"]*100:.2f}% versus YOLO '
                f'{pair[1]["macro_f1"]*100:.2f}% (ResNet minus YOLO: {(pair[0]["macro_f1"]-pair[1]["macro_f1"])*100:.2f} percentage points).\n')
        results_text += '\n' + table(['Resource / timing', 'Unit', 'ResNet18', 'YOLO26n-cls'],
            [[r['measure'], r['unit'], f'{r["resnet18"]:,.2f}', f'{r["yolo26n_cls"]:,.2f}'] for r in resource_rows]) + '\n\n'
        results_text += (f'YOLO has {100*(1-yrun["parameters"]/rrun["parameters"]):.2f}% fewer parameters '
            'and uses less peak allocated GPU tensor memory, but its training loop took slightly longer in these runs. ')
        if {'resnet18', 'yolo26n-cls'} <= paired.keys():
            ratio = paired['resnet18']['preprocessing_and_inference']['median_ms']/paired['yolo26n-cls']['preprocessing_and_inference']['median_ms']
            results_text += f'ResNet took {ratio:.2f} times as long as YOLO at the median for CPU preprocessing plus inference. '
        results_text += ('The tested configurations therefore show an accuracy/resource tradeoff. Keep the working ResNet18 '
            'application for the demonstration: it has the higher measured test accuracy and is already integrated with VLC. '
            'This is one seed and one shared training recipe, not a claim that all ResNets outperform all YOLO models. '
            'YOLO did not receive an architecture-specific hyperparameter search or its default training recipe.\n\n')
    results_text += '## Final model per-class results\n\n'
    for key in final_keys:
        for cohort in ('hagrid-test', 'custom-test'):
            subset = [r for r in per_class if r['model'] == key and r['evaluation_dataset'] == 'v4' and r['cohort'] == cohort]
            results_text += f'### {NAMES[key]} — {cohort}\n\n' + table(
                ['Class', 'Support', 'Precision %', 'Recall %', 'F1 %'],
                [[r['label'], r['support']] + [f'{100*r[k]:.2f}' for k in ('precision', 'recall', 'f1')] for r in subset]) + '\n\n'
    results_text += ('The final ResNet makes 17 errors among 238 custom images. Its custom `previous` recall is '
        '35/38 (92.11%); on the added cohort it recognizes 21/21 previous gestures, versus 14/17 on the earlier '
        'cohort. The custom `next` class has the lowest recall (28/33, 84.85%). On the public set, `previous` '
        'recall is 238/301 (79.07%); 51 previous images are predicted idle. These image-level patterns do not '
        'establish live command reliability.\n\n')
    results_text += '## Training and checkpoint selection\n\n' + table(
        ['Model', 'Nibi job', 'Epoch selected / completed', 'Validation selection F1 %', 'Training loop min', 'Parameters'],
        [[NAMES[r['model']], r['job_id'], f'{r["selected_epoch"]} / {r["epochs_completed"]}',
          f'{100*r["selection_score"]:.2f}', f'{r["training_loop_seconds"]/60:.2f}', f'{r["parameters"]:,}'] for r in run_rows])
    results_text += '\n\nThe selection score is the mean of two validation macro F1 scores; it is not pooled accuracy or a test score. '
    results_text += 'Training time excludes scheduler wait, module loading and initial model setup. Checkpoint files include optimizer state, '
    results_text += 'so their disk size is not an inference-only model size. Peak GPU allocation is PyTorch tensor allocation, not total device memory.\n\n'
    results_text += '## Evidence for collecting custom data\n\n' + table(['Model', 'Evaluation partition', 'Cohort', 'Accuracy %', 'Macro F1 %'],
        [[NAMES[r['model']], r['evaluation_dataset'], r['cohort'], f'{100*r["accuracy"]:.2f}', f'{100*r["macro_f1"]:.2f}']
         for r in metric_rows if r['cohort'].startswith('custom') and r['model'] != 'yolo26n_cls_v4'])
    results_text += ('\n\nUse the v3 public-only versus adapted pair to discuss adding custom training data. '
        'Use the matched v4 cohorts to discuss the additional captures. Do not compare v3’s 107-image score '
        'with v4’s 238-image score as if the test population were unchanged. Improvements cannot be attributed '
        'solely to hand distance or image quality: both sample quantity and recording conditions changed.\n\n')
    results_text += '## CPU latency\n\n'
    if benchmark:
        results_text += table(['Architecture', 'Timing scope', 'Mean ms', 'Median ms', 'p95 ms', 'Samples'],
             [[r['architecture'], r['scope'], f'{r["mean_ms"]:.2f}', f'{r["median_ms"]:.2f}',
               f'{r["p95_ms"]:.2f}', r['samples']] for r in latency])
        results_text += '\n\nEnvironment: `' + json.dumps(benchmark['environment'], sort_keys=True) + '`.\n\n'
        results_text += benchmark['timing_note'] + f' Warm-up: {benchmark["warmup_per_round"]} iterations per round; {benchmark["rounds"]} rounds × {benchmark["iterations_per_round"]} measured samples. '
        results_text += 'Seven already decoded validation images (one per class) are cycled. Desktop load and thermal state can affect timing. '
        if len(benchmark['models']) < 2:
            results_text += '**A paired ResNet/YOLO CPU timing run is still pending. Do not infer a speed ranking yet.** '
        results_text += '\n\n'
    else:
        results_text += 'No timing evidence imported.\n\n'
    results_text += '## Figure captions\n\n' + '\n\n'.join(f'**{name}.** {caption}\n\n![{name}](figures/{name}.png)' for name, caption in captions)
    (out / 'RESULTS.md').write_text(results_text + '\n')
    write_csv(out / 'tables/figure-captions.csv', [dict(figure=name, caption=caption) for name, caption in captions])
    (out / 'evidence/READ_FIRST.txt').write_text(CORRECTION + '\n\nHistorical evidence is copied byte-for-byte, '
        'including outdated prose about the participant count. Metric values remain unchanged. Source-code SHA256 '
        'inside each training config records code at training time; later YOLO extensions legitimately change current source files. '
        'Do not claim the current tree is byte-identical to the older runs.\n')
    write_csv(out / 'evidence/INDEX.csv', evidence_index)
    (out / 'status.json').write_text(json.dumps(dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),
        yolo_test_results='included' if args.yolo_run else 'pending',
        paired_cpu_benchmark=bool(benchmark and len(benchmark['models']) == 2),
        yolo_cpu_comparison_complete=bool(cpu_verification),
        yolo_report_metric_source='local CPU' if cpu_verification else 'Nibi CUDA' if args.yolo_run else 'pending',
        manifest_sha256=manifest_sha, participant_correction=CORRECTION,
        generator_sha256=digest(__file__), metric_rows=len(metric_rows), figures=len(captions)), indent=2) + '\n')
    # A portable landing page: all links and figures stay within the shared folder.
    rows_html = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in
        [NAMES[r['model']], r['cohort'], r['images'], f'{100*r["accuracy"]:.2f}%', f'{100*r["macro_f1"]:.2f}%']) + '</tr>' for r in final_rows)
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Kinesis · Report evidence</title><style>body{font:17px/1.6 system-ui,sans-serif;color:#173147;background:#f7f8fa;max-width:1100px;margin:40px auto;padding:0 24px}h1{font-size:42px;line-height:1.15}a{color:#12608d}table{border-collapse:collapse;background:white;width:100%;font-size:15px}td,th{padding:10px;border-bottom:1px solid #dce2e8;text-align:left}.note{padding:20px;background:#e7eff6;border-left:4px solid #246488}figure{background:white;padding:24px;margin:24px 0}img{max-width:100%;height:auto}figcaption{font-size:15px}nav a{display:inline-block;margin-right:24px}footer{font-size:14px;color:#52626c}</style>
<p>ARTIFICIAL INTELLIGENCE · ASSIGNMENT 3</p><h1>Kinesis report evidence</h1>
<p>Webcam gestures → ResNet18 → confirmed commands → local VLC playlist</p>
<nav><a href="START_HERE.md">Writer’s guide</a><a href="METHODS.md">Methods</a><a href="RESULTS.md">All results</a><a href="REFERENCES.md">References</a><a href="tables/">CSV tables</a></nav>'''
    page += '<p class="note">' + ('YOLO test results are included.' if args.yolo_run else 'YOLO results are pending; the ResNet evidence is ready for writing.') + '</p>'
    page += '<h2>Final test results</h2><table><tr><th>Model</th><th>Cohort</th><th>N</th><th>Accuracy</th><th>Macro F1</th></tr>' + rows_html + '</table>'
    page += '<p>Image classification metrics, without temporal action gating. ' + html.escape(CORRECTION) + '</p>'
    for name, caption in captions:
        page += f'<figure><img src="figures/{name}.png" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
    page += '<footer>PNG and editable SVG figures, full-precision CSV tables, and hashed evidence are included. No captured images or model weights are included. Generated from saved runs; see status.json and evidence/INDEX.csv.</footer></html>'
    (out / 'index.html').write_text(page)
    print(f'Built {out}: {len(metric_rows)} metric rows, {len(captions)} figures. YOLO: {bool(args.yolo_run)}')


if __name__ == '__main__':
    main()
