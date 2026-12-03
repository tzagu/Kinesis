"""Append curated capture sessions without reshuffling an existing frozen dataset."""

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.config import CLASSES, HAGRID_MAPPING
from src.data.manifest import audit_custom, summarize, write_csv, write_json
from src.data.prepare_dataset import validate_splits
from src.data.prepare_mixed_dataset import (
    GROUP_FIELDS, RATIOS, SIMILARITY, SPLITS, assign_mixed_splits, capture_times,
    group_captures, read_csv,
)


def verify_custom_extension(original, current, removed, previous_excluded):
    """Permit new sessions and their curated deletions; keep previous inputs immutable."""
    previous = {row['image_path']: row for row in original}
    audited = {row['image_path']: row for row in current}
    missing = sorted(previous.keys() - audited.keys())
    if missing:
        raise ValueError(f'Previously retained custom images are missing: {missing[:5]}')
    for name, before in previous.items():
        for key, value in audited[name].items():
            if str(value) != str(before.get(key, '')):
                raise ValueError(f'Existing custom image changed: {name} ({key})')
    old_removed = {row['image_path'] for row in previous_excluded
                   if row['reason'] == 'curated_removal'}
    current_removed = {row['image_path'] for row in removed}
    if not old_removed.issubset(current_removed):
        raise ValueError('Previous curated removals were restored or their capture records changed')
    added = [row for row in current if row['image_path'] not in previous]
    if not added:
        raise ValueError('No new retained custom images found')
    old_sessions = {(row['participant_id'], row['session_id']) for row in original}
    if any((row['participant_id'], row['session_id']) in old_sessions for row in added):
        raise ValueError('New images must belong to new capture sessions')
    return added


def preserve_group_assignments(grouped, previous, seed):
    """Keep old rows fixed; new duplicates inherit the split of their existing group."""
    old = {row['image_path']: row for row in previous}
    groups = defaultdict(list)
    for row in grouped:
        groups[row['split_group']].append(row)
    free, anchored = [], []
    for members in groups.values():
        existing = [old[row['image_path']] for row in members if row['image_path'] in old]
        new = [row for row in members if row['image_path'] not in old]
        if existing:
            splits = {row['split'] for row in existing}
            old_groups = {row['split_group'] for row in existing}
            if len(splits) != 1 or len(old_groups) != 1:
                raise ValueError('A duplicate group bridges frozen groups or splits')
            for row in new:
                row['split'], row['split_group'] = next(iter(splits)), next(iter(old_groups))
                anchored.append(row)
        else:
            free.extend(new)
    if free:
        assign_mixed_splits(free, seed)
    # Return the original dictionaries verbatim, including their stable group IDs.
    return sorted(copy.deepcopy(previous) + free + anchored, key=lambda row: row['image_path'])


def build_extension(data_root, base, output, seed=42):
    data_root, base, output = Path(data_root), Path(base), Path(output)
    if output.exists():
        raise ValueError('Output already exists; choose a new version directory')
    metadata = json.loads((base / 'metadata.json').read_text())
    if metadata['classes'] != list(CLASSES) or metadata['hagrid_mapping'] != HAGRID_MAPPING:
        raise ValueError('Base dataset uses a different class order or gesture mapping')
    for filename, expected in metadata['sha256'].items():
        if hashlib.sha256((base / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Base dataset checksum mismatch: {filename}')
    if any(metadata.get('capture_grouping', {}).get(key) != value for key, value in SIMILARITY.items()):
        raise ValueError('Capture grouping settings differ from the frozen base dataset')
    original = read_csv(base / 'manifest.csv')
    validate_splits(original, custom_group_field='split_group')
    previous = [row for row in original if row['source'] == 'custom']
    public = [row for row in original if row['source'] == 'hagrid']
    current, removed, issues = audit_custom(data_root)
    if issues:
        raise ValueError('Custom audit failed: ' + '; '.join(issues[:20]))
    previous_excluded = read_csv(base / 'excluded.csv')
    added = verify_custom_extension(previous, current, removed, previous_excluded)
    added_names = {row['image_path'] for row in added}
    times = capture_times(data_root, current)
    grouped = sorted(copy.deepcopy(current), key=lambda row: row['image_path'])
    edges = group_captures(data_root, grouped, times)
    custom = preserve_group_assignments(grouped, previous, seed)
    rows = sorted(public + custom, key=lambda row: row['image_path'])
    validate_splits(rows, custom_group_field='split_group')
    excluded = sorted([row for row in previous_excluded if row['reason'] != 'curated_removal']
                      + removed, key=lambda row: row['image_path'])
    added = [row for row in custom if row['image_path'] in added_names]
    added_summary = {split: summarize([row for row in added if row['split'] == split]) for split in SPLITS}

    output.mkdir(parents=True)
    write_csv(output / 'manifest.csv', rows, GROUP_FIELDS)
    write_csv(output / 'excluded.csv', excluded, ('image_path', 'reason'))
    for split in SPLITS:
        name = f'hagrid_{split}.csv'
        (output / name).write_bytes((base / name).read_bytes())
        write_csv(output / f'custom_{split}.csv', [row for row in custom if row['split'] == split], GROUP_FIELDS)
        write_csv(output / f'combined_{split}.csv', [row for row in rows if row['split'] == split], GROUP_FIELDS)
        # Keep explicit comparison cohorts: the old test score must not be compared
        # directly with a score over a larger, changed custom test set.
        (output / f'custom_previous_{split}.csv').write_bytes((base / f'custom_{split}.csv').read_bytes())
        write_csv(output / f'custom_added_{split}.csv', [row for row in added if row['split'] == split], GROUP_FIELDS)
    write_csv(output / 'custom_group_members.csv', [dict(row, timestamp_utc=times[row['image_path']].isoformat())
              for row in custom], ('image_path', 'participant_id', 'session_id', 'label',
                                   'timestamp_utc', 'split_group', 'split'))
    write_csv(output / 'custom_group_edges.csv', edges, ('first', 'second', 'reason'))
    metadata.update({
        'schema_version': 3,
        'parent_dataset': base.name,
        'parent_manifest_sha256': hashlib.sha256((base / 'manifest.csv').read_bytes()).hexdigest(),
        'parent_splits_preserved': True,
        'custom_split_seed': seed,
        'custom_split': 'parent assignments fixed; new sessions split by capture group and class, target 70/15/15',
        'custom_split_ratios': dict(zip(SPLITS, RATIOS)),
        'added_custom_summary': added_summary,
        'added_custom_sessions': sorted({f"{row['participant_id']}/{row['session_id']}" for row in added}),
        'excluded': dict(Counter(row['reason'] for row in excluded)),
        'capture_grouping': dict(SIMILARITY, exact_duplicates='decoded RGB pixels',
                                 groups=len({row['split_group'] for row in custom}),
                                 edges_by_reason=dict(Counter(edge['reason'] for edge in edges))),
        'custom_session_counts': {session: dict(Counter(row['split'] for row in custom if row['session_id'] == session))
                                  for session in sorted({row['session_id'] for row in custom})},
        'summary': {source: {split: summarize([row for row in rows if row['split'] == split
                    and (source == 'combined' or row['source'] == source)]) for split in SPLITS}
                    for source in ('hagrid', 'custom', 'combined')},
        'sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(output.glob('*.csv'))},
        'limitations': list(dict.fromkeys(metadata.get('limitations', []) + [
            'New session capture groups are distributed across splits; the added test cohort is not a held-out session.',
            'Compare checkpoints on identical previous and added test cohorts, not on different pooled test sets.',
        ])),
    })
    write_json(output / 'metadata.json', metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--base', type=Path, default=Path('data/processed/dataset-v3'))
    parser.add_argument('--output', type=Path, default=Path('data/processed/dataset-v4'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((args.data_root / 'processed').resolve()):
        parser.error('Keep private manifests beneath the data root / processed directory')
    metadata = build_extension(args.data_root, args.base, args.output, args.seed)
    print(json.dumps({'custom': metadata['summary']['custom'], 'added': metadata['added_custom_summary'],
                      'sessions': metadata['custom_session_counts'], 'excluded': metadata['excluded']}, indent=2))
    print(f'Dataset written to {args.output}; existing images retain their original splits.')


if __name__ == '__main__':
    main()
