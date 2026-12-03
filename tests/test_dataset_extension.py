import csv
import hashlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from src.config import CLASSES, HAGRID_MAPPING
from src.data.extend_dataset import build_extension, preserve_group_assignments, verify_custom_extension
from src.data.manifest import audit_custom, write_csv, write_json
from src.data.prepare_mixed_dataset import GROUP_FIELDS, SIMILARITY, SPLITS, capture_times, group_captures, read_csv


class ExtensionAssignmentTests(unittest.TestCase):
    def test_new_copy_of_test_image_inherits_test_and_old_group_id(self):
        old = dict(image_path='old', split='test', split_group='frozen', label='play',
                   participant_id='P1', session_id='old-session')
        new = dict(image_path='new', split_group='recomputed', label='play',
                   participant_id='P1', session_id='new-session')
        grouped = [dict(old, split_group='recomputed'), new]
        result = {row['image_path']: row for row in preserve_group_assignments(grouped, [old], 42)}
        self.assertEqual(result['old'], old)
        self.assertEqual(result['new']['split'], 'test')
        self.assertEqual(result['new']['split_group'], 'frozen')

    def test_duplicate_bridge_cannot_move_old_test_into_training(self):
        previous = [dict(image_path=name, split=split, split_group=name)
                    for name, split in [('a', 'train'), ('b', 'test')]]
        grouped = [dict(row, split_group='joined') for row in previous]
        with self.assertRaisesRegex(ValueError, 'bridges frozen'):
            preserve_group_assignments(grouped, previous, 42)

    def test_changes_or_deletions_of_old_retained_images_are_rejected(self):
        previous = [dict(image_path='old', sha256='original', participant_id='P1', session_id='S1')]
        for current in ([], [dict(previous[0], sha256='changed')]):
            with self.assertRaises(ValueError):
                verify_custom_extension(previous, current, [], [])

    def test_restoring_curated_deletions_or_appending_to_old_sessions_is_rejected(self):
        previous = [dict(image_path='old', sha256='original', participant_id='P1', session_id='S1')]
        current = previous + [dict(image_path='new', sha256='new', participant_id='P1', session_id='S1')]
        with self.assertRaisesRegex(ValueError, 'new capture sessions'):
            verify_custom_extension(previous, current, [], [])
        with self.assertRaisesRegex(ValueError, 'curated removals'):
            verify_custom_extension(previous, current, [], [dict(image_path='deleted', reason='curated_removal')])


class ExtensionBuildTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.base = self.root / 'processed/dataset-v3'
        self.base.mkdir(parents=True)
        self.output = self.root / 'processed/dataset-v4'
        self.image_number = 0
        for split in SPLITS:
            self.capture(f'old-{split}', 1)
        old, _, _ = audit_custom(self.root)
        self.times = capture_times(self.root, old)
        group_captures(self.root, old, self.times)
        for row in old:
            row['split'] = row['session_id'].removeprefix('old-')
        public = []
        for split in SPLITS:
            for label in CLASSES:
                name = f'public/{split}/{label}.png'
                public.append(dict(image_path=name, source='hagrid', label=label,
                                   class_id=CLASSES.index(label), participant_id=split,
                                   session_id='', split=split, split_group='', sha256=name))
        self.original = sorted(public + old, key=lambda row: row['image_path'])
        write_csv(self.base / 'manifest.csv', self.original, GROUP_FIELDS)
        write_csv(self.base / 'excluded.csv', [], ('image_path', 'reason'))
        for split in SPLITS:
            for source in ('hagrid', 'custom'):
                write_csv(self.base / f'{source}_{split}.csv',
                          [row for row in self.original if row['split'] == split and row['source'] == source], GROUP_FIELDS)
        metadata = dict(classes=list(CLASSES), hagrid_mapping=HAGRID_MAPPING,
                        capture_grouping=SIMILARITY, limitations=[],
                        sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in self.base.glob('*.csv')})
        write_json(self.base / 'metadata.json', metadata)
        self.before = {path.name: path.read_bytes() for path in self.base.iterdir()}
        self.capture('new-session', 10, with_deleted=True)

    def capture(self, session, per_class, with_deleted=False):
        folder = self.root / 'custom/P1' / session
        folder.mkdir(parents=True)
        records = []
        for label in CLASSES:
            (folder / label).mkdir()
            for index in range(per_class):
                self.image_number += 1
                relative = f'P1/{session}/{label}/{index}.png'
                color = ((self.image_number * 17) % 251, (self.image_number * 31) % 251, self.image_number % 251)
                Image.new('RGB', (32, 24), color).save(self.root / 'custom' / relative)
                records.append(dict(image_path=relative, participant_id='P1', session_id=session,
                                    label=label, width=32, height=24,
                                    timestamp_utc=(datetime(2026, 1, 1, tzinfo=timezone.utc)
                                                   + timedelta(seconds=self.image_number * 10)).isoformat()))
        if with_deleted:
            records.append(dict(records[-1], image_path=f'P1/{session}/unmute/deleted.png'))
        with (folder / 'manifest.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    def test_extension_preserves_all_parent_rows_and_public_bytes_and_records_deletions(self):
        result = build_extension(self.root, self.base, self.output)
        frozen = {row['image_path']: row for row in read_csv(self.base / 'manifest.csv')}
        current = {row['image_path']: row for row in read_csv(self.output / 'manifest.csv')}
        for name, row in frozen.items():
            self.assertEqual(current[name], row)
        self.assertEqual(len(current) - len(frozen), 70)
        self.assertEqual(result['added_custom_summary']['train']['images'], 49)
        self.assertEqual(result['added_custom_summary']['val']['images'], 14)
        self.assertEqual(result['added_custom_summary']['test']['images'], 7)
        self.assertEqual(result['excluded'], {'curated_removal': 1})
        for split in SPLITS:
            self.assertEqual((self.output / f'hagrid_{split}.csv').read_bytes(),
                             self.before[f'hagrid_{split}.csv'])
            self.assertEqual((self.output / f'custom_previous_{split}.csv').read_bytes(),
                             self.before[f'custom_{split}.csv'])
        self.assertEqual({path.name: path.read_bytes() for path in self.base.iterdir()}, self.before)
        for filename, digest in result['sha256'].items():
            self.assertEqual(hashlib.sha256((self.output / filename).read_bytes()).hexdigest(), digest)
        with self.assertRaisesRegex(ValueError, 'Output already exists'):
            build_extension(self.root, self.base, self.output)

    def test_cross_session_exact_duplicate_stays_in_original_test_split(self):
        old_image = self.root / 'custom/P1/old-test/play/0.png'
        new_image = self.root / 'custom/P1/new-session/play/0.png'
        new_image.write_bytes(old_image.read_bytes())
        build_extension(self.root, self.base, self.output)
        current = {row['image_path']: row for row in read_csv(self.output / 'manifest.csv')}
        self.assertEqual(current['custom/P1/new-session/play/0.png']['split'], 'test')
        self.assertEqual(current['custom/P1/new-session/play/0.png']['split_group'],
                         current['custom/P1/old-test/play/0.png']['split_group'])

    def test_tampered_base_is_rejected_before_creating_output(self):
        path = self.base / 'custom_test.csv'
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            build_extension(self.root, self.base, self.output)
        self.assertFalse(self.output.exists())

    def test_same_inputs_create_identical_manifests(self):
        build_extension(self.root, self.base, self.output)
        other = self.root / 'processed/repeated'
        build_extension(self.root, self.base, other)
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()},
                         {path.name: path.read_bytes() for path in other.iterdir()})


if __name__ == '__main__':
    unittest.main()
