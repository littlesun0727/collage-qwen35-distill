"""CPU tests for training/run_epochs_a100.py and bundled training/a100_pe_data."""
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import run_epochs_a100 as mod


class RunEpochsA100Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / 'v5_images'
        self.images.mkdir()
        self.bundle = self.root / 'bundle'
        self.bundle.mkdir()
        self.short_prompt = '<image>\nShort prompt'
        self.long_prompt = '<image>\nLong prompt'
        (self.bundle / 'prompt.txt').write_text(self.short_prompt + '\n', encoding='utf-8')
        (self.bundle / 'long-prompt.txt').write_text(self.long_prompt + '\n', encoding='utf-8')
        (self.bundle / 'output_schema.json').write_text('{"type":"object"}\n', encoding='utf-8')
        self.target = {
            'version': 'structure-analysis-v9-12-frame-photo-list',
            'coordinate_mode': 'normalized_1000',
            'background': {'type': 'transparent'},
            'objects': [{'id': 'photo_1', 'kind': 'photo', 'bbox': [0, 0, 1000, 1000], 'description': 'x'}],
            'layer_order': ['photo_1'],
        }
        checks = {}
        for split, count in (('train', 2), ('validation', 1), ('test', 3)):
            lines = []
            for idx in range(count):
                img_name = f'{split}_{idx}.png'
                Image.new('RGB', (16, 16), 'white').save(self.images / img_name)
                row = {
                    'messages': [
                        {'role': 'user', 'content': self.short_prompt},
                        {'role': 'assistant', 'content': json.dumps(self.target, ensure_ascii=False)},
                    ],
                    'images': [f'images/{img_name}'],
                }
                lines.append(json.dumps(row, ensure_ascii=False) + '\n')
            raw = ''.join(lines).encode('utf-8')
            checks[f'{split}.jsonl'] = hashlib.sha256(raw).hexdigest()
            with (self.bundle / f'{split}.jsonl.gz').open('wb') as raw_out:
                with gzip.GzipFile(fileobj=raw_out, mode='wb', compresslevel=6, mtime=0) as gz:
                    gz.write(raw)
        (self.bundle / 'checksums.json').write_text(json.dumps(checks), encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def test_prepare_data_from_gz_short_long_and_reuse(self):
        with patch.object(Path, 'symlink_to', lambda self, target, target_is_directory=False: self.mkdir()):
            out_short = self.root / 'out_short'
            out_short.mkdir()
            data_short = mod.prepare_data(out_short, self.images, 'short', source=self.bundle)
            row_short = json.loads((data_short / 'train.jsonl').read_text(encoding='utf-8').splitlines()[0])
            self.assertEqual(row_short['messages'][0]['content'], self.short_prompt)

            # Existing out/data directory must be reused verbatim without re-reading bundle.
            marker = data_short / 'reuse_marker.txt'
            marker.write_text('keep', encoding='utf-8')
            reused = mod.prepare_data(out_short, self.images, 'long', source=self.root / 'missing')
            self.assertEqual(reused, data_short)
            self.assertTrue(marker.is_file())

            out_long = self.root / 'out_long'
            out_long.mkdir()
            data_long = mod.prepare_data(out_long, self.images, 'long', source=self.bundle)
            row_long = json.loads((data_long / 'test.jsonl').read_text(encoding='utf-8').splitlines()[0])
            self.assertEqual(row_long['messages'][0]['content'], self.long_prompt)

    def test_checkpoints_and_train_skips_completed_epoch(self):
        stage = self.root / 'train-1'
        ckpt = stage / 'attempt-20261207-112946' / 'checkpoints' / 'v0-test' / 'checkpoint-801'
        ckpt.mkdir(parents=True)
        for name in ('adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'adapter_config.json'):
            (ckpt / name).write_text('ok', encoding='utf-8')
        (ckpt / 'trainer_state.json').write_text(json.dumps({'global_step': 801, 'epoch': 1.0}), encoding='utf-8')

        args = SimpleNamespace(
            model=self.root / 'model', gpus='0,1,2,3', cards=['0', '1', '2', '3'],
            epochs=5, max_length=12288, master_port=29501,
        )
        with patch.object(mod.subprocess, 'run') as mock_run:
            found = mod.train(args, self.root / 'data', stage, 1, None, ['--attn-impl', 'flash_attention_2'])
        mock_run.assert_not_called()
        self.assertEqual(found, ckpt)

    def test_evaluate_mounts_adapter_directly_without_merge_lora(self):
        with patch.object(Path, 'symlink_to', lambda self, target, target_is_directory=False: self.mkdir()):
            out = self.root / 'out_eval'
            out.mkdir()
            data = mod.prepare_data(out, self.images, 'short', source=self.bundle)
        # Ensure image paths resolve on disk for preview_metrics.image_path.
        for img in self.images.glob('*.png'):
            (data / 'images' / img.name).write_bytes(img.read_bytes())

        model_dir = self.root / 'Qwen3.5-9B'
        adapter_dir = self.root / 'checkpoint-801'
        model_dir.mkdir()
        adapter_dir.mkdir()
        report_dir = out / 'evaluation' / 'epoch-1'
        args = SimpleNamespace(
            model=model_dir, pe='short', gpus='0,1', cards=['0', '1'], infer_batch_size=8,
        )

        recorded = []

        def fake_run(cmd, **kwargs):
            recorded.append((cmd, kwargs.get('env', {})))
            script = Path(cmd[1]).name
            if script == 'vllm_infer.py':
                val_dataset = Path(cmd[cmd.index('--val_dataset') + 1])
                result_path = Path(cmd[cmd.index('--result_path') + 1])
                rows = [json.loads(line) for line in val_dataset.read_text(encoding='utf-8').splitlines()]
                mod.write_rows(result_path, [
                    {'images': r['images'], 'response': json.dumps(self.target, ensure_ascii=False)}
                    for r in rows
                ])
            elif script == 'preview_report.py':
                run_dir = Path(cmd[cmd.index('--run') + 1])
                (run_dir / 'metrics').mkdir(exist_ok=True)
                (run_dir / 'preview.html').write_text('<html>ok</html>', encoding='utf-8')
                (run_dir / 'metrics' / 'summary.csv').write_text('metric,value\n', encoding='utf-8')
                (run_dir / 'metrics' / 'per_sample.csv').write_text('id,ok\n', encoding='utf-8')

        with patch.object(mod.subprocess, 'run', side_effect=fake_run):
            mod.evaluate(args, data, adapter_dir, report_dir)

        self.assertTrue((report_dir / 'preview.html').is_file())
        merged_rows = [json.loads(line) for line in (report_dir / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(merged_rows), 3)
        vllm_cmds = [cmd for cmd, _ in recorded if Path(cmd[1]).name == 'vllm_infer.py']
        self.assertEqual(len(vllm_cmds), 2)
        for cmd in vllm_cmds:
            self.assertEqual(cmd[cmd.index('--model') + 1], str(model_dir))
            self.assertEqual(cmd[cmd.index('--adapters') + 1], str(adapter_dir))
            self.assertNotIn('--merge_lora', cmd)
        self.assertFalse(any(Path(cmd[0]).name == 'swift' and 'export' in cmd for cmd, _ in recorded))

    def test_bundled_a100_pe_data_checksums_and_size(self):
        bundle = Path(__file__).resolve().parent / 'a100_pe_data'
        checks = json.loads((bundle / 'checksums.json').read_text(encoding='utf-8'))
        for name in ('train.jsonl', 'validation.jsonl', 'test.jsonl'):
            gz_path = bundle / f'{name}.gz'
            self.assertTrue(gz_path.is_file(), f'Missing {gz_path}')
            self.assertLess(gz_path.stat().st_size, 50 * 1024 * 1024)
            digest = hashlib.sha256()
            with gzip.open(gz_path, 'rb') as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
            self.assertEqual(digest.hexdigest(), checks[name])


if __name__ == '__main__':
    unittest.main()
