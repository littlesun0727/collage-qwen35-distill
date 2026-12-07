"""Train to each epoch boundary, evaluate directly via vLLM LoRA, then resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = TRAINING_DIR / 'a100_pe_data'
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from dataset_io import inputs_only, load_split
from preview_metrics import image_path, save_ground_truth


def write_rows(path, rows):
    """Write JSONL rows with LF line endings."""
    with path.open('w', encoding='utf-8', newline='\n') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')


def _open_split_source(source, name):
    plain = source / name
    if plain.is_file():
        return plain.open('rb')
    gz = source / f'{name}.gz'
    if gz.is_file():
        return gzip.open(gz, 'rb')
    raise FileNotFoundError(f'Missing {name} or {name}.gz in {source}')


def prepare_data(out, images, pe, source=DEFAULT_DATA_DIR):
    """Materialize verified JSONL splits into out/data (reused if already present)."""
    source = Path(source)
    directory = out / 'data'
    if directory.exists():
        return directory
    short = (source / 'prompt.txt').read_text(encoding='utf-8').rstrip()
    if pe == 'short':
        prompt = short
    else:
        long_path = source / 'long-prompt.txt'
        if not long_path.is_file():
            long_path = source.parent / 'long-prompt.txt'
        prompt = long_path.read_text(encoding='utf-8').rstrip()
    checks = json.loads((source / 'checksums.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        data = Path(tmp) / 'data'
        data.mkdir()
        (data / 'images').symlink_to(images, target_is_directory=True)
        shutil.copyfile(source / 'output_schema.json', data / 'output_schema.json')
        (data / 'prompt.txt').write_text(prompt, encoding='utf-8', newline='\n')
        hashes = {}
        for name in ('train.jsonl', 'validation.jsonl', 'test.jsonl'):
            digest = hashlib.sha256()
            written = hashlib.sha256()
            with _open_split_source(source, name) as src, (data / name).open('wb') as dst:
                for line in src:
                    digest.update(line)
                    row = json.loads(line)
                    user, answer = row['messages']
                    if user != {'role': 'user', 'content': short} or answer['role'] != 'assistant':
                        raise ValueError(f'Unexpected training prompt or roles in {name}')
                    if pe == 'long':
                        user['content'] = prompt
                        line = (json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8')
                    dst.write(line)
                    written.update(line)
            if digest.hexdigest() != checks[name]:
                raise ValueError(f'Bundle checksum mismatch in {name}')
            hashes[name] = written.hexdigest()
        (data / 'checksums.json').write_text(json.dumps(hashes), encoding='utf-8')
        data.rename(directory)
    return directory


def checkpoints(stage):
    """Return sorted (global_step, epoch, path) tuples for complete resumable checkpoints."""
    result = []
    for state in stage.glob('attempt-*/checkpoints/**/checkpoint-*/trainer_state.json'):
        ckpt = state.parent
        if all((ckpt / name).is_file() for name in (
                'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'adapter_config.json')):
            meta = json.loads(state.read_text(encoding='utf-8'))
            result.append((meta['global_step'], meta['epoch'], ckpt))
    return sorted(result)


def train(args, data, stage, epoch, previous, extra):
    """Train up to the given epoch boundary, resuming from any completed or partial checkpoint."""
    saved = checkpoints(stage)
    if saved and abs(saved[-1][1] - epoch) < 1e-6:
        return saved[-1][2]
    resume = saved[-1][2] if saved else previous
    attempt = stage / datetime.now().strftime('attempt-%Y%m%d-%H%M%S-%f')
    command = [sys.executable, str(TRAINING_DIR / 'run_lora.py'), '--model', str(args.model),
               '--data', str(data), '--gpus', args.gpus, '--epochs', str(args.epochs),
               '--batch-size', '1', '--grad-accum', str(16 // len(args.cards)),
               '--learning-rate', '5e-5', '--max-length', str(args.max_length),
               '--image-tokens', '1024', '--attn-impl', 'sdpa', '--save-steps', '100',
               '--eval-steps', '100', '--save-each-epoch', '--master-port', str(args.master_port),
               '--output', str(attempt), *extra]
    if resume:
        command.extend(['--resume', str(resume)])
    subprocess.run(command, check=True, env={**os.environ, 'COLLAGE_STOP_EPOCH': str(epoch)})
    if '--dry-run' in extra:
        return None
    saved = checkpoints(stage)
    if not saved or abs(saved[-1][1] - epoch) >= 1e-6:
        raise RuntimeError(f'No complete checkpoint at epoch {epoch} in {stage}')
    return saved[-1][2]


def merge_predictions(roster, shards, output):
    """Merge sharded worker predictions back into roster order."""
    predictions = {}
    for part, expected in shards:
        expected_paths = {image_path(row, part) for row in expected}
        found = set()
        for line in (part / 'predictions.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            path = image_path(row, part)
            if path not in expected_paths or path in predictions:
                raise ValueError(f'Unexpected or duplicate prediction: {path}')
            row['images'] = [str(path)]
            predictions[path] = row
            found.add(path)
        if found != expected_paths:
            raise ValueError(f'Incomplete predictions in {part}')
    write_rows(output, (predictions[image_path(row, output.parent)] for row in roster))


def evaluate(args, data, adapter, report):
    """Evaluate a saved LoRA adapter across training GPUs using vLLM direct adapter mounting."""
    if report.exists():
        for name in ('preview.html', 'metrics/summary.csv', 'metrics/per_sample.csv', 'predictions.jsonl'):
            if not (report / name).stat().st_size:
                raise ValueError(f'Empty report artifact: {report / name}')
        return
    records = load_split(data, 'test')
    roster = [inputs_only(row) for row in records]
    if len({image_path(r, data) for r in roster}) != len(roster):
        raise ValueError('Duplicate test images')
    report.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=report.name + '-pending-', dir=report.parent))
    print(f'Evaluating {len(roster)} test images with {args.pe} PE on {args.gpus}; logs in {work}', flush=True)
    (work / 'command.json').write_text(json.dumps(dict(
        model=str(args.model), adapter=str(adapter), merge_lora=False, split='test',
        source={'local_dir': str(data)}, infer_backend='vllm', gpus=args.cards,
        image_tokens=1024, max_length=20480, max_new_tokens=8192,
        temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5,
        min_p=0, repetition_penalty=1, infer_batch_size=args.infer_batch_size), indent=2), encoding='utf-8')
    write_rows(work / 'input.jsonl', roster)
    save_ground_truth(records, work)
    shards = []

    def infer(card, part):
        cmd = [sys.executable, str(TRAINING_DIR / 'vllm_infer.py'),
               '--model', str(args.model), '--adapters', str(adapter),
               '--use_hf', 'true', '--load_args', 'false',
               '--torch_dtype', 'bfloat16', '--infer_backend', 'vllm',
               '--val_dataset', str(part / 'input.jsonl'), '--result_path', str(part / 'predictions.jsonl'),
               '--max_length', '20480', '--vllm_max_model_len', '20480',
               '--max_new_tokens', '8192', '--enable_thinking', 'false', '--stream', 'false',
               '--temperature', '0.7', '--top_p', '0.8', '--top_k', '20',
               '--presence-penalty', '1.5', '--min-p', '0', '--repetition_penalty', '1',
               '--vllm_tensor_parallel_size', '1', '--vllm_max_num_seqs', str(args.infer_batch_size),
               '--write_batch_size', str(args.infer_batch_size), '--vllm_gpu_memory_utilization', '0.7',
               '--vllm_limit_mm_per_prompt', '{"image":1,"video":0}']
        with (part / 'worker.log').open('w', encoding='utf-8') as log:
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': card, 'IMAGE_MAX_TOKEN_NUM': '1024'}
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(max_workers=len(args.cards)) as pool:
        jobs = []
        for i, card in enumerate(args.cards):
            subset = roster[i::len(args.cards)]
            if not subset:
                continue
            part = work / f'shard-{i}'
            part.mkdir()
            write_rows(part / 'input.jsonl', subset)
            shards.append((part, subset))
            jobs.append(pool.submit(infer, card, part))
        for job in jobs:
            job.result()
    merge_predictions(roster, shards, work / 'predictions.jsonl')
    subprocess.run([sys.executable, str(TRAINING_DIR / 'preview_report.py'),
                    '--run', str(work), '--gt', str(data / 'test.jsonl')], check=True)
    for name in ('preview.html', 'metrics/summary.csv', 'metrics/per_sample.csv'):
        if not (work / name).stat().st_size:
            raise ValueError(f'Missing report artifact {name}')
    work.rename(report)
    print(report / 'preview.html', flush=True)


def main():
    import fcntl
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpus', required=True)
    p.add_argument('--pe', choices=['short', 'long'], default='short')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--max-length', type=int)
    p.add_argument('--master-port', type=int, default=29501)
    p.add_argument('--infer-batch-size', type=int, default=8)
    p.add_argument('--bundle-data', type=Path, default=DEFAULT_DATA_DIR)
    args, extra = p.parse_known_args()
    args.model = args.model.resolve(strict=True)
    images = args.images.resolve(strict=True)
    args.output = args.output.resolve()
    args.cards = [s.strip() for s in args.gpus.split(',')]
    if not all(args.cards) or len(set(args.cards)) != len(args.cards) or 16 % len(args.cards):
        p.error('Supply distinct GPU IDs; GPU count must divide global batch 16')
    if min(args.epochs, args.infer_batch_size) < 1:
        p.error('Epoch count and inference batch size must be positive')
    if any(x.split('=')[0] in {'--data', '--hf-dataset', '--hf-revision', '--gpu', '--resume',
                               '--adapter', '--images', '--max-steps', '--preview'} for x in extra):
        p.error('Use PE, GPUS and OUTPUT_DIR to select the dataset, devices and resume location')
    args.max_length = args.max_length or (12288 if args.pe == 'short' else 16384)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(model=str(args.model), images=str(images), pe=args.pe, gpus=args.cards,
                      epochs=args.epochs, max_length=args.max_length, extra=extra)
        manifest = args.output / 'settings.json'
        if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != config:
            p.error('OUTPUT_DIR already holds a different training configuration')
        manifest.write_text(json.dumps(config, indent=2), encoding='utf-8')
        data = prepare_data(args.output, images, args.pe, source=args.bundle_data)
        previous = None
        for epoch in range(1, args.epochs + 1):
            previous = train(args, data, args.output / f'train-{epoch}', epoch, previous, extra)
            if previous is None:
                return
            evaluate(args, data, previous, args.output / 'evaluation' / f'epoch-{epoch}')


if __name__ == '__main__':
    main()
