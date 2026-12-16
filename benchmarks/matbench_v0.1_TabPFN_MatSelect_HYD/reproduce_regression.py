"""Materialize exact task sources and dispatch the original local CUDA runner."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def stage(task, run):
    protocol = HERE / (task + '.json')
    meta = json.loads(protocol.read_text())
    assert meta['task']['name'] == 'matbench_' + task.replace('-', '_')
    run.mkdir(parents=True)
    for filename, digest in meta['scientific_source_sha256'].items():
        assert Path(filename).name == filename
        src = HERE / filename
        steel = HERE / ('steel_' + filename)
        if task == 'steels' and steel.exists():
            src = steel
        assert hashlib.sha256(src.read_bytes()).hexdigest() == digest, filename
        shutil.copyfile(src, run / filename)
    return protocol


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['steels', 'log-gvrh', 'log-kvrh'])
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--splits', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run = args.work.resolve() / 'source'
    protocol = stage(args.task, run)
    if not args.check_only:
        if not args.data or not args.splits:
            parser.error('--data and --splits are required for training')
        command = [sys.executable, '-B', str(run / 'hyd_regression_reproduce.py'),
                   '--protocol', str(protocol), '--output', str(run.parent / 'run'),
                   '--data', str(args.data.resolve()), '--splits', str(args.splits.resolve())]
        if args.checkpoint:
            command.extend(['--checkpoint', str(args.checkpoint.absolute())])
        subprocess.run(command, check=True)
