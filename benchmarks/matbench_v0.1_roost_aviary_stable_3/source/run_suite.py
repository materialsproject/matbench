#!/usr/bin/env python3
"""Run the fixed 13-task RooSt suite locally. Never posts to GitHub.

Three independent CUDA workers share one GPU; one CPU worker handles small tasks.
The user launches this fixed program from their system terminal. Every task has
its own checkpoints, validation, predictions, verification, and append-only log.
"""
from __future__ import annotations
import argparse
import concurrent.futures
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'work/runs/roost_all_tasks_v3'
OUT = ROOT / 'outputs/roost_all_tasks_v3'
CHECKOUT = ROOT / 'work/matbench'
BENCHMARK = 'matbench_v0.1_roost_aviary_stable_3'
STOP = threading.Event()
CHILDREN = {}
GUARD = threading.RLock()
EXPECTED_CPU_TASKS = {'matbench_steels', 'matbench_jdft2d', 'matbench_phonons', 'matbench_dielectric'}
EXPECTED_TASK_NAMES = EXPECTED_CPU_TASKS | {
    'matbench_expt_gap', 'matbench_expt_is_metal', 'matbench_glass',
    'matbench_log_gvrh', 'matbench_log_kvrh',
    'matbench_perovskites', 'matbench_mp_gap', 'matbench_mp_is_metal',
    'matbench_mp_e_form',
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    # Match runner/verifier canonical JSON exactly, including default spacing.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def check_inputs(manifest):
    if manifest.get('protocol_version') != 5 or manifest.get('homogeneous_training_profile') is not True:
        raise ValueError('The v3 suite requires protocol 5 and a uniform training profile')
    names = [t['name'] for t in manifest['tasks']]
    if len(names) != 13 or len(set(names)) != 13:
        raise ValueError('The suite must declare exactly 13 unique tasks')
    if set(names) != EXPECTED_TASK_NAMES:
        raise ValueError('The suite task list differs from official Matbench v0.1')
    if any(t.get('reused_existing_result') is not False for t in manifest['tasks']):
        raise ValueError('All 13 tasks must be fresh corrected runs; historical result reuse is forbidden')
    repair = manifest.get('numerical_repair')
    if not isinstance(repair, dict):
        raise ValueError('Numerical repair identity is missing')
    repair_hash = digest(repair)
    if repair_hash != manifest['numerical_repair_sha256']:
        raise ValueError('Numerical repair identity digest mismatch')
    if repair.get('fix_id') != 'aviary_grouped_extrema_native_v1' or sha(HERE / 'scatter_extrema.py') != repair['adapter_sha256']:
        raise ValueError('Numerical repair adapter changed')
    for source, key in [('segments.py', 'segments_source_sha256'), ('scatter.py', 'original_scatter_source_sha256')]:
        if sha(ROOT / 'work/aviary/aviary' / source) != repair[key]:
            raise ValueError('Numerical repair upstream source changed: ' + source)
    stability = manifest.get('training_stability')
    if not isinstance(stability, dict):
        raise ValueError('Training stability identity is missing')
    stability_hash = digest(stability)
    if stability_hash != manifest.get('training_stability_sha256'):
        raise ValueError('Training stability identity digest mismatch')
    if (stability != read(HERE / 'training_stability_identity.json')
            or stability.get('policy_id') != 'roost_all_tasks_sigma_floor_global_clip_v1'
            or stability.get('scope') != 'all 13 Matbench v0.1 tasks; all search and refit trials'
            or stability.get('source_sha256') != sha(HERE / 'training_stability.py')):
        raise ValueError('Uniform training stability policy/source changed')
    pending = {task['name'] for task in manifest['tasks'] if not task['reused_existing_result']}
    order = manifest['task_order']
    if len(order) != len(set(order)) or set(order) != pending:
        raise ValueError('Task order must contain every new task exactly once')
    workers = manifest['worker_configuration']
    if (workers['gpu_workers'] != 3 or workers['cpu_workers'] != 1
            or workers['gpu_threads'] != 2 or workers['cpu_threads'] != 4
            or set(workers['cpu_tasks']) != EXPECTED_CPU_TASKS):
        raise ValueError('Frozen worker assignment is three CUDA workers and one CPU worker')
    for task in manifest['tasks']:
        expected_device = 'cpu' if task['name'] in EXPECTED_CPU_TASKS else 'cuda'
        if task['device'] != expected_device:
            raise ValueError('Task device differs from the frozen lane assignment: ' + task['name'])
        p = HERE / task['plan_path']
        if sha(p) != task['plan_sha256']:
            raise ValueError('Task plan changed: ' + task['name'])
        plan = read(p)
        if plan.get('numerical_repair') != repair or plan.get('numerical_repair_sha256') != repair_hash:
            raise ValueError('Task numerical repair differs from suite: ' + task['name'])
        if plan.get('training_stability') != stability or plan.get('training_stability_sha256') != stability_hash:
            raise ValueError('Task training stability differs from suite: ' + task['name'])
        if plan.get('execution') != {'device': expected_device, 'threads': 4 if expected_device == 'cpu' else 2}:
            raise ValueError('Task execution differs from the frozen lane assignment: ' + task['name'])
        if plan.get('task') != task['name']:
            raise ValueError('Task plan name mismatch: ' + task['name'])
        data = ROOT / 'work/datasets' / (task['name'] + '.json.gz')
        if sha(data) != task['raw_dataset_sha256']:
            raise ValueError('Dataset integrity mismatch: ' + task['name'])
    release = read(HERE / 'code_manifest.json')
    for rel, expected in release['files'].items():
        if sha(HERE / rel) != expected:
            raise ValueError('Released source changed: ' + rel)
    for rel, expected in release.get('launchers', {}).items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Released launcher changed: ' + rel)
    return {'manifest_sha256': sha(HERE / 'plan.json'),
            'code_manifest_sha256': sha(HERE / 'code_manifest.json'),
            'numerical_repair_sha256': repair_hash,
            'training_stability_sha256': stability_hash,
            'python': str(Path(sys.executable).resolve()),
            'worker_configuration': manifest['worker_configuration']}


def freeze_launch(identity):
    path = RUN / 'launch_identity.json'
    if path.exists() and read(path) != identity:
        raise ValueError('Resume refused: suite, code, interpreter or worker configuration changed')
    write(path, identity)


def stop_children(signum=None, frame=None):
    STOP.set()
    with GUARD:
        children = list(CHILDREN.values())
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def command(argv, log_path, *, cwd=ROOT, stdout_path=None, env_updates=None):
    if STOP.is_set():
        return 130
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(env_updates or {})
    with log_path.open('a') as log:
        log.write('\n[' + now() + '] ' + ' '.join(map(str, argv)) + '\n')
        log.flush()
        target = None
        try:
            if stdout_path is not None:
                target = Path(stdout_path).open('w')
            with GUARD:
                # Serialize spawn/registration with stop_children. A signal
                # arriving during Popen must not miss the newly created child.
                if STOP.is_set():
                    return 130
                child = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env,
                                         stdout=target or log, stderr=log,
                                         start_new_session=True, stdin=subprocess.DEVNULL)
                CHILDREN[child.pid] = child
            code = child.wait()
            with GUARD:
                CHILDREN.pop(child.pid, None)
            log.write('[' + now() + '] exit_code=' + str(code) + '\n')
            return code
        finally:
            if target:
                target.close()


def completed_and_verified(folder, task, verification_path=None):
    try:
        v = read(verification_path or folder / 'verification.json')
        plan = read(HERE / task['plan_path'])
        protocol = read(folder / 'protocol.json')
        return (v['status'] == 'passed' and v['results_sha256'] == sha(folder / 'results.json.gz')
                and protocol.get('protocol_version') == v.get('protocol_version') == 5
                and v.get('task') == protocol.get('task') == task['name']
                and protocol.get('smoke') is False
                and protocol.get('limit_train') == 0
                and protocol.get('execution', {}).get('device') == plan['execution']['device']
                and protocol.get('execution', {}).get('threads') == plan['execution']['threads']
                and v.get('plan_file_sha256') == task['plan_sha256'] == sha(HERE / task['plan_path'])
                and v.get('protocol_sha256') == digest(protocol)
                and v.get('runner_sha256') == protocol.get('runner_sha256') == sha(HERE / 'run_task.py')
                and v.get('verifier_sha256') == sha(HERE / 'verify_task.py')
                and v.get('declared_plan_sha256') == protocol.get('declared_plan_sha256') == digest(plan)
                and v.get('numerical_repair') == protocol.get('numerical_repair') == plan['numerical_repair']
                and v.get('numerical_repair_sha256') == protocol.get('numerical_repair_sha256') == plan['numerical_repair_sha256']
                and v.get('training_stability') == protocol.get('training_stability') == plan['training_stability']
                and v.get('training_stability_sha256') == protocol.get('training_stability_sha256') == plan['training_stability_sha256']
                and v.get('test_samples') == task['n_samples']
                and [fold.get('fold') for fold in v.get('folds', [])] == [0, 1, 2, 3, 4]
                and all(fold.get('checks_passed') is True
                        and [member.get('member') for member in fold.get('members', [])] == [0, 1, 2]
                        for fold in v['folds'])
                and bool(v.get('artifact_sha256'))
                and all((folder / relative).resolve().is_relative_to(folder.resolve())
                        and sha(folder / relative) == expected
                        for relative, expected in v['artifact_sha256'].items()))
    except (OSError, ValueError, KeyError):
        return False


def run_one(task, phase, config):
    name, device = task['name'], task['device']
    smoke = phase == 'smoke'
    folder = RUN / 'smoke' / name if smoke else RUN / name
    log = RUN / 'logs' / (name + ('.smoke.log' if smoke else '.log'))
    threads = config['cpu_threads'] if device == 'cpu' else config['gpu_threads']
    if not smoke and completed_and_verified(folder, task):
        return {'task': name, 'phase': phase, 'status': 'passed', 'reused_completed_run': True, 'device': device}
    argv = [sys.executable, HERE / 'run_task.py', '--task', name,
            '--plan', HERE / task['plan_path'], '--output', folder,
            '--device', device, '--threads', str(threads), '--log-every', '25']
    if smoke:
        argv += ['--smoke']
    started = time.perf_counter()
    env = {'OMP_NUM_THREADS': str(threads), 'MKL_NUM_THREADS': str(threads)}
    code = command(argv, log, env_updates=env)
    if code == 0 and not smoke:
        temp = folder / 'verification.json.tmp'
        code = command([sys.executable, HERE / 'verify_task.py', '--run-dir', folder,
                        '--plan', HERE / task['plan_path'], '--device', device,
                        '--threads', str(threads)], log, stdout_path=temp, env_updates=env)
        if code == 0:
            try:
                if not completed_and_verified(folder, task, temp):
                    raise ValueError('Verifier did not report matching source/protocol/repair identities')
                temp.replace(folder / 'verification.json')
            except (OSError, ValueError, KeyError):
                code = 1
    return {'task': name, 'phase': phase, 'status': 'passed' if code == 0 else 'failed',
            'exit_code': code, 'device': device, 'wall_seconds': time.perf_counter() - started,
            'log': str(log), 'run_directory': str(folder), 'finished_utc': now()}


def parallel_phase(manifest, phase, suite_status):
    config = manifest['worker_configuration']
    ordered = {t['name']: t for t in manifest['tasks'] if not t['reused_existing_result']}
    tasks = [ordered[n] for n in manifest['task_order']]
    failures = []
    suite_status.update(state='running', phase=phase, updated_utc=now())
    write(RUN / 'status.json', suite_status)
    with concurrent.futures.ThreadPoolExecutor(max_workers=config['gpu_workers']) as gpu_pool, \
         concurrent.futures.ThreadPoolExecutor(max_workers=config['cpu_workers']) as cpu_pool:
        futures = {(cpu_pool if t['device'] == 'cpu' else gpu_pool).submit(run_one, t, phase, config): t for t in tasks}
        pending = set(futures)
        while pending:
            finished, pending = concurrent.futures.wait(pending, timeout=15,
                return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                task = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {'task': task['name'], 'phase': phase, 'status': 'failed',
                              'error': str(exc), 'device': task['device']}
                suite_status.setdefault('tasks', {}).setdefault(task['name'], {})[phase] = result
                if result['status'] != 'passed':
                    failures.append(task['name'])
                print(phase, task['name'], result['status'], flush=True)
            suite_status['updated_utc'] = now()
            suite_status['active_children'] = len(CHILDREN)
            write(RUN / 'status.json', suite_status)
            if STOP.is_set():
                for future in pending:
                    future.cancel()
    return failures


def timing_estimate(manifest):
    estimates = []
    for t in manifest['tasks']:
        if t['reused_existing_result']:
            continue
        folder = RUN / 'smoke' / t['name'] / 'fold_0'
        rates = []
        for p in folder.glob('*/**/history.json'):
            data = read(p)
            if isinstance(data, dict):
                data = data.get('history', data.get('epochs', []))
            for row in data:
                seconds = row.get('seconds', row.get('epoch_seconds'))
                if seconds is not None:
                    rates.append(float(seconds))
        plan = read(HERE / t['plan_path'])
        budget = plan['budget']['total_epochs_upper_bound']
        estimates.append({'task': t['name'], 'device': t['device'], 'sampled_epochs': len(rates),
                          'mean_observed_epoch_seconds': sum(rates) / len(rates) if rates else None,
                          'epoch_budget_upper_bound': budget,
                          'estimated_serial_task_hours': budget * sum(rates) / len(rates) / 3600 if rates else None})
    write(RUN / 'timing_estimate.json', {'tasks': estimates,
        'scope': 'Full-fold smoke measured during declared concurrency; initialization/checkpoint/verification overhead and changing contention limit accuracy. Do not sum task hours as suite wall time.',
        'worker_configuration': manifest['worker_configuration']})
    for e in estimates:
        print('Timing estimate:', e['task'], e['estimated_serial_task_hours'], 'task-hours; shared workers', flush=True)


def official_checks(merged):
    source = OUT / 'submission'
    destination = CHECKOUT / 'benchmarks' / BENCHMARK
    if destination.exists():
        if not (destination / 'results.json.gz').exists() or sha(destination / 'results.json.gz') != sha(source / 'results.json.gz'):
            raise ValueError('Refusing to overwrite an unrelated benchmark directory')
    shutil.copytree(source, destination, dirs_exist_ok=True)
    checks = merged / 'checks'
    checks.mkdir(exist_ok=True)
    status = {}
    for name, argv in [
        ('submission_policy', [sys.executable, '-m', 'scripts.test_submission', '--submission', BENCHMARK]),
        ('repository_structure', [sys.executable, '-m', 'unittest', 'scripts.test_submission'])]:
        code = command(argv, checks / (name + '.log'), cwd=CHECKOUT)
        status[name] = {'exit_code': code, 'status': 'passed' if code == 0 else 'failed'}
    write(checks / 'official_checks.json', status)
    return all(s['exit_code'] == 0 for s in status.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Validate frozen files and data, without training or CUDA use')
    args = parser.parse_args()
    manifest = read(HERE / 'plan.json')
    identity = check_inputs(manifest)
    if args.check_only:
        print(json.dumps({'status': 'passed', 'tasks': 13, 'launch_identity': identity}, indent=2))
        return 0
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'suite.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('The all-task suite is already running')
        freeze_launch(identity)
        signal.signal(signal.SIGTERM, stop_children)
        signal.signal(signal.SIGINT, stop_children)
        started = now()
        clock = time.perf_counter()
        invocation = RUN / 'invocations' / (started.replace(':', '-') + '.json')
        record = {'started_utc': started, 'state': 'running'}
        write(invocation, record)
        status = {'state': 'running', 'started_utc': started, 'updated_utc': now(),
                  'pid': os.getpid(), 'worker_configuration': manifest['worker_configuration'], 'tasks': {}}
        def finish_runtime(state):
            record.update(state=state, completed_utc=now(), wall_seconds=time.perf_counter() - clock)
            write(invocation, record)
            invocations = [read(p) for p in (RUN / 'invocations').glob('*.json')]
            incomplete = [x for x in invocations if 'wall_seconds' not in x]
            total = sum(x.get('wall_seconds', 0) for x in invocations)
            runtime = {'started_utc': min(x['started_utc'] for x in invocations),
                       'completed_utc': now(), 'wall_seconds': None if incomplete else total,
                       'recorded_invocation_wall_seconds': total,
                       'unaccounted_interrupted_invocations': len(incomplete),
                       'worker_configuration': manifest['worker_configuration'],
                       'timing_scope': 'Active v3 suite invocation wall time through final validation, across concurrent CPU/GPU tasks. Excludes all historical baseline/v1/v2/recovery training and final archive serialization; not summed GPU-hours.',
                       'state': state}
            write(RUN / 'runtime.json', runtime)
            return runtime
        try:
            probe = command([sys.executable, HERE / 'gpu_probe.py', ROOT / 'outputs/roost_all_tasks_v3_gpu_probe.json'], RUN / 'logs/gpu_probe.log')
            if probe:
                raise RuntimeError('CUDA preflight failed; see logs/gpu_probe.log')
            tests = command([sys.executable, '-m', 'unittest', 'discover', '-s', HERE / 'tests', '-p', 'test_*.py'], RUN / 'logs/self_tests.log')
            if tests:
                raise RuntimeError('CPU self-tests failed; no formal tasks launched')
            failed = parallel_phase(manifest, 'smoke', status)
            if failed:
                raise RuntimeError('Smoke failed for: ' + ', '.join(failed) + '; no formal tasks launched')
            timing_estimate(manifest)
            failed = parallel_phase(manifest, 'formal', status)
            if failed:
                raise RuntimeError('Tasks failed verification/training: ' + ', '.join(failed) + '; no partial submission produced')
            status.update(phase='merge_and_package', updated_utc=now())
            write(RUN / 'status.json', status)
            merged = RUN / 'merged'
            code = command([sys.executable, HERE / 'merge_results.py', '--tasks-root', RUN,
                            '--output', merged, '--plan', HERE / 'plan.json'], RUN / 'logs/merge.log')
            if code:
                raise RuntimeError('All-task merge failed; see logs/merge.log')
            write(merged / 'runtime.json', finish_runtime('validated_tasks'))
            package = [sys.executable, HERE / 'package_results.py', '--run-dir', merged, '--output', OUT]
            if command(package, RUN / 'logs/package.log'):
                raise RuntimeError('Packaging failed; see logs/package.log')
            checks_passed = official_checks(merged)
            write(merged / 'runtime.json', finish_runtime('completed' if checks_passed else 'failed_official_checks'))
            if command(package, RUN / 'logs/package.log'):
                raise RuntimeError('Final packaging failed; see logs/package.log')
            if not checks_passed:
                raise RuntimeError('Official submission checks failed; inspect packaged checks')
            status.update(state='completed', phase='complete', completed_utc=now(), updated_utc=now(),
                          results_directory=str(OUT), pr_created=False)
            write(RUN / 'status.json', status)
            print('All 13 tasks, independent verification, official checks and packaging completed. No PR was posted.', flush=True)
            return 0
        except BaseException as exc:
            stop_children()
            finish_runtime('failed')
            status.update(state='failed', error=str(exc), updated_utc=now(), pr_created=False)
            write(RUN / 'status.json', status)
            print('STOPPED:', exc, flush=True)
            return 130 if STOP.is_set() and isinstance(exc, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
