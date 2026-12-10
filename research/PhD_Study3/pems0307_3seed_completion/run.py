"""Preflight, detached launch and resumable execution for both locked cohorts."""
import argparse
import fcntl
import os
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import io_utils as io

HERE = io.HERE
STAGES = ('narrow', 'wide')
RESUME = HERE / 'resume_7200'


def configure():
    sys.dont_write_bytecode = True
    for key, subdir in {'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'xdg', 'MPLCONFIGDIR': 'matplotlib',
                        'CUDA_CACHE_PATH': 'cuda'}.items():
        path = HERE / 'runtime' / subdir
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='0',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')

    def local_output(path):
        if isinstance(path, (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(path)).resolve()
            if p != Path('/dev/null') and not p.is_relative_to(HERE):
                raise PermissionError(f'Output outside experiment: {p}')

    def guard(event, args):
        if event.startswith(('socket.', 'urllib.')):
            raise PermissionError('Offline experiment')
        if event == 'open' and args[2] is not None:
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                local_output(args[0])
        if event in ('os.mkdir', 'os.rmdir', 'os.remove', 'os.chmod', 'os.utime'):
            local_output(args[0])
        if event in ('os.rename', 'os.link', 'os.symlink'):
            for p in args[:2]:
                local_output(p)

    sys.addaudithook(guard)


def lock_manifest(e, archived):
    groups = {
        'v0': ('run.py',), 'v1': ('run.py',), 'v2': ('run.py',), 'v3': ('run.py',), 'v4_full': ('run.py',),
        'v5_pems0307': ('run.py', 'data.py', 'PROTOCOL.md', 'client_stats.csv', 'run_manifest.json',
                       'raw_summary.json', 'partition_PEMS03.npz', 'partition_PEMS07.npz',
                       'data/PEMS03/PEMS03.npz', 'data/PEMS03/PEMS03.csv', 'data/PEMS03/PEMS03.txt',
                       'data/PEMS07/PEMS07.npz', 'data/PEMS07/PEMS07.csv'),
        'v6_cycle_gate': ('run.py', 'PROTOCOL.md', 'run_manifest.json', 'raw_summary.json'),
        'final_test': ('checkpoint_manifest.json', 'table3.csv', 'test_metrics.json', 'dev_clients.csv'),
        'v7_q2_baselines_sig': ('statistics.csv', 'loss_manifest.csv'),
        'v8_wide_backbone': ('run.py', 'model.py', 'statistical.py'),
        'v9_eaai_overnight': ('run.py', 'io_utils.py', 'engine.py', 'analysis.py', 'PROTOCOL.md',
                              'provenance.json', 'stages/D/test_results.json', 'stages/D/stage0_audit.json'),
    }
    paths = {io.BASE / f'fedst_traffic_{group}' / name for group, names in groups.items() for name in names}
    for records in archived.values():
        for r in records:
            for path, expected in ((io.ROOT / r['path'], r['sha256']), (Path(r['loss_file']), r['loss_sha256'])):
                assert io.sha(path) == expected, str(path)
                paths.add(path)
    proof = dict(historical_sha256={str(p.relative_to(io.ROOT)): io.sha(p) for p in sorted(paths)},
                 source_sha256={p.name: io.sha(p) for p in sorted([*HERE.glob('*.py'), HERE / 'PROTOCOL.md'])})
    if (HERE / 'manifest.json').exists():
        assert proof == io.read(HERE / 'manifest.json'), 'Frozen manifest differs'
    else:
        io.js('manifest.json', proof)
    return proof


def verify(proof):
    observed = {p: io.sha(io.ROOT / p) for p in proof['historical_sha256']}
    changed = [p for p, digest in observed.items() if digest != proof['historical_sha256'][p]]
    assert not changed, changed
    for name, digest in proof['source_sha256'].items():
        current = io.sha(HERE / name)
        if name == 'run.py' and current != digest:
            amendment = io.read(RESUME / 'authorization.json')
            assert current == amendment['launcher_sha256']
            assert digest == amendment['original_launcher_sha256'] == io.sha(RESUME / 'run_initial.py')
        else:
            assert current == digest, name
    return observed


def verify_preserved(files):
    assert files and all(io.sha(HERE / name) == digest for name, digest in files.items()), 'Completed trajectory changed'


def verify_release(expected):
    path = HERE / 'FedST-DynSpecRes-Release.zip'
    assert io.sha(path) == expected['sha256']
    with tempfile.TemporaryDirectory(prefix='release-', dir=RESUME) as directory:
        root = Path(directory)
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            assert all((root / n).resolve().is_relative_to(root) for n in archive.namelist())
            archive.extractall(root)
        result = subprocess.run([sys.executable, '-B', 'smoke_test.py'], cwd=root,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=45)
        io.target(RESUME / 'release_smoke.log').write_text(result.stdout + result.stderr, encoding='utf-8')
        assert result.returncode == 0, result.stderr
    return dict(expected, smoke_replayed_from_zip=True)


def persistence(e):
    row = next(r for r in io.read(e.FINAL / 'test_metrics.json') if r['checkpoint'] == 'persistence_0307')
    return dict(id=row['checkpoint'], kind='persistence', width='narrow', seed=0, micro=1024, selected_round=0,
                up_bytes_per_round=0, down_bytes_per_round=0, private_parameters=0, private_to_backbone_pct=0.0,
                train_dev_seconds=0.0, selection_rule='Deterministic', reused=True, metrics=row['metrics'])


def preflight(e, archived):
    import random

    import numpy as np
    import release
    for p in HERE.glob('*.py'):
        compile(p.read_text(encoding='utf-8'), str(p), 'exec')
    proof = lock_manifest(e, archived)
    assert not any((io.stage_dir(s) / 'test_unsealed.json').exists() for s in STAGES)
    try:
        e.clients(test=True)
    except PermissionError:
        pass
    else:
        raise AssertionError('TEST loader accepted a sealed stage')
    t = e.torch
    clients = e.clients()
    replay = {}
    for records in archived.values():
        for r in records:
            _, replay[r['id']] = e.check_dev(r, clients)
            print('ARCHIVED_DEV_EXACT', r['id'], flush=True)
    spec = dict(width='wide', kind='dynspec', seed=74, micro=128)
    c = dict(clients[0], train=clients[0]['train'][:3], train_count=3)
    t.use_deterministic_algorithms(True)
    e.old.mode(True)
    model = e.build(spec, c).cuda()
    opt = t.optim.Adam(model.parameters(), lr=.003, weight_decay=.0001)
    e.old.epoch(model, opt, c, spec, 0, 0, 0)
    path = HERE / 'runtime' / 'atomic_selftest.pt'
    io.pt(path, dict(model=e.old.f.v.cpu_state(model), adam=e.old.f.cpu(opt.state_dict()),
                     rng=e.old.rng(), round=1), t)
    z = t.load(path, map_location='cpu', weights_only=False)
    assert z['round'] == 1
    restored = e.build(spec, c).cuda()
    optimizer = t.optim.Adam(restored.parameters(), lr=.003, weight_decay=.0001)
    restored.load_state_dict(z['model'])
    optimizer.load_state_dict(z['adam'])
    assert e.old.f.equal(restored.state_dict(), z['model'])
    assert e.old.f.equal(optimizer.state_dict(), z['adam'])

    def next_step(m, o):
        e.old.restore_rng(z['rng'])
        signature = (random.random(), float(np.random.random()), float(t.rand(())), float(t.rand((), device='cuda')))
        return signature, e.old.epoch(m, o, c, spec, 1, 0, 0)

    assert next_step(model, opt) == next_step(restored, optimizer)
    assert e.old.f.equal(model.state_dict(), restored.state_dict())
    assert e.old.f.equal(opt.state_dict(), optimizer.state_dict())
    t.use_deterministic_algorithms(False)
    release_proof = release.build()
    stat = io.module('statistics_preflight', io.BASE / 'fedst_traffic_v8_wide_backbone/statistical.py')
    from types import SimpleNamespace
    stat.run = SimpleNamespace(js=lambda name, data: io.js(HERE / 'runtime' / name, data))
    stat.selftest()
    after = verify(proof)
    io.js('preflight.json', dict(passed=True, syntax=True, frozen_seed73_dev_recompute_error=replay,
                                atomic_resume_next_step_exact=True, training_test_values_decoded=0,
                                historical_file_count=len(after), release=release_proof, gpu=t.cuda.get_device_name(0)))
    print('PREFLIGHT_PASSED', len(replay), 'frozen checkpoints;', len(after), 'locked historical files', flush=True)


def seal_stage(e, stage, records, proof):
    where = io.stage_dir(stage)
    audit_path = where / 'stage0_audit.json'
    verify(proof)
    assert io.read(io.stage_dir('D') / 'data_audit.json')['test_values_decoded'] == 0
    assert all(r['rounds'] == 50 and io.sha(io.ROOT / r['path']) == r['sha256'] for r in records)
    assert all(r['fp32_dev_recheck_error'] == 0.0 for r in records if not r.get('reused'))
    audit = dict(passed=True, stage=stage, training_test_values_decoded=0,
                 checkpoints=[dict(id=r['id'], path=r['path'], sha256=r['sha256'],
                                   round=r['selected_round']) for r in records])
    if audit_path.exists():
        assert io.read(audit_path) == audit
    else:
        io.js(audit_path, audit)
    marker = where / 'test_unsealed.json'
    if not marker.exists():
        io.js(marker, dict(stage=stage, audit_sha256=io.sha(audit_path), epoch=time.time()))
    assert io.read(marker)['audit_sha256'] == io.sha(audit_path)
    with e.test_permission(stage):
        return e.clients(test=True)


def worker(e, archived):
    import report

    proof = io.read(HERE / 'manifest.json')
    pre = io.read(HERE / 'preflight.json')
    assert pre['passed']
    verify(proof)
    ledger = io.read(HERE / 'budget_ledger.json')
    cap = ledger.get('cumulative_cap_seconds', io.CAP)
    e.TRAIN_LIMIT = ledger.get('cumulative_training_cutoff_seconds', e.TRAIN_LIMIT)
    preserved = ledger.get('preserved_completed_sha256')
    if preserved:
        assert io.sha(RESUME / 'authorization.json') == ledger['authorization_sha256']
        verify_preserved(preserved)
    clock = lambda: ledger['prior_seconds'] + max(0., time.monotonic() - ledger['start_monotonic'])
    stop = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    n_done = len(list((HERE / 'checkpoints').glob('*/complete.json')))
    def progress(stage, arm='', rnd=0, status='running'):
        io.js('resume_state.json', dict(status=status, stage=stage, arm=arm, completed_round=rnd, new_arms_completed=n_done,
                                      new_arms_total=18, worker_pid=os.getpid(), elapsed_seconds=clock(),
                                      training_test_values_decoded=0, verified_seed73_dev_checkpoints=9,
                                      narrow_test_complete=(io.stage_dir('narrow') / 'complete.json').exists(),
                                      wide_test_complete=(io.stage_dir('wide') / 'complete.json').exists()))
    current = 'narrow'
    try:
        for stage in STAGES:
            current = stage
            where = io.stage_dir(stage)
            if (where / 'complete.json').exists():
                committed = io.read(where / 'complete.json')
                assert all(io.sha(HERE / p) == digest for p, digest in committed['outputs'].items())
                continue
            progress(stage)
            dev = e.clients()
            new = []
            for spec in e.planned(stage):
                r = e.complete(spec)
                if r is None:
                    progress(stage, spec['id'], status='preparing_arm')
                    r = e.train(spec, dev, clock, stop, lambda rnd: progress(stage, spec['id'], rnd))
                    if r is None:
                        break
                    n_done += 1
                    progress(stage, spec['id'], 50, 'arm_complete')
                    print('ARM_COMPLETE', spec['id'], flush=True)
                new.append(r)
            del dev
            e.torch.cuda.empty_cache()
            if len(new) < len(e.planned(stage)) or stop[0] or clock() > cap - 150:
                break
            records = archived[stage] + new
            progress(stage, status='stage0_audit')
            test = seal_stage(e, stage, records, proof)
            work = records + ([persistence(e)] if stage == 'narrow' else [])
            results = []
            for r in work:
                if stop[0] or clock() > cap - 100:
                    break
                progress(stage, r['id'], status='frozen_test')
                results.append(e.test_one(r, test, stage))
                print('FROZEN_TEST_COMPLETE', r['id'], flush=True)
            del test
            e.torch.cuda.empty_cache()
            if len(results) != len(work):
                break
            report.stage_report(stage, results)
            report.stats(stage, results)
            verify(proof)
            outputs = (HERE / report.STAGES[stage], where / 'final_stats.csv', where / 'metric_verification.json')
            io.js(where / 'complete.json', dict(stage=stage, frozen_test_results=len(results),
                                               outputs={str(p.relative_to(HERE)): io.sha(p) for p in outputs}))
            report.publish()
            print('STAGE_COMPLETE', stage, flush=True)
    finally:
        status, figures = report.publish()
        observed = verify(proof)
        dev_zero = max(pre['frozen_seed73_dev_recompute_error'].values())
        released = all(status.values())
        if preserved:
            verify_preserved(preserved)
        release = verify_release(pre['release']) if released and preserved else pre['release']
        io.js('verification_3seed.json', dict(status='COMPLETE' if released else 'HOLD', stages=status,
                 historical_sha256_before=proof['historical_sha256'], historical_sha256_after=observed,
                 historical_sha256_unchanged=True, training_test_values_decoded=0, max_abs_err=dev_zero,
                 max_abs_err_scope='frozen DEV replays plus eligible stage TEST replays',
                 test_recompute_certified_stages=[s for s in STAGES if status[s]], completed_new_arms=n_done,
                 elapsed_seconds=clock(), figures=figures, release=release,
                 resume_authorization_sha256=ledger.get('authorization_sha256'),
                 preserved_completed_trajectory_files=len(preserved or {})))
        if released:
            report.bundle()
        last = io.read(HERE / 'resume_state.json')
        progress(current, last['arm'], last['completed_round'], 'COMPLETE' if released else 'HOLD')


def launch(resume):
    proof = io.read(HERE / 'manifest.json')
    assert io.read(HERE / 'preflight.json')['passed']
    verify(proof)
    lock = os.open(HERE / 'suite.lock', os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = None
    if (HERE / 'budget_ledger.json').exists():
        assert resume, 'An existing run requires --resume'
        previous = io.read(HERE / 'budget_ledger.json')
        cap = previous.get('cumulative_cap_seconds', io.CAP)
        spent = previous.get('spent_seconds', min(cap, previous['prior_seconds'] + time.time() - previous['start_epoch']))
    else:
        spent, cap = 0., io.CAP
    extension = {k: v for k, v in (previous or {}).items()
                 if k in ('cumulative_cap_seconds', 'cumulative_training_cutoff_seconds',
                          'authorization_sha256', 'preserved_completed_sha256')}
    authorization = RESUME / 'authorization.json'
    if resume and authorization.exists() and not extension:
        grant = io.read(authorization)
        assert (grant['hard_seconds'], grant['training_seconds']) == (7200, 6600)
        assert spent == grant['previous_spent_seconds']
        assert not (io.stage_dir('wide') / 'test_unsealed.json').exists()
        state = io.read(HERE / 'resume_state.json')
        assert (state['arm'], state['completed_round'], state['new_arms_completed']) == ('wide_dynspec_75', 7, 17)
        assert io.sha(HERE / 'checkpoints/wide_dynspec_75/latest_training.pt') == grant['round7_checkpoint_sha256']
        completed = sorted((HERE / 'checkpoints').glob('*/complete.json'))
        assert len(completed) == 17
        preserved = {}
        for marker in completed:
            row = io.read(marker)
            assert row['rounds'] == 50 and row['fp32_dev_recheck_error'] == 0.0
            selected = io.ROOT / row['path']
            assert io.sha(selected) == row['sha256']
            for path in (marker, selected, marker.parent / 'latest_training.pt'):
                preserved[str(path.relative_to(HERE))] = io.sha(path)
        narrow = io.read(io.stage_dir('narrow') / 'complete.json')
        verify_preserved(narrow['outputs'])
        preserved.update(narrow['outputs'])
        cap = spent + grant['hard_seconds']
        extension = dict(cumulative_cap_seconds=cap, cumulative_training_cutoff_seconds=spent + grant['training_seconds'],
                         authorization_sha256=io.sha(authorization), preserved_completed_sha256=preserved)
        io.js(RESUME / 'prior_budget_ledger.json', previous)
    remaining = cap - spent
    assert remaining > 60., 'The cumulative OS budget is exhausted'
    started = time.monotonic()
    io.js('budget_ledger.json', dict(prior_seconds=spent, start_monotonic=started, start_epoch=time.time(), **extension))
    cmd = ['nohup', 'timeout', '--signal=KILL', f'{remaining:.3f}s', sys.executable, '-B', '-u', __file__, '--worker']
    with (HERE / 'overnight.log').open('ab') as log:
        controller = subprocess.Popen([sys.executable, '-B', '-u', __file__, '--supervise', str(lock), *cmd],
                                      cwd=HERE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True, pass_fds=(lock,))
    io.js('launch.json', dict(supervisor_pid=controller.pid, cumulative_seconds_before_launch=spent,
                             timeout_seconds=remaining, launch_epoch=time.time(), log='overnight.log'))
    print('LAUNCHED', controller.pid, f'{remaining:.3f}s')


def supervise(fd, cmd):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    started = time.monotonic()
    child = subprocess.Popen(cmd, cwd=HERE, pass_fds=(fd,))
    print('OS_TIMEOUT_PID', child.pid, flush=True)
    exit_code = child.wait()
    ledger = io.read(HERE / 'budget_ledger.json')
    spent = min(ledger.get('cumulative_cap_seconds', io.CAP),
                ledger['prior_seconds'] + time.monotonic() - ledger['start_monotonic'])
    io.js('budget_ledger.json', dict(ledger, spent_seconds=spent, exit_code=exit_code))
    io.js('process_exit.json', dict(exit_code=exit_code, elapsed_seconds=time.monotonic() - started, spent_seconds=spent))
    print('PROCESS_EXIT', exit_code, f'{spent:.2f}s', flush=True)


def main():
    configure()
    if len(sys.argv) > 1 and sys.argv[1] == '--supervise':
        supervise(int(sys.argv[2]), sys.argv[3:])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not (args.preflight or args.worker):
        launch(args.resume)
        return
    import engine as e
    e.torch.set_num_threads(2)
    assert e.torch.cuda.is_bf16_supported()
    archived = e.histories()
    if args.preflight:
        preflight(e, archived)
    else:
        worker(e, archived)


if __name__ == '__main__':
    main()
