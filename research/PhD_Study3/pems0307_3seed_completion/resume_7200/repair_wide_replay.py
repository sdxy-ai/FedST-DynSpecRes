"""Replay the one rejected cache with v9's original FP32 inference call."""
import fcntl
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run


def main():
    started = time.monotonic()
    run.configure()
    from run import io
    import engine as e
    import numpy as np
    import torch

    with (io.HERE / 'suite.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.verify(io.read(io.HERE / 'manifest.json'))
        ledger = io.read(io.HERE / 'budget_ledger.json')
        run.verify_preserved(ledger['preserved_completed_sha256'])
        assert all(e.complete(spec) for stage in run.STAGES for spec in e.planned(stage))
        stage = io.stage_dir('wide')
        assert all((stage / 'test_cache' / f'{city}.npz').is_file() for city in ('PEMS03', 'PEMS07'))
        record = next(r for r in e.histories()['wide'] if r['id'] == 'D_dynspec_s73')
        path = io.ROOT / record['path']
        assert io.sha(path) == record['sha256'] and io.sha(record['loss_file']) == record['loss_sha256']
        torch.set_num_threads(2)
        with e.test_permission('wide'):
            clients = e.clients(test=True)
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        assert checkpoint['selected_round'] == record['selected_round']
        corrected = run.RESUME / 'corrected_dynspec73'
        scores, differences = [], []
        with np.load(record['loss_file'], allow_pickle=False) as archived:
            for i, (state, client) in enumerate(zip(checkpoint['states'], clients)):
                m = e.build(record, client).cuda().eval()
                m.load_state_dict(state)
                m.requires_grad_(False)
                score, sequence, _ = e.old.evaluate(m, client, record, sequence=True, gate=True)
                difference = float(np.max(np.abs(archived[f'c{i}'] - sequence)))
                assert difference == 0.0 and score == record['clients'][i], (i, difference, score)
                scores.append(score)
                differences.append(difference)
                io.js(corrected / f'c{i}.json', score)
                io.npz(corrected / f'c{i}.npz', np, seq=sequence, checkpoint=np.array(record['sha256']))
        assert e.old.aggregate(scores, clients) == record['metrics']
        cache = stage / 'client_predictions' / record['id']
        previous = run.RESUME / 'initial_dynspec73_replay'
        if not previous.exists():
            shutil.copytree(cache, previous)
        for file in sorted(corrected.iterdir()):
            target = cache / file.name
            temp = io.temporary(target)
            shutil.copyfile(file, temp)
            temp.replace(target)
        elapsed = time.monotonic() - started
        io.js(run.RESUME / 'wide_replay_repair.json', dict(
            checkpoint_sha256=record['sha256'], loss_archive_sha256=record['loss_sha256'],
            evaluator='v9 FP32 evaluate(sequence=True, gate=True), requires_grad=False',
            per_client_max_abs_err=differences, max_abs_err=max(differences),
            old_cache_sha256={p.name: io.sha(p) for p in previous.iterdir()},
            corrected_cache_sha256={p.name: io.sha(p) for p in corrected.iterdir()},
            correction_seconds=elapsed, diagnostic_budget_charge_seconds=20.0,
            completed_training_trajectories=18))
        io.js('budget_ledger.json', dict(ledger, spent_seconds=ledger['spent_seconds'] + elapsed + 20.0))
        print('V9_FROZEN_REPLAY_PASS', len(scores), max(differences), flush=True)


if __name__ == '__main__':
    main()
