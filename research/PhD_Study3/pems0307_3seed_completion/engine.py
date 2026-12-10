import math
import time
from contextlib import contextmanager

import numpy as np
import torch

import io_utils as io

V9=io.BASE/'fedst_traffic_v9_eaai_overnight'
V5=io.BASE/'fedst_traffic_v5_pems0307'
V6=io.BASE/'fedst_traffic_v6_cycle_gate'
V7=io.BASE/'fedst_traffic_v7_q2_baselines_sig'
FINAL=io.BASE/'fedst_traffic_final_test'
WIDE=V9/'stages/D'
old=io.module('paper3_v9_engine',V9/'engine.py')
MODELS={'narrow':('local','fedavg','specres','dynspec','cycle'),
        'wide':('fedavg','fedbn','specres','dynspec')}
METRICS=('mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems03_mae','pems07_mae')
TRAIN_LIMIT=27600
_test_stage=None


@contextmanager
def test_permission(stage):
    global _test_stage
    root=io.stage_dir(stage)
    audit=io.read(root/'stage0_audit.json')
    marker=io.read(root/'test_unsealed.json')
    assert _test_stage is None and audit['passed'] and audit['stage']==stage
    assert marker['audit_sha256']==io.sha(root/'stage0_audit.json')
    io.write(root/'train_thresholds.csv',io.rows(io.stage_dir('D')/'train_thresholds.csv'))
    _test_stage=stage
    original=old.u.stage_dir
    old.u.stage_dir=lambda name:root if name=='D' else original(name)
    try:
        yield
    finally:
        old.u.stage_dir=original
        _test_stage=None


def planned(stage):
    return [dict(id=f'{stage}_{kind}_{seed}',width=stage,seed=seed,kind=kind,micro=128 if stage=='wide' else 1024)
            for seed in (74,75) for kind in MODELS[stage]]


def clients(test=False):
    # v9 Stage D is the locked PeMS03/07 input and normalization implementation.
    if test and _test_stage is None:raise PermissionError('Stage TEST has no audited release')
    values=old.prepare('D',test=test)
    prior=io.rows(V5/'client_stats.csv')
    for c,r in zip(values,prior):
        c['history_steps']=int(r['train_end'])-int(r['train_start'])
    assert len(values)==8 and sum(len(c['nodes']) for c in values)==1241
    assert [c['cold'] for c in values]==[False,False,True,True]*2
    assert all(c['history_steps']==864 for c in values if c['cold'])
    check=io.read(io.stage_dir(_test_stage if test else 'D')/('test_data_audit.json' if test else 'data_audit.json'))
    assert bool(check['test_values_decoded'])==test
    return values


def build(spec,client):
    if spec['width']=='wide':return old.Wide(spec['kind'])
    kind=spec['kind']
    if kind=='cycle':kind='dynspec' if client['history_steps']>=2016 else 'specres'
    return old.f.s.make(kind)


def parameters(spec,models,states):
    kind=spec['kind'];backbone=191852 if spec['width']=='wide' else 26636
    counts=[sum(p.numel() for p in m.parameters()) for m in models]
    share_count=0 if kind=='local' else backbone-352 if kind=='fedbn' else backbone
    shares=[sum(p.numel() for p in old.t.shared(s,kind).values()) if kind!='local' else 0 for s in states]
    assert shares==[share_count]*8
    private=[c-share_count for c in counts]
    expected={'local':26636,'fedavg':0,'fedbn':352,'specres':1408 if spec['width']=='wide' else 512,
              'dynspec':1942 if spec['width']=='wide' else 710}
    if kind=='cycle':assert sorted(private)==[512]*4+[710]*4
    else:assert private==[expected[kind]]*8
    return dict(backbone_parameters=backbone,shared_parameters=share_count,private_parameters='512/710' if kind=='cycle' else private[0],
                private_to_backbone_pct=100*np.mean(private)/backbone,private_fraction=bool(sum(counts))*sum(private)/sum(counts),
                up_bytes_per_round=32*share_count,down_bytes_per_round=32*share_count)


def evaluate(m,c,spec,sequence=False):
    old.mode(True)
    old.t.MICRO=128 if spec['width']=='wide' else 512
    return old.t.evaluate(m,c,old.f,bf16=False,sequence=sequence)[:2]


def histories():
    narrow=[]
    table={r['checkpoint']:r for r in io.rows(FINAL/'table3.csv')}
    test={r['checkpoint']:r['metrics'] for r in io.read(FINAL/'test_metrics.json') if r['family']=='0307'}
    manifest={r['checkpoint']:r for r in io.rows(V7/'loss_manifest.csv') if r['family']=='0307'}
    v5=io.read(V5/'raw_summary.json')['arms'];v6=io.read(V6/'raw_summary.json')
    for ck in io.read(FINAL/'checkpoint_manifest.json')['records']:
        if ck['family']!='0307':continue
        k=ck['arm'];r=table[ck['id']];m=manifest[ck['id']]
        seconds=v6['compute_seconds'] if k=='cycle' else v5[k]['compute_seconds']
        narrow.append(dict(id=ck['id'],kind=k,width='narrow',seed=73,micro=1024,rounds=50,selected_round=ck['selected_round'],
            path=ck['path'],sha256=ck['sha256'],expected_dev=ck['expected_dev'],metrics=test[ck['id']],
            loss_file=str(V7/m['loss_file']),loss_sha256=m['sha256'],shared_parameters=0 if k=='local' else 26636,
            backbone_parameters=26636,private_parameters=r['private_parameters'] if k=='cycle' else int(r['private_parameters']),
            private_to_backbone_pct=100*(611 if k=='cycle' else int(r['private_parameters']))/26636,
            up_bytes_per_round=int(r['up_bytes_per_round']),down_bytes_per_round=int(r['up_bytes_per_round']),
            train_dev_seconds=seconds,selection_rule='Historical BF16 DEV; frozen FP32 replay',reused=True))
    wide=[]
    for r in io.read(WIDE/'test_results.json'):
        z=dict(r,width='wide',reused=True,backbone_parameters=191852,private_to_backbone_pct=100*r['private_parameters']/191852)
        z['loss_file']=str(WIDE/'losses'/f"{r['id']}.npz");wide.append(z)
    assert set(x['kind'] for x in narrow)==set(MODELS['narrow']) and set(x['kind'] for x in wide)==set(MODELS['wide'])
    assert all(x['seed']==73 for x in narrow+wide)
    return {'narrow':narrow,'wide':wide}


def check_dev(r,cc):
    source=io.ROOT/r['path'];assert io.sha(source)==r['sha256']
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    assert checkpoint['selected_round']==r['selected_round'] and len(checkpoint['states'])==8
    scores=[]
    for state,c in zip(checkpoint['states'],cc):
        m=build(r,c).cuda().eval();m.load_state_dict(state);scores.append(evaluate(m,c,r)[0]);del m
    observed=old.aggregate(scores,cc);want=r['expected_dev'];err=max(abs(observed[k]-want[k]) for k in METRICS)
    assert err==0.0,(r['id'],'FP32 DEV replay',err,observed,want)
    return observed,err


def record_path(spec):return io.HERE/'checkpoints'/spec['id']/'complete.json'


def complete(spec):
    p=record_path(spec)
    if not p.exists():return None
    r=io.read(p);assert r['rounds']==50 and r['training_test_values_decoded']==0 and r['fp32_dev_recheck_error']==0.0
    assert r['id']==spec['id'] and io.sha(io.ROOT/r['path'])==r['sha256']
    return r


def train(spec,cc,clock,stop,progress):
    existing=complete(spec)
    if existing:return existing
    folder=record_path(spec).parent;latest=folder/'latest_training.pt';kind=spec['kind']
    old.mode(False)
    if spec['width']=='wide':
        base,templates=old.initial(spec)
        old.f.v.seed(spec['seed'])
    else:
        base,templates=old.f.initialize(spec['seed'],cc)
    models=[build(spec,c).cuda() for c in cc]
    for i,m in enumerate(models):
        m.load_state_dict(templates[i] if m.residual else base,strict=not hasattr(m,'gates'))
    opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models]
    counts=parameters(spec,models,[old.f.v.cpu_state(m) for m in models])
    best=None;best_states=None;history=[];rows=[];start=0
    server=old.t.shared(base,kind)
    source=io.read(io.HERE/'manifest.json')['source_sha256']
    if latest.exists():
        z=torch.load(latest,map_location='cpu',weights_only=False)
        assert z['spec']==spec and z['test_values_decoded']==0 and z['source_sha256']==source
        for m,o,s,a in zip(models,opts,z['models'],z['adam']):
            m.load_state_dict(s);o.load_state_dict(a)
            assert old.f.equal(old.f.v.cpu_state(m),s) and old.f.equal(o.state_dict(),a)
        start,server,best,best_states,history,rows=(z[k] for k in ('round','server','best','best_states','history','rows'))
        old.restore_rng(z['rng']);io.js(folder/'restore.json',dict(round=start,models_and_adam_exact=True,all_rng_exact=True));progress(start)
    for rnd in range(start,50):
        estimate=max([r['train_dev_seconds'] for r in history[-3:]],default=90.)
        if stop[0] or clock()+1.2*estimate+12>TRAIN_LIMIT:return None
        tick=time.perf_counter();local=[];scores=[]
        for i,(m,opt,c) in enumerate(zip(models,opts,cc)):
            old.mode(False)
            if kind!='local':m.load_state_dict(server,strict=False)
            train=[(old.epoch(m,opt,c,spec,rnd,i,ep) if spec['width']=='wide' else old.f.epoch(m,opt,c,spec['seed'],rnd,i,ep)) for ep in range(2)]
            score,_=evaluate(m,c,spec);scores.append(score);local.append(old.f.v.cpu_state(m))
            rows.append(dict(round=rnd+1,client=i,city=c['city'],cold=c['cold'],train_l1=float(np.mean(train)),**score))
        if kind!='local':server=old.f.v.average_shared([old.t.shared(s,kind) for s in local],[c['train_count'] for c in cc])
        current=dict(round=rnd+1,**old.aggregate(scores,cc),train_dev_seconds=time.perf_counter()-tick)
        if best is None or current['mae']<best['mae']:best=current.copy();best_states=local
        history.append(current)
        saved=dict(spec=spec,round=rnd+1,models=local,adam=[old.f.cpu(o.state_dict()) for o in opts],server=server,
                   best=best,best_states=best_states,history=history,rows=rows,rng=old.rng(),logical_batch=1024,
                   microbatch=spec['micro'],test_values_decoded=0,source_sha256=source)
        io.pt(latest,saved,torch);progress(rnd+1)
        print('ROUND',spec['id'],rnd+1,f"{current['mae']:.6f}",f"{current['train_dev_seconds']:.2f}s",flush=True)
    selected=folder/'selected.pt'
    io.pt(selected,dict(states=best_states,selected_round=best['round'],spec=spec),torch)
    r=dict(spec,**counts,rounds=50,selected_round=best['round'],path=str(selected.relative_to(io.ROOT)),sha256=io.sha(selected),
           expected_dev={k:best[k] for k in METRICS},train_dev_seconds=sum(x['train_dev_seconds'] for x in history),
           training_test_values_decoded=0,selection_rule='FP32 DEV mean-client MAE; earliest tie',reused=False)
    _,err=check_dev(r,cc);r['fp32_dev_recheck_error']=err
    io.write(folder/'curves.csv',history);io.write(folder/'dev_clients.csv',rows);io.js(record_path(spec),r)
    return r


class Persistence(torch.nn.Module):
    def forward(self,x,S):return x[:,0,:,11:12].expand(-1,-1,12)


def test_one(r,cc,stage):
    folder=io.stage_dir(stage);record=folder/'frozen'/f"{r['id']}.json"
    if record.exists():
        data=io.read(record);assert data.get('sha256')==r.get('sha256') and io.sha(data['loss_file'])==data['loss_sha256']
        return data
    losses={};scores=[];clients_proof=[]
    states=[None]*8
    if r['kind']!='persistence':
        path=io.ROOT/r['path'];assert io.sha(path)==r['sha256'];state=torch.load(path,map_location='cpu',weights_only=False)
        assert state['selected_round']==r['selected_round'];states=state['states']
    for cid,(s,c) in enumerate(zip(states,cc)):
        cache=folder/'client_predictions'/r['id']/f'c{cid}.npz'
        if cache.exists():
            with np.load(cache,allow_pickle=False) as z:
                assert str(z['checkpoint'])==r.get('sha256','persistence');seq=z['seq'];score=io.read(cache.with_suffix('.json'))
        else:
            m=Persistence().cuda() if s is None else build(r,c).cuda()
            if s is not None:m.load_state_dict(s)
            score,seq=evaluate(m,c,r,sequence=True)
            io.js(cache.with_suffix('.json'),score)
            io.npz(cache,np,seq=seq,checkpoint=np.array(r.get('sha256','persistence')));del m
        assert len(seq)==len(c['dev']) and seq.shape[1]==4 and np.isfinite(seq).all()
        clients_proof.append(dict(client=cid,loss_file=str(cache.relative_to(io.HERE)),sha256=io.sha(cache)))
        losses[f'c{cid}']=seq;scores.append(score)
    aggregate=old.aggregate(scores,cc);maximum=0.0
    if r.get('reused') and 'loss_file' in r:
        assert io.sha(r['loss_file'])==r['loss_sha256']
        with np.load(r['loss_file'],allow_pickle=False) as previous:
            assert set(previous.files)==set(losses)
            maximum=max(float(np.max(np.abs(seq-previous[name]))) for name,seq in losses.items())
        assert maximum==0.0,(r['id'],'seed-73 TEST loss replay',maximum)
    if 'metrics' in r:
        error=max(abs(aggregate[k]-r['metrics'][k]) for k in METRICS)
        assert error==0.0,(r['id'],'seed-73 TEST metrics replay',error)
    destination=folder/'losses'/f"{r['id']}.npz"
    # Reuse original tapes for the frozen cohort and write new tapes only for new arms.
    if r.get('reused') and 'loss_file' in r:destination=r['loss_file']
    else:io.npz(destination,np,**losses)
    result=dict(r,metrics=aggregate,clients=scores,loss_file=str(destination),loss_sha256=io.sha(destination),
                seed73_prediction_recompute_max_abs_err=maximum if r.get('reused') else None,
                client_cache=clients_proof)
    io.js(record,result);return result
