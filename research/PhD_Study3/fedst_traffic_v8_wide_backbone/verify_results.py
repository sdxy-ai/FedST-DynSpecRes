"""Read-only result verification; no training or inference."""
import math
import numpy as np
import run
P=run.HERE
def main():
 status=run.read(P/'completion.json');proof=run.read(P/'provenance.json');run.verify(proof)
 if not status['complete']:
  run.js('verification.json',dict(complete=False,historical_files_unchanged=True,test_values_decoded=status['test_values_decoded']));return
 records=run.read(P/'new_checkpoints.json')['records'];table=run.rows(P/'wide_test_table.csv');raw=run.rows(P/'test_clients.csv');audit=run.read(P/'stage0_audit.json');unsealed=run.read(P/'test_unsealed.json');assert audit['passed'] and audit['test_values_decoded']==0 and unsealed['elapsed_seconds']>=audit['elapsed_seconds']
 assert len(records)==len(table)==4 and len(raw)==32
 residual_errors=[]
 for rec,row in zip(records,table):
  assert run.sha(run.ROOT/rec['path'])==rec['sha256']==audit['checkpoint_sha256'][rec['id']]
  curves=run.rows(P/rec['arm']/'curves.csv');assert len(curves)==50 and [int(r['round']) for r in curves]==list(range(1,51));best=min(curves,key=lambda r:(float(r['mae']),int(r['round'])));assert int(best['round'])==rec['selected_round']
  assert all(int(r['up_bytes'])==rec['shared_parameters']*32 and int(r['down_bytes'])==rec['shared_parameters']*32 for r in curves)
  checks=run.read(P/rec['arm']/'fp32_selected_check.json');assert all(c['passed'] and (c['absolute_error']<=1e-3 if c['absolute_error'] is not None else c['verified_upper_bound']<=1e-3) for c in checks['independent_window_mean_checks']);assert checks['test_values_decoded']==0
  with np.load(P/'losses'/(rec['id']+'.npz')) as z:
   assert len(z.files)==8
   for cid in range(8):
    r=next(r for r in raw if r['arm']==rec['arm'] and int(r['client'])==cid);assert z['c'+str(cid)].shape[1]==4 and np.isfinite(z['c'+str(cid)]).all()
    residual_errors.append(abs(float(z['c'+str(cid)][:,0].astype(np.float64).mean())-float(r['mae'])))
  for key in ['mae','rmse','h3','h6','h12']:
   computed=np.mean([float(r[key]) for r in raw if r['arm']==rec['arm']]);assert abs(computed-float(row[key]))<1e-10
 assert max(residual_errors)<1e-3
 cfg={r['arm']:r for r in run.rows(P/'configuration.csv')};assert int(cfg['fedbn']['private_parameters'])==352 and int(cfg['fedbn']['up_bytes_per_round'])<int(cfg['fedavg']['up_bytes_per_round'])
 assert int(cfg['specres']['up_bytes_per_round'])==int(cfg['dynspec']['up_bytes_per_round'])==int(cfg['fedavg']['up_bytes_per_round'])
 stats=run.rows(P/'statistics.csv');assert len(stats)==60;order=np.argsort([float(r['p_two_sided']) for r in stats]);last=0.
 for i,j in enumerate(order):last=max(last,min(1.,(60-i)*float(stats[j]['p_two_sided'])));assert abs(last-float(stats[j]['p_holm_global']))<1e-12
 for r in stats:
  method=r['method'].removeprefix('wide_').removesuffix('_73');base=r['baseline'].removeprefix('wide_').removesuffix('_73');key='mae' if r['outcome']=='Mean12' else r['outcome'].lower()
  if r['group']!='All':key=r['group'].lower()+'_mae' if r['outcome']=='Mean12' else None
  if key:
   expected=next(z for z in table if z['arm']==base);actual=next(z for z in table if z['arm']==method);assert abs(float(expected[key])-float(actual[key])-float(r['mean_mae_improvement']))<1e-3
  assert int(r['bootstrap_reps'])==2000 and int(r['block_length'])==288 and float(r['ci95_low'])<=float(r['ci95_high'])
 gate=run.rows(P/'test_gate_diagnostics.csv');assert len(gate)==48 and len({r['client'] for r in gate})==8
 for r in gate:assert r['precision']=='FP32' and float(r['train_q25_raw'])<=float(r['train_q75_raw'])
 run.verify(proof);run.js('verification.json',dict(passed=True,historical_files_unchanged=True,arms_complete=4,rounds_per_arm=50,frozen_checkpoint_hashes_matched=True,train_dev_test_values_decoded=0,test_unsealed_after_all_four_arms=True,max_window_loss_mae_error=max(residual_errors),statistics=60,holm_recomputed=True,bootstrap_reps=2000,block_length=288,test_gate_components=48,nondegenerate_fedbn_private_parameters=352,microbatch=status['microbatch']))
 print('VERIFICATION_COMPLETE 4x50, 60 tests, 48 gate components',flush=True)
if __name__=='__main__':main()
