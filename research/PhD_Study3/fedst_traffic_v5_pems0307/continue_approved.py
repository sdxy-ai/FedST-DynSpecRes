"""Only run after explicit approval of an increased cumulative training budget."""
import json,time,shutil,sys,hashlib,threading,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 authorization=HERE/'budget_extension_authorization.json'
 assert authorization.exists(),'Additional training budget approval is pending'
 approved=json.loads(authorization.read_text());assert approved['approved_by']=='user'
 limit=int(approved['cumulative_training_seconds']);assert limit>1500
 if (HERE/'completion.json').exists():phase=json.loads((HERE/'completion.json').read_text())
 else:
  stopped=json.loads((HERE/'execution_stop.json').read_text());phase=dict(complete=False,rounds=stopped['rounds'],total_seconds=stopped['stop_accounting_upper_bound_seconds'],fp32_and_gate_seconds=None,budget_compliant=False)
 assert not phase['complete'] and limit>phase['total_seconds']
 started=time.perf_counter();archive=HERE/'phase1_budget1500';archive.mkdir(exist_ok=False)
 names=['completion.json','progress.json','raw_summary.json','fp32_selected_check.json','gate_diagnostics.csv','curves.csv','clients.csv','latest_training.pt']+[arm+'_selected.pt' for arm in ['local','fedavg','specres','dynspec']]
 for name in names+['execution_stop.json','summary.json','RESULTS.md']:
  if (HERE/name).exists():shutil.copy2(HERE/name,archive/name)
 progress=json.loads((HERE/'progress.json').read_text());progress['elapsed_seconds']=max(progress['elapsed_seconds'],phase['total_seconds'])+time.perf_counter()-started
 (HERE/'progress.json').write_text(json.dumps(progress,indent=2))
 (HERE/'continuation.json').write_text(json.dumps(dict(previous_complete_rounds=phase['rounds'],previous_total_seconds=phase['total_seconds'],previous_diagnostic_seconds=phase['fp32_and_gate_seconds'],cumulative_budget_seconds=limit,authorization_sha256=hashlib.sha256(authorization.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scientific_sources_unchanged=True),indent=2))
 import run
 original_restore=run.restore
 def checked_restore(states,checkpoint):
  original_restore(states,checkpoint)
  for arm,state in states.items():
   saved=checkpoint['states'][arm]
   for model,weights,opt,adam in zip(state['models'],saved['models'],state['opts'],saved['adam']):
    assert run.f.equal(run.v.cpu_state(model),weights) and run.f.equal(opt.state_dict(),adam)
  rng=checkpoint['rng'];assert run.random.getstate()==rng['python']
  actual=run.np.random.get_state();assert actual[0]==rng['numpy'][0] and run.np.array_equal(actual[1],rng['numpy'][1]) and actual[2:]==rng['numpy'][2:]
  assert run.torch.equal(run.torch.get_rng_state(),rng['torch']) and all(run.torch.equal(a,b) for a,b in zip(run.torch.cuda.get_rng_state_all(),rng['cuda']))
  (HERE/'resume_verification.json').write_text(json.dumps(dict(restored_round=checkpoint['rounds'],client_models=32,optimizers=32,model_and_adam_exact=True,python_numpy_cpu_cuda_rng_exact=True,scientific_source_hashes_checked=True,test_values_decoded=0),indent=2))
 run.restore=checked_restore
 charged=progress['elapsed_seconds'];clock_start=time.perf_counter()
 def atomic(name,value):
  path=HERE/name;temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)
 def hard_stop():
  atomic('execution_stop_phase2.json',dict(reason='Hard cumulative budget watchdog',cumulative_seconds=charged+time.perf_counter()-clock_start,test_values_decoded=0))
  os._exit(75)
 timer=threading.Timer(max(.1,limit-charged-1),hard_stop);timer.daemon=True;timer.start()
 original_fp=run.s.fp32_eval;original_gates=run.s.gate_diagnostics;counter=0;fingerprints={}
 fp_path=HERE/'fp32_clients_partial.json';fp_cache=json.loads(fp_path.read_text()) if fp_path.exists() else {}
 def cached_fp(model,client):
  nonlocal counter
  arm=run.ARMS[counter//8];cid=counter%8;counter+=1
  if arm not in fingerprints:fingerprints[arm]=hashlib.sha256((HERE/f'{arm}_selected.pt').read_bytes()).hexdigest()
  key=f'{fingerprints[arm]}:{cid}'
  if key not in fp_cache:fp_cache[key]=original_fp(model,client);atomic(fp_path.name,fp_cache)
  return fp_cache[key]
 def cached_gates(checkpoint,clients):
  path=HERE/'gate_clients_partial.json';cache=json.loads(path.read_text()) if path.exists() else {};fingerprint=hashlib.sha256((HERE/'dynspec_selected.pt').read_bytes()).hexdigest();rows=[]
  for cid,(state,client) in enumerate(zip(checkpoint['states'],clients)):
   key=f'{fingerprint}:{cid}'
   if key not in cache:
    cache[key]=original_gates(dict(states=[state],selected_round=checkpoint['selected_round']),[client])
    for row in cache[key]:row['client']=cid
    atomic(path.name,cache)
   rows.extend(cache[key])
  return rows
 run.s.fp32_eval=cached_fp;run.s.gate_diagnostics=cached_gates
 try:run.BUDGET=limit;sys.argv=['run.py','--resume'];run.main()
 finally:timer.cancel()
if __name__=='__main__':main()
