"""Local overnight supervisor; cumulative OS deadlines and per-stage TEST gates."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1');os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys,time,argparse,subprocess,traceback,fcntl,json
from pathlib import Path
import io_utils as u
HERE=u.HERE
def preflight(resume):
 proof_path=HERE/'provenance.json'
 if proof_path.exists():assert resume,'Existing run: use --resume';proof=u.read(proof_path);u.verify(proof);return proof
 assert not resume,'No run to resume';files={}
 def lock(path,expected=None):
  digest=u.sha(path)
  if expected:assert digest==expected,str(path)
  files[str(path.relative_to(u.ROOT))]=digest
 for name in ['fedst_traffic_v7_q2_baselines_sig','fedst_traffic_v8_wide_backbone']:
  folder=u.BASE/name
  for p in sorted(folder.iterdir()):
   if p.is_file() and p.suffix in ['.py','.csv','.json','.md']:lock(p)
 for name in ['fedst_traffic_v0','fedst_traffic_v1','fedst_traffic_v2','fedst_traffic_v3','fedst_traffic_v4_full','fedst_traffic_v5_pems0307']:
  for p in sorted((u.BASE/name).glob('*.py')):lock(p)
 for folder,base in [(u.BASE/'fedst_traffic_v0',u.BASE/'fedst_traffic_v0/data'),(u.BASE/'fedst_traffic_v1',u.BASE/'fedst_traffic_v1/data/PEMS04'),(u.BASE/'fedst_traffic_v5_pems0307',u.BASE/'fedst_traffic_v5_pems0307')]:
  lock(folder/'download.json')
  for r in u.read(folder/'download.json')['files']:
   p=base/(r.get('name') or r['path']);assert p.stat().st_size==r['bytes'];lock(p,r['sha256'])
 for name,cities in [('fedst_traffic_v1',['PEMS04','PEMS08']),('fedst_traffic_v5_pems0307',['PEMS03','PEMS07'])]:
  folder=u.BASE/name
  for n in ['client_stats.csv','data_audit.json']+[f'partition_{c}.npz' for c in cities]:lock(folder/n)
 v8=u.BASE/'fedst_traffic_v8_wide_backbone';assert u.read(v8/'verification.json')['passed']
 for r in u.read(v8/'new_checkpoints.json')['records']:lock(u.ROOT/r['path'],r['sha256'])
 manifest=u.BASE/'fedst_traffic_final_test/checkpoint_manifest.json';lock(manifest)
 for r in u.read(manifest)['records']:
  if r['id'] in ['v1_fedavg_73','v3_specres_73','v3_dynspec_73']:lock(u.ROOT/r['path'],r['sha256'])
 for folder,ids in [(u.BASE/'fedst_traffic_v7_q2_baselines_sig',{'v1_fedavg_73','v3_specres_73','v3_dynspec_73'}),(v8,{'wide_'+a+'_73' for a in ['fedavg','fedbn','specres','dynspec']})]:
  for r in u.rows(folder/'loss_manifest.csv'):
   if r['checkpoint'] in ids:lock(folder/r['loss_file'],r['sha256'])
 assets=u.BASE/'paper3_assets'
 for sub in ['', 'figures','tables']:
  for p in sorted((assets/sub).glob('*')):
   if p.is_file():lock(p)
 proof=dict(historical_sha256=files,source_sha256={n:u.sha(HERE/n) for n in ['run.py','engine.py','analysis.py','io_utils.py','PROTOCOL.md']},network_access_used=False,reused_v8_seed73_not_retrained=True,cap_seconds=u.CAP)
 u.js(proof_path,proof);u.verify(proof);return proof
def verification(proof,status):
 after={p:u.sha(u.ROOT/p) for p in proof['historical_sha256']};changed=[p for p in after if after[p]!=proof['historical_sha256'][p]];sources_changed=[p for p,h in proof['source_sha256'].items() if u.sha(HERE/p)!=h];u.js('verification.json',dict(status=status,passed=not changed and not sources_changed,historical_files_unchanged=not changed,changed_historical_files=changed,changed_sources=sources_changed,start_sha256=proof['historical_sha256'],end_sha256=after,source_sha256=proof['source_sha256'],reused_v8_seed73_not_retrained=True,updated_unix=time.time()));assert not changed and not sources_changed
def stage_worker(stage,started,prior):
 import engine as e
 import analysis as a
 e.torch.set_num_threads(2);assert e.torch.cuda.is_bf16_supported();clock=lambda:prior+time.perf_counter()-started;proof=u.read(HERE/'provenance.json');u.verify(proof);where=u.stage_dir(stage);plans=u.plans(stage)
 if (where/'complete.json').exists():
  for name,h in u.read(where/'complete.json')['output_sha256'].items():assert u.sha(where/name)==h
  return
 if (where/'test_unsealed.json').exists():assert all((where/'arms'/p['id']/'summary.json').exists() for p in plans),'No training may occur after this Stage TEST unsealing'
 u.progress(stage,None,0,clock,'TRAIN',0);clients=e.prepare(stage);trained=[]
 if stage=='A' and not (HERE/'startup_checks.json').exists():e.startup_checks(clients)
 for spec in plans:
  trained.append(e.train(spec,clients,clock));u.js(where/'training_records.json',trained)
 assert all(r['rounds']==50 and r['fp32_dev_recheck_error']<=1e-3 and u.sha(u.ROOT/r['path'])==r['sha256'] for r in trained)
 selected=trained
 if stage=='A':selected=[min([r for r in trained if r['kind']==kind],key=lambda r:(r['expected_dev']['mae'],r['param'])) for kind in ['fedprox','ditto']]
 if stage=='B':assert u.read(u.BASE/'fedst_traffic_v8_wide_backbone/verification.json')['passed']
 u.js(where/'selected_manifest.json',dict(records=selected,all_candidates=trained,selection='TRAIN/FP32 DEV only',test_values_decoded=0));u.verify(proof)
 if not (where/'stage0_audit.json').exists():u.js(where/'stage0_audit.json',dict(passed=True,new_arms=len(plans),rounds_per_arm=50,fp32_dev_complete=True,max_dev_recheck_error=max(r['fp32_dev_recheck_error'] for r in trained),selected_sha256={r['id']:r['sha256'] for r in selected},test_values_decoded=0,cumulative_seconds=clock(),historical_v8_seed73_frozen_reused=stage=='B'))
 del clients;e.torch.cuda.empty_cache();assert clock()+40<u.CAP-20,'Budget exhausted before TEST; Stage remains sealed'
 if not (where/'test_unsealed.json').exists():u.js(where/'test_unsealed.json',dict(stage=stage,stage0_passed=True,selected_sha256={r['id']:r['sha256'] for r in selected},created_cumulative_seconds=clock(),one_time_test_inference=True))
 u.progress(stage,None,50,clock,'TEST',0);clients=e.prepare(stage,test=True);decoded=u.read(where/'test_data_audit.json')['test_values_decoded'];new=[]
 for r in selected:
  new.append(e.infer(r,clients,clock,stage));u.js(where/'new_test_results.json',new);u.progress(stage,r['id'],50,clock,'TEST',decoded)
 references=a.legacy(stage) if stage in ['A','B','C'] else [];records=references+new;assert len({r['id'] for r in records})==len(records);u.js(where/'test_results.json',records);del clients;e.torch.cuda.empty_cache();u.progress(stage,None,50,clock,'STATISTICS',decoded);a.finish(stage,records,trained);u.verify(proof);print('STAGE_COMPLETE',stage,round(clock(),2),flush=True)
def supervise(resume=False):
 lock=u.target('runner.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);started=time.perf_counter();prior=u.read(HERE/'budget_ledger.json')['used_seconds'] if resume and (HERE/'budget_ledger.json').exists() else 0.;assert prior<u.CAP;clock=lambda:prior+time.perf_counter()-started;proof=preflight(resume);status='RUNNING';failure=None
 u.js('budget_ledger.json',dict(used_seconds=clock(),cap_seconds=u.CAP,prior_seconds=prior,supervisor_pid=os.getpid(),running=True,updated_unix=time.time()));verification(proof,status)
 import analysis as a
 try:
  for stage in ['A','B','C','D']:
   where=u.stage_dir(stage)
   if (where/'complete.json').exists():
    for name,h in u.read(where/'complete.json')['output_sha256'].items():assert u.sha(where/name)==h
    continue
   assert clock()+35<u.CAP,'No budget for next Stage';u.progress(stage,None,0,clock,'STARTING',0);a.report();remaining=u.CAP-clock()-20;print('STAGE_START',stage,round(clock(),2),'remaining',round(remaining,2),flush=True)
   with (HERE/('stage_'+stage+'.log')).open('ab') as log:
    process=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',__file__,'--stage',stage,'--started',str(started),'--prior',str(prior)],stdout=log,stderr=subprocess.STDOUT)
    u.js('active_process.json',dict(stage=stage,timeout_pid=process.pid,supervisor_pid=os.getpid(),cap_seconds=u.CAP))
    last=0.
    while process.poll() is None:
     if time.perf_counter()-last>=3:u.js('budget_ledger.json',dict(used_seconds=clock(),cap_seconds=u.CAP,prior_seconds=prior,supervisor_pid=os.getpid(),stage=stage,running=True,updated_unix=time.time()));last=time.perf_counter()
     time.sleep(.5)
   verification(proof,'STAGE_'+stage+'_EXIT');assert process.returncode==0 and (where/'complete.json').exists(),f'Stage {stage} did not complete; exit={process.returncode}, see stage_{stage}.log'
  status='COMPLETE'
 except BaseException as exc:
  status='HOLD';failure=str(exc);traceback.print_exc();print('HOLD',failure,flush=True)
 finally:
  u.js('budget_ledger.json',dict(used_seconds=clock(),cap_seconds=u.CAP,prior_seconds=prior,supervisor_pid=os.getpid(),running=False,status=status,updated_unix=time.time()));state=u.read(HERE/'resume_state.json') if (HERE/'resume_state.json').exists() else {};state.update(status=status,cumulative_seconds=clock(),cap_seconds=u.CAP,failure=failure,completed_stages=[s for s in ['A','B','C','D'] if (u.stage_dir(s)/'complete.json').exists()],cumulative_test_values_decoded=sum(u.read(u.stage_dir(s)/'test_data_audit.json')['test_values_decoded'] for s in ['A','B','C','D'] if (u.stage_dir(s)/'test_data_audit.json').exists()));u.js('resume_state.json',state);verification(proof,status);a.report();u.js('completion.json',dict(complete=status=='COMPLETE',status=status,cumulative_seconds=clock(),budget_seconds=u.CAP,budget_compliant=clock()<=u.CAP,completed_stages=state['completed_stages'],failure=failure,historical_files_unchanged=True));print('FINISH',status,round(clock(),2),flush=True)
def launch(resume):
 assert not (HERE/'completion.json').exists() or not u.read(HERE/'completion.json')['complete'],'Already complete'
 prior=u.read(HERE/'budget_ledger.json')['used_seconds'] if resume and (HERE/'budget_ledger.json').exists() else 0.;assert prior<u.CAP
 if (HERE/'budget_ledger.json').exists() and u.read(HERE/'budget_ledger.json').get('running'):
  pid=u.read(HERE/'budget_ledger.json')['supervisor_pid']
  try:os.kill(pid,0)
  except ProcessLookupError:pass
  else:raise RuntimeError('Supervisor already running: '+str(pid))
 command=['timeout','--signal=KILL',f'{u.CAP-prior:.3f}s',sys.executable,'-B','-u',__file__,'--supervise']+(['--resume'] if resume else [])
 with (HERE/'overnight.log').open('ab') as log:process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
 u.js('launch.json',dict(timeout_pid=process.pid,cap_seconds=u.CAP,prior_seconds=prior,launched_unix=time.time(),command=command));print(json.dumps(dict(started=True,timeout_pid=process.pid,log=str(HERE/'overnight.log'),status=str(HERE/'resume_state.json'))),flush=True)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--detach',action='store_true');parser.add_argument('--supervise',action='store_true');parser.add_argument('--resume',action='store_true');parser.add_argument('--status',action='store_true');parser.add_argument('--stage',choices=['A','B','C','D']);parser.add_argument('--started',type=float);parser.add_argument('--prior',type=float,default=0.);args=parser.parse_args()
 if args.status:print(json.dumps(u.read(HERE/'resume_state.json'),ensure_ascii=False,indent=2));return
 if args.stage:stage_worker(args.stage,args.started,args.prior)
 elif args.detach:launch(args.resume)
 else:supervise(args.resume)
if __name__=='__main__':main()
