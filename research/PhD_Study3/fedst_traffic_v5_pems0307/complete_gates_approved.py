"""Finish only missing gate diagnostics, under an independent OS timeout."""
import csv,hashlib,json,pathlib,subprocess,sys,time
HERE=pathlib.Path(__file__).resolve().parent
def atomic(name,value):
 path=HERE/name;temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)
def worker(spent,started):
 import run
 torch=run.torch;torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert '3060 Ti' in torch.cuda.get_device_name(0)
 manifest=json.loads((HERE/'run_manifest.json').read_text())
 for name,sha in manifest['source_sha256'].items():assert hashlib.sha256((run.ROOT/name).read_bytes()).hexdigest()==sha
 clients=run.prepare(run.v);checkpoint=torch.load(HERE/'dynspec_selected.pt',map_location='cpu',weights_only=True);fingerprint=hashlib.sha256((HERE/'dynspec_selected.pt').read_bytes()).hexdigest()
 path=HERE/'gate_clients_partial.json';cache=json.loads(path.read_text());rows=[];computed=[]
 for cid,(state,client) in enumerate(zip(checkpoint['states'],clients)):
  key=f'{fingerprint}:{cid}'
  if key not in cache:
   cache[key]=run.s.gate_diagnostics(dict(states=[state],selected_round=checkpoint['selected_round']),[client])
   for row in cache[key]:row['client']=cid
   atomic(path.name,cache);computed.append(cid);print('GATE_CLIENT_COMPLETE',cid,flush=True)
  assert len(cache[key])==12;rows.extend(cache[key])
 assert len(rows)==96 and {row['client'] for row in rows}==set(range(8))
 with (HERE/'gate_diagnostics.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 assert len(json.loads((HERE/'fp32_clients_partial.json').read_text()))==32
 atomic('gate_diagnostic_result.json',dict(complete=True,computed_clients=computed,reused_clients=8-len(computed),cumulative_seconds=spent+time.perf_counter()-started,test_values_decoded=0))
def main():
 authorization=HERE/'diagnostic_extension_authorization.json';assert authorization.exists(),'Additional diagnostic budget approval is pending'
 approved=json.loads(authorization.read_text());assert approved['approved_by']=='user';limit=int(approved['cumulative_training_seconds'])
 spent=json.loads((HERE/'execution_stop_phase2.json').read_text())['cumulative_seconds']
 if (HERE/'gate_diagnostic_stop.json').exists():spent=max(spent,json.loads((HERE/'gate_diagnostic_stop.json').read_text())['cumulative_seconds'])
 assert limit>spent+2;raw=json.loads((HERE/'raw_summary.json').read_text());assert raw['rounds']==50 and raw['complete']
 started=time.perf_counter()
 frozen_names=['latest_training.pt','raw_summary.json','fp32_selected_check.json','fp32_clients_partial.json']+[arm+'_selected.pt' for arm in ['local','fedavg','specres','dynspec']]
 frozen={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in frozen_names}
 atomic('diagnostic_continuation.json',dict(previous_cumulative_seconds=spent,cumulative_budget_seconds=limit,authorization_sha256=hashlib.sha256(authorization.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),mode='diagnostics_only_no_training',deadline_enforcement='independent GNU timeout SIGKILL process',frozen_artifact_sha256=frozen))
 remaining=limit-spent-(time.perf_counter()-started)-2;assert remaining>0
 child=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',__file__,'--worker',str(spent),str(started)])
 code=child.wait();total=spent+time.perf_counter()-started
 if code!=0:
  atomic('gate_diagnostic_stop.json',dict(exit_code=code,cumulative_seconds=total,test_values_decoded=0));raise SystemExit(code)
 result=json.loads((HERE/'gate_diagnostic_result.json').read_text());assert result['complete']
 assert result['computed_clients']==[3,4,5,6,7] and result['reused_clients']==3
 assert all(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha for name,sha in frozen.items())
 total=spent+time.perf_counter()-started;assert total<=limit
 atomic('completion.json',dict(rounds=50,complete=True,training_seconds=raw['training_seconds'],fp32_and_gate_seconds=total-raw['training_seconds'],total_seconds=total,budget_seconds=limit,budget_compliant=True,test_values_decoded=0,gate_diagnostic_continuation=True))
 print('ALL_DIAGNOSTICS_COMPLETE',round(total,2),flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(float(sys.argv[2]),float(sys.argv[3]))
 else:main()
