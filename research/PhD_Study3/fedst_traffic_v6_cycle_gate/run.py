import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import argparse,csv,hashlib,importlib.util,json,pathlib,random,subprocess,sys,time,zipfile
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v5_pems0307';LIMIT=int(os.environ.get('FEDST_TIME_LIMIT', '1800'))
def read_json(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def atomic(name,value):
 path=HERE/name;temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8');temporary.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read_csv(path):
 with path.open() as f:return list(csv.DictReader(f))
def write_csv(name,rows):
 if not rows:return
 with (HERE/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def provenance():
 download=read_json(OLD/'download.json');old_manifest=read_json(OLD/'run_manifest.json');frozen=read_json(OLD/'diagnostic_continuation.json')['frozen_artifact_sha256'];snapshot={};origins={}
 def record(path,expected=None,origin='start-of-run snapshot'):
  digest=sha(path)
  if expected is not None:assert digest==expected,str(path)
  key=str(path.relative_to(ROOT));snapshot[key]=digest;origins[key]=origin
 for item in download['files']:
  path=OLD/item['path'];assert path.stat().st_size==item['bytes'];record(path,item['sha256'],'v5/download.json')
 names=['RESULTS.md','fp32_selected_check.json','fp32_clients_partial.json','raw_summary.json','curves.csv','selected_metrics.csv','client_stats.csv','data_audit.json','mapping_checks.json','partition_PEMS03.npz','partition_PEMS07.npz','run_manifest.json','summary.json','download.json','diagnostic_continuation.json']
 for name in names:
  path=OLD/name;expected=frozen.get(name) or old_manifest['source_sha256'].get(str(path.relative_to(ROOT)))
  record(path,expected,'v5 frozen fingerprint' if expected else 'start-of-run snapshot')
 for folder in ['fedst_traffic_v4_full','fedst_traffic_v3','fedst_traffic_v2','fedst_traffic_v1','fedst_traffic_v0']:
  path=HERE.parent/folder/'run.py';record(path,old_manifest['source_sha256'].get(str(path.relative_to(ROOT))),'v5 scientific source fingerprint')
 assert read_json(OLD/'summary.json')['complete'];assert read_json(OLD/'fp32_selected_check.json')['checkpoint_selection_unchanged']
 return dict(historical_sha256=snapshot,verification_origin=origins,new_source_sha256={name:sha(HERE/name) for name in ['run.py','PROTOCOL.md']},network_access_used=False,test_values_decoded=0)
def verify_provenance(record):
 assert all(sha(ROOT/name)==digest for name,digest in record['historical_sha256'].items())
 assert all(sha(HERE/name)==digest for name,digest in record['new_source_sha256'].items())
def engine():
 spec=importlib.util.spec_from_file_location('cycle_source4',HERE.parent/'fedst_traffic_v4_full/run.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def prepare(np,torch):
 stats=read_csv(OLD/'client_stats.csv');audits=read_json(OLD/'data_audit.json');clients=[];policy=[];reads=[]
 for city,n in [('PEMS03',358),('PEMS07',883)]:
  audit=next(x for x in audits['cities'] if x['city']==city)
  with zipfile.ZipFile(OLD/'data'/city/(city+'.npz')) as archive:
   with archive.open('data.npy') as stream:
    version=np.lib.format.read_magic(stream);shape,fortran,dtype=np.lib.format._read_array_header(stream,version);assert not fortran and list(shape)==audit['shape'] and shape[1]==n
    end=int(.8*shape[0]);assert end==audit['dev_end'];needed=end*n*shape[2]*dtype.itemsize;blob=stream.read(needed);assert len(blob)==needed
    prefix=np.frombuffer(blob,dtype=dtype).reshape(end,n,shape[2])[:,:,0].astype(np.float32,copy=True)
  with np.load(OLD/f'partition_{city}.npz') as part:member=part['membership'];adj=part['adjacency'];boundary=part['boundary'];ids=part['sensor_ids']
  expected_ids=np.asarray([int(x) for x in (OLD/'data'/city/'PEMS03.txt').read_text().split()]) if city=='PEMS03' else np.arange(n);assert np.array_equal(ids,expected_ids)
  assert np.isfinite(prefix).all();reads.append(dict(city=city,decoded_prefix_bytes=needed,dev_end=end,test_values_decoded=0))
  for region in range(4):
   cid=len(clients);row=stats[cid];nodes=np.where(member==region)[0];start=int(row['train_start']);train_end=int(row['train_end']);mean=float(row['mean']);std=float(row['std']);raw=prefix[start:train_end,nodes]
   assert train_end==int(.6*shape[0]) and len(nodes)==int(row['nodes']) and abs(float(raw.mean(dtype=np.float64))-mean)<1e-8 and abs(float(raw.std(dtype=np.float64))-std)<1e-8
   train=torch.tensor((raw-mean)/std,device='cuda:0').unfold(0,24,1);dev=torch.tensor((prefix[train_end:end,nodes]-mean)/std,device='cuda:0').unfold(0,24,1)
   assert len(train)==int(row['train_windows']) and len(dev)==int(row['dev_windows']) and start+len(train)+22==train_end-1 and train_end+len(dev)+22==end-1
   local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5;length=train_end-start;active=length>=2016
   clients.append(dict(train=train,dev=dev,S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0'),mean=mean,std=std,nodes=nodes,boundary=torch.tensor(boundary[nodes],device='cuda:0'),city=city,cold=row['cold']=='True',train_count=len(train),gate_active=active,history_steps=length))
   policy.append(dict(client=cid,city=city,history_steps=length,weekly_threshold=2016,gate_active=active,gate_parameters=198 if active else 0,private_parameters=710 if active else 512,gate_computation='enabled' if active else 0))
  del blob,prefix
 assert [x['client'] for x in policy if x['gate_active']]==[0,1,4,5];write_csv('gate_policy.csv',policy);atomic('data_reference.json',dict(prefix_reads=reads,stats_source=str((OLD/'client_stats.csv').relative_to(ROOT)),partition_recomputed=False,test_values_decoded=0));return clients,policy
def means(results,clients):
 import numpy as np
 metrics={key:float(np.mean([row[key] for row in results])) for key in ['mae','rmse','h3','h6','h12']}
 for group,test in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems03',lambda c:c['city']=='PEMS03'),('pems07',lambda c:c['city']=='PEMS07')]:metrics[group+'_mae']=float(np.mean([row['mae'] for row,c in zip(results,clients) if test(c)]))
 return metrics
def checkpoint(q,models,opts,f,policy,elapsed):
 payload=dict(**{key:q[key] for key in ['rounds','global_state','best','best_states','history','client_history']},models=[f.v.cpu_state(m) for m in models],adam=[f.cpu(opt.state_dict()) for opt in opts],policy=policy,rng=dict(python=random.getstate(),numpy=f.np.random.get_state(),torch=f.torch.get_rng_state(),cuda=f.torch.cuda.get_rng_state_all()),elapsed_seconds=elapsed,source_sha256=read_json(HERE/'provenance.json'),test_values_decoded=0)
 temporary=HERE/'latest_training.tmp';f.torch.save(payload,temporary);temporary.replace(HERE/'latest_training.pt')
def export_raw(q):
 if not q['history']:return
 atomic('raw_summary.json',dict(arm='cycle',rounds=q['rounds'],training_complete=q['rounds']==50,selected=q['best'],final=q['history'][-1],compute_seconds=sum(x['seconds'] for x in q['history']),total_up_bytes=sum(x['up_bytes'] for x in q['history']),total_down_bytes=sum(x['down_bytes'] for x in q['history']),test_values_decoded=0))
def worker(spent,started,resume):
 import numpy as np
 import torch
 f=engine();s=f.s;v=f.v;clock=lambda:spent+time.perf_counter()-started
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert '3060 Ti' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported() and f.checkpoint_selftest()
 proof=read_json(HERE/'provenance.json');verify_provenance(proof);clients,policy=prepare(np,torch);initial,templates=f.initialize(73,clients);checks=s.startup(initial,templates,clients[0])
 models=[s.make('dynspec' if c['gate_active'] else 'specres').cuda() for c in clients]
 for cid,(model,c) in enumerate(zip(models,clients)):
  model.load_state_dict(templates[cid],strict=not c['gate_active']);state=v.cpu_state(model);public=s.shared(state,'dynspec');assert sum(x.numel() for x in public.values())==26636
  private=sum(x.numel() for x in state.values())-26636;gates=sum(x.numel() for name,x in model.named_parameters() if name.startswith('gates.'))
  assert private==policy[cid]['private_parameters'] and gates==policy[cid]['gate_parameters'] and hasattr(model,'gates')==c['gate_active']
  reference=v.STGCN().cuda();reference.load_state_dict(initial);reference.eval();model.eval();x=c['train'][:2,:,:12].unsqueeze(1)
  with torch.no_grad():difference=float((reference(x,c['S'])-model(x,c['S'])).abs().max())
  assert difference<=1e-6;policy[cid]['initial_prediction_max_difference']=difference
 opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models];q=dict(rounds=0,global_state=initial,best=None,best_states=[v.cpu_state(m) for m in models],history=[],client_history=[]);times=[]
 if resume:
  ck=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);assert ck['policy']==policy and ck['source_sha256']==proof
  for model,weights,opt,adam in zip(models,ck['models'],opts,ck['adam']):model.load_state_dict(weights);opt.load_state_dict(adam);assert f.equal(v.cpu_state(model),weights) and f.equal(opt.state_dict(),adam)
  for key in q:q[key]=ck[key]
  random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy']);torch.set_rng_state(ck['rng']['torch']);torch.cuda.set_rng_state_all(ck['rng']['cuda'])
  now_np=np.random.get_state();saved_np=ck['rng']['numpy']
  restored=dict(python=random.getstate()==ck['rng']['python'],numpy=now_np[0]==saved_np[0] and np.array_equal(now_np[1],saved_np[1]) and now_np[2:]==saved_np[2:],cpu=torch.equal(torch.get_rng_state(),ck['rng']['torch']),cuda=all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),ck['rng']['cuda'])))
  assert all(restored.values()) and len(torch.cuda.get_rng_state_all())==len(ck['rng']['cuda'])
  atomic('resume_verification.json',dict(resumed_round=ck['rounds'],checkpoint_sha256=sha(HERE/'latest_training.pt'),models_exact=8,adam_exact=8,rng_exact=restored,prior_cumulative_seconds=spent,budget_seconds=LIMIT,test_values_decoded=0))
  write_csv('curves.csv',q['history']);write_csv('clients.csv',q['client_history'])
 else:
  atomic('run_manifest.json',dict(seed=73,arm='CycleDynSpecRes',target_rounds=50,local_epochs=2,logical_batch=1024,microbatch=1024,shared_parameters=26636,policy=policy,checks=checks,budget_seconds=LIMIT,provenance=proof,test_values_decoded=0))
  checkpoint(q,models,opts,f,policy,clock())
 write_csv('gate_policy.csv',policy)
 torch.cuda.empty_cache()  # Runtime-only cache release, matching v5 pretraining cleanup.
 for rnd in range(q['rounds'],50):
  if clock()+max(times[-3:],default=30)*1.1+60>LIMIT-5:break
  begin=time.perf_counter();snapshots=[];results=[];losses=[];client_rows=[]
  for cid,(model,opt,c) in enumerate(zip(models,opts,clients)):
   model.load_state_dict(q['global_state'],strict=False);losses.append(float(np.mean([f.epoch(model,opt,c,73,rnd,cid,ep) for ep in range(2)])));r=v.evaluate(model,c);results.append(r);snapshots.append(v.cpu_state(model));client_rows.append(dict(arm='cycle',round=rnd+1,client=cid,city=c['city'],cold=c['cold'],gate_active=c['gate_active'],train_mae_normalized=losses[-1],**r))
  messages=[s.shared(state,'dynspec') for state in snapshots];payload=sum(z.numel()*z.element_size() for z in messages[0].values())*8;assert payload==852352
  row=dict(arm='cycle',round=rnd+1,**means(results,clients),train_mae_normalized=float(np.mean(losses)),up_bytes=payload,down_bytes=payload,seconds=time.perf_counter()-begin);q['history'].append(row);q['client_history'].extend(client_rows)
  if q['best'] is None or row['mae']<q['best']['mae']:q['best']=dict(row,clients=results);q['best_states']=snapshots
  q['global_state']=v.average_shared(messages,[c['train_count'] for c in clients]);q['rounds']=rnd+1
  checkpoint(q,models,opts,f,policy,clock());v.append(HERE/'curves.csv',[row]);v.append(HERE/'clients.csv',client_rows);export_raw(q);times.append(time.perf_counter()-begin)
  atomic('progress.json',dict(rounds=q['rounds'],elapsed_seconds=clock(),last_round_seconds=times[-1],test_values_decoded=0));print('ROUND',q['rounds'],round(times[-1],2),round(clock(),2),flush=True)
  if rnd==0:
   saved=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);assert all(f.equal(v.cpu_state(m),state) and f.equal(opt.state_dict(),adam) for m,state,opt,adam in zip(models,saved['models'],opts,saved['adam']))
   atomic('checkpoint_verification.json',dict(first_round_models_and_adam_roundtrip=True,models=8,optimizers=8,rng_keys=list(saved['rng']),test_values_decoded=0))
 assert q['best'] is not None;export_raw(q);selected=HERE/'cycle_selected.pt';reuse_selected=False
 if selected.exists():
  saved=torch.load(selected,map_location='cpu',weights_only=False)
  reuse_selected=saved['selected_round']==q['best']['round'] and saved['policy']==policy and f.equal(saved['states'],q['best_states'])
 if not reuse_selected:
  temporary=HERE/'cycle_selected.tmp';torch.save(dict(states=q['best_states'],selected_round=q['best']['round'],policy=policy),temporary);temporary.replace(selected)
 fingerprint=sha(selected)
 old_fp=read_json(HERE/'fp32_clients_partial.json') if (HERE/'fp32_clients_partial.json').exists() else {}
 reused_clients=[cid for cid in range(8) if f'{fingerprint}:{cid}' in old_fp]
 atomic('selection_verification.json',dict(selected_round=q['best']['round'],selection_over_rounds=q['rounds'],checkpoint_sha256=fingerprint,reused_identical_selected_file=reuse_selected,reused_fp32_clients=reused_clients,new_fp32_clients=[cid for cid in range(8) if cid not in reused_clients],cache_key_rule='selected checkpoint SHA256 + client ID',test_values_decoded=0))
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 fp=read_json(HERE/'fp32_clients_partial.json') if (HERE/'fp32_clients_partial.json').exists() else {};scores=[]
 for cid,(state,c) in enumerate(zip(q['best_states'],clients)):
  key=f'{fingerprint}:{cid}'
  if key not in fp:
   model=s.make('dynspec' if c['gate_active'] else 'specres').cuda();model.load_state_dict(state);fp[key]=s.fp32_eval(model,c);atomic('fp32_clients_partial.json',fp);print('FP32_CLIENT_COMPLETE',cid,flush=True)
  scores.append(fp[key])
 atomic('fp32_selected_check.json',dict(selected_round=q['best']['round'],checkpoint_selection_unchanged=True,metrics=means(scores,clients),clients=scores,checkpoint_sha256=fingerprint,test_values_decoded=0))
 gate_cache=read_json(HERE/'gate_clients_partial.json') if (HERE/'gate_clients_partial.json').exists() else {};gate_rows=[]
 for cid,(state,c) in enumerate(zip(q['best_states'],clients)):
  if not c['gate_active']:continue
  key=f'{fingerprint}:{cid}'
  if key not in gate_cache:
   gate_cache[key]=s.gate_diagnostics(dict(states=[state],selected_round=q['best']['round']),[c])
   for r in gate_cache[key]:r['client']=cid;r['gate_active']=True
   atomic('gate_clients_partial.json',gate_cache);print('GATE_CLIENT_COMPLETE',cid,flush=True)
  gate_rows.extend(gate_cache[key])
 assert len(gate_rows)==48 and {x['client'] for x in gate_rows}=={0,1,4,5};write_csv('gate_diagnostics.csv',gate_rows)
 verify_provenance(proof);atomic('worker_completion.json',dict(rounds=q['rounds'],training_complete=q['rounds']==50,fp32_complete=True,gate_complete=True,gate_active_clients=[0,1,4,5],gate_inactive_clients=[2,3,6,7],elapsed_seconds=clock(),test_values_decoded=0));print('WORKER_COMPLETE',q['rounds'],round(clock(),2),flush=True)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
 if (HERE/'runtime.json').exists() and not args.resume:raise RuntimeError('Refusing overwrite; use --resume for this same budget')
 prior=read_json(HERE/'runtime.json') if args.resume else {};assert not prior.get('complete',False);spent=float(prior.get('total_seconds',0));started=time.perf_counter();assert spent<LIMIT-5
 proof=provenance()
 if args.resume:assert proof==read_json(HERE/'provenance.json')
 else:atomic('provenance.json',proof)
 remaining=LIMIT-spent-(time.perf_counter()-started)-5;assert remaining>0
 child=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',__file__,'--worker',str(spent),str(started),str(int(args.resume))]);code=child.wait();verify_provenance(proof)
 result=read_json(HERE/'worker_completion.json') if (HERE/'worker_completion.json').exists() else {};complete=code==0 and result.get('training_complete',False) and result.get('fp32_complete',False) and result.get('gate_complete',False)
 elapsed=spent+time.perf_counter()-started;status=dict(result,complete=complete,worker_exit_code=code,total_seconds=elapsed,budget_seconds=LIMIT,budget_compliant=elapsed<=LIMIT,historical_files_unchanged=True,deadline_enforcement='independent OS GNU timeout SIGKILL',test_values_decoded=0);atomic('completion.json',status);atomic('runtime.json',status)
 remaining=LIMIT-elapsed-1
 if remaining>0:
  analysis=subprocess.run(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B',str(HERE/'analyze.py')]);status['report_complete']=analysis.returncode==0
 else:status['report_complete']=False
 status['total_seconds']=spent+time.perf_counter()-started;status['budget_compliant']=status['total_seconds']<=LIMIT;atomic('completion.json',status);atomic('runtime.json',status)
 if (HERE/'summary.json').exists():
  summary=read_json(HERE/'summary.json');summary['total_seconds']=status['total_seconds'];summary['budget_compliant']=status['budget_compliant'];atomic('summary.json',summary)
 if (HERE/'RESULTS.md').exists():
  path=HERE/'RESULTS.md';path.write_text(path.read_text(encoding='utf-8').replace('[[TOTAL_RUNTIME]]',f"{status['total_seconds']:.2f}"),encoding='utf-8')
 print('RUN_COMPLETE',json.dumps(status),flush=True)
 if not complete or not status['report_complete'] or not status['budget_compliant']:raise SystemExit(1)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(float(sys.argv[2]),float(sys.argv[3]),bool(int(sys.argv[4])))
 else:main()
