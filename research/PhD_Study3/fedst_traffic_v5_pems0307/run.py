import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import argparse,csv,json,time,hashlib,random,importlib.util
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];PREVIOUS=HERE.parent/'fedst_traffic_v4_full'
spec=importlib.util.spec_from_file_location('traffic4full',PREVIOUS/'run.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f);f.HERE=HERE;s=f.s;v=f.v
from data import prepare,write_csv
ARMS=['local','fedavg','specres','dynspec'];BUDGET=int(os.environ.get('FEDST_TIME_LIMIT', '1500'))
MICROBATCH=1024
def js(name,x):(HERE/name).write_text(json.dumps(x,indent=2),encoding='utf-8')
def memory_trial(clients,templates,size):
 cid=max(range(8),key=lambda i:min(1024,clients[i]['train_count'])*len(clients[i]['nodes']));c=clients[cid];model=s.make('dynspec').cuda();model.load_state_dict(templates[cid],strict=False);batch=c['train'][:size]
 with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(batch[:,:,:12].unsqueeze(1),c['S'])
 torch.nn.functional.l1_loss(prediction.float(),batch[:,:,12:]).backward();torch.cuda.synchronize()
 return dict(client=cid,nodes=len(c['nodes']),trial_batch=len(batch),peak_allocated_bytes=torch.cuda.max_memory_allocated())
def training_epoch(model,opt,c,seed,rnd,cid,ep):
 if MICROBATCH==1024:return f.epoch(model,opt,c,seed,rnd,cid,ep)
 gen=torch.Generator(device='cuda:0').manual_seed(seed*1000000+19+rnd*100003+cid*1009+ep*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');model.train();total=torch.zeros((),device='cuda:0')
 for position in range(0,len(order),1024):
  logical=order[position:position+1024];opt.zero_grad(set_to_none=True)
  for offset in range(0,len(logical),MICROBATCH):
   batch=c['train'][logical[offset:offset+MICROBATCH]]
   with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(batch[:,:,:12].unsqueeze(1),c['S'])
   fit=torch.nn.functional.l1_loss(prediction.float(),batch[:,:,12:]);(fit*(len(batch)/len(logical))).backward();total+=fit.detach()*len(batch)
  regularizer=.0005*sum(z.square().sum() for z in model.residuals())
  if isinstance(model,s.Dyn):regularizer=regularizer+.0005*sum(z.square().sum() for layer in model.gates for z in layer.parameters())
  if torch.is_tensor(regularizer):regularizer.backward()
  opt.step()
 result=float(total/len(order));assert np.isfinite(result);return result
def mean_metrics(results,clients):
 out={key:float(np.mean([r[key] for r in results])) for key in ['mae','rmse','h3','h6','h12']}
 for group,test in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems03',lambda c:c['city']=='PEMS03'),('pems07',lambda c:c['city']=='PEMS07')]:out[group+'_mae']=float(np.mean([r['mae'] for r,c in zip(results,clients) if test(c)]))
 return out
def restore(states,ck):
 for arm,q in states.items():
  z=ck['states'][arm]
  for model,weights,opt,adam in zip(q['models'],z['models'],q['opts'],z['adam']):model.load_state_dict(weights);opt.load_state_dict(adam)
  for key in ['global_state','best','best_states','history','client_history']:q[key]=z[key]
 random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy']);torch.set_rng_state(ck['rng']['torch']);torch.cuda.set_rng_state_all(ck['rng']['cuda'])
def logs(states):
 for filename,key in [('curves.csv','history'),('clients.csv','client_history')]:
  rows=sorted([row for arm in ARMS for row in states[arm][key]],key=lambda row:(row['round'],ARMS.index(row['arm'])));write_csv(filename,rows)
class BudgetStop(Exception):pass
def main():
 global MICROBATCH
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
 if (HERE/'run_manifest.json').exists() and not args.resume:raise RuntimeError('Refusing overwrite')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert torch.cuda.is_bf16_supported() and f.checkpoint_selftest()
 clients=prepare(v);initial,templates=f.initialize(73,clients);checks=s.startup(initial,templates,clients[0]);states={};counts={}
 for arm in ARMS:
  models=[s.make(arm).cuda() for _ in range(8)]
  for cid,m in enumerate(models):m.load_state_dict(templates[cid] if arm in ['specres','dynspec'] else initial,strict=arm!='dynspec')
  full=v.cpu_state(models[0]);public=s.shared(full,arm);pubn=sum(z.numel() for z in public.values());private=sum(z.numel() for z in full.values())-pubn;assert pubn==26636 and private==({'specres':512,'dynspec':710}.get(arm,0))
  counts[arm]=dict(shared=pubn,private=private,up_bytes=0 if arm=='local' else pubn*32)
  states[arm]=dict(models=models,opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models],global_state=initial,best=None,history=[],client_history=[])
 checks['counts']=counts
 preflight_start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 try:checks['memory_preflight']=memory_trial(clients,templates,1024)
 except torch.cuda.OutOfMemoryError:
  MICROBATCH=256
 if MICROBATCH==256:
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();checks['memory_preflight']=memory_trial(clients,templates,256)
 checks['logical_batch']=1024;checks['physical_microbatch']=MICROBATCH;torch.cuda.empty_cache();preflight_seconds=time.perf_counter()-preflight_start
 files=[HERE/'run.py',HERE/'data.py',HERE/'PROTOCOL.md',HERE/'download.json',PREVIOUS/'run.py',PREVIOUS/'PROTOCOL.md',PREVIOUS/'summary.json',s.HERE/'run.py',s.p.HERE/'run.py',v.HERE/'run.py',v.OLD/'run.py',ROOT/'openfgl/flcore/fedbeso/operator.py',ROOT/'openfgl/flcore/fedsla_xn/revision.py',HERE/'client_stats.csv',HERE/'data_audit.json',HERE/'mapping_checks.json',HERE/'partition_PEMS03.npz',HERE/'partition_PEMS07.npz']
 hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in files};rounds=0;elapsed=preflight_seconds;times=[]
 if args.resume:
  ck=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);assert ck['source_sha256']==hashes;restore(states,ck);rounds=ck['rounds'];elapsed=ck['elapsed_seconds']+5;times=ck['times']
  checks=ck['checks'];MICROBATCH=checks['physical_microbatch']
  if (HERE/'progress.json').exists():elapsed=max(elapsed,json.loads((HERE/'progress.json').read_text())['elapsed_seconds'])
  logs(states)
 else:js('run_manifest.json',dict(seed=73,arms=ARMS,rounds=50,local_epochs=2,batch=1024,budget_seconds=BUDGET,experiment='new_city_federated_retraining_not_zero_shot',checks=checks,source_sha256=hashes,test_values_decoded=0))
 start=time.perf_counter()-elapsed;deadline=start+BUDGET
 try:
  for rnd in range(rounds,50):
   if time.perf_counter()+max(times[-3:],default=60)*1.1+60>deadline:break
   begin=time.perf_counter();rows=[];cr=[]
   for arm in ARMS:
    q=states[arm];snapshots=[];results=[];losses=[];armstart=time.perf_counter()
    for cid,(model,opt,c) in enumerate(zip(q['models'],q['opts'],clients)):
     if time.perf_counter()>deadline-65:raise BudgetStop()
     if arm!='local':model.load_state_dict(q['global_state'],strict=False)
     losses.append(float(np.mean([training_epoch(model,opt,c,73,rnd,cid,ep) for ep in range(2)])));result=v.evaluate(model,c);results.append(result);snapshots.append(v.cpu_state(model));cr.append(dict(arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_mae_normalized=losses[-1],**result))
    metrics=mean_metrics(results,clients);messages=[s.shared(x,arm) for x in snapshots];payload=0 if arm=='local' else sum(z.numel()*z.element_size() for z in messages[0].values())*8
    row=dict(arm=arm,round=rnd+1,**metrics,train_mae_normalized=float(np.mean(losses)),up_bytes=payload,down_bytes=payload,seconds=time.perf_counter()-armstart);q['history'].append(row);q['client_history'].extend(cr[-8:]);rows.append(row)
    if q['best'] is None or row['mae']<q['best']['mae']:q['best']=dict(row,clients=results);q['best_states']=snapshots
    if arm!='local':q['global_state']=v.average_shared(messages,[c['train_count'] for c in clients])
   rounds+=1;v.append(HERE/'curves.csv',rows);v.append(HERE/'clients.csv',cr);f.checkpoint(states,rounds,time.perf_counter()-start,times,checks);times.append(time.perf_counter()-begin)
   js('progress.json',dict(rounds=rounds,elapsed_seconds=time.perf_counter()-start,last_round_seconds=times[-1],test_values_decoded=0))
   print('ROUND',rounds,round(times[-1],2),round(time.perf_counter()-start,2),flush=True)
 except BudgetStop:
  assert rounds>0;ck=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);restore(states,ck);logs(states);f.checkpoint(states,rounds,time.perf_counter()-start,times,checks)
 training=time.perf_counter()-start;assert rounds>0
 raw=dict(seed=73,rounds=rounds,complete=rounds==50,training_seconds=training,test_values_decoded=0,arms={})
 for arm,q in states.items():
  raw['arms'][arm]=dict(selected=q['best'],final=q['history'][-1],total_up_bytes=sum(row['up_bytes'] for row in q['history']),total_down_bytes=sum(row['down_bytes'] for row in q['history']),compute_seconds=sum(row['seconds'] for row in q['history']))
  torch.save(dict(states=q['best_states'],selected_round=q['best']['round']),HERE/f'{arm}_selected.pt')
 js('raw_summary.json',raw);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;fpstart=time.perf_counter();scores={}
 for arm in ARMS:
  ck=torch.load(HERE/f'{arm}_selected.pt',map_location='cpu',weights_only=True);results=[]
  for state,c in zip(ck['states'],clients):
   model=s.make(arm).cuda();model.load_state_dict(state);results.append(s.fp32_eval(model,c))
  scores[arm]=dict(selected_round=ck['selected_round'],metrics=mean_metrics(results,clients),clients=results)
 js('fp32_selected_check.json',dict(checkpoint_selection_unchanged=True,test_values_decoded=0,arms=scores))
 write_csv('gate_diagnostics.csv',s.gate_diagnostics(torch.load(HERE/'dynspec_selected.pt',map_location='cpu',weights_only=True),clients))
 total=time.perf_counter()-start;js('completion.json',dict(rounds=rounds,complete=rounds==50,training_seconds=training,fp32_and_gate_seconds=time.perf_counter()-fpstart,total_seconds=total,budget_seconds=BUDGET,budget_compliant=total<=BUDGET,test_values_decoded=0));assert total<=BUDGET,total;print('COMPLETE',rounds,round(total,2),flush=True)
if __name__=='__main__':main()
