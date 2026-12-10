import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import json,time,hashlib,importlib.util,random,io,argparse,csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v3'
spec=importlib.util.spec_from_file_location('traffic3',OLD/'run.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);v=s.v
ARMS=['specres','dynspec'];SEEDS=[74,75]
def js(name,x):(HERE/name).write_text(json.dumps(x,indent=2),encoding='utf-8')
def cpu(x):
 if torch.is_tensor(x):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
 if isinstance(x,list):return [cpu(v) for v in x]
 if isinstance(x,tuple):return tuple(cpu(v) for v in x)
 return x
def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a.cpu(),b.cpu())
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b
def checkpoint_selftest():
 with torch.random.fork_rng(devices=[]):
  m=torch.nn.Linear(3,2);opt=torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001);x=torch.arange(9.).reshape(3,3)/9
  def step(model,optimizer):
   optimizer.zero_grad();model(x).square().mean().backward();optimizer.step()
  step(m,opt);buf=io.BytesIO();torch.save(dict(model=cpu(m.state_dict()),adam=cpu(opt.state_dict())),buf);buf.seek(0);saved=torch.load(buf,weights_only=True)
  n=torch.nn.Linear(3,2);other=torch.optim.Adam(n.parameters(),lr=.003,weight_decay=.0001);n.load_state_dict(saved['model']);other.load_state_dict(saved['adam']);step(m,opt);step(n,other)
  assert equal(m.state_dict(),n.state_dict()) and equal(opt.state_dict(),other.state_dict())
 return True
def checkpoint(states,rounds,elapsed,times,checks):
 packed={key:dict(models=[v.cpu_state(m) for m in q['models']],adam=[cpu(opt.state_dict()) for opt in q['opts']],global_state=q['global_state'],best=q['best'],best_states=q['best_states'],history=q['history'],client_history=q['client_history']) for key,q in states.items()}
 payload=dict(format_version=1,rounds=rounds,elapsed_seconds=elapsed,times=times,checks=checks,states=packed,rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),source_sha256=json.loads((HERE/'run_manifest.json').read_text())['source_sha256'],test_values_decoded=0)
 temporary=HERE/'latest_training.tmp';torch.save(payload,temporary);temporary.replace(HERE/'latest_training.pt')
 if rounds==1:
  loaded=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False)
  assert loaded['rounds']==1 and len(loaded['states'])==4
  for key,q in packed.items():
   assert len(q['models'])==len(q['adam'])==8 and equal(q,loaded['states'][key])
  js('checkpoint_verification.json',dict(adam_next_step_roundtrip=True,full_first_round_state_verified=True,client_models=32,optimizers=32,test_values_decoded=0))
def initialize(seedval,clients):
 v.seed(seedval);initial=v.cpu_state(v.STGCN());v.startup(clients,initial)
 for _ in range(32):v.STGCN()
 templates=[]
 for _ in range(8):
  m=v.STGCN(True);m.load_state_dict(initial,strict=False);templates.append(v.cpu_state(m))
 return initial,templates
def epoch(m,opt,c,seedval,rnd,cid,ep):
 gen=torch.Generator(device='cuda:0').manual_seed(seedval*1000000+19+rnd*100003+cid*1009+ep*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');m.train();total=torch.zeros((),device='cuda:0');count=0
 for pos in range(0,len(order),1024):
  b=c['train'][order[pos:pos+1024]];opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):pred=m(b[:,:,:12].unsqueeze(1),c['S'])
  fit=F.l1_loss(pred.float(),b[:,:,12:]);loss=fit+.0005*sum(z.square().sum() for z in m.residuals())
  if isinstance(m,s.Dyn):loss=loss+.0005*sum(z.square().sum() for layer in m.gates for z in layer.parameters())
  loss.backward();opt.step();total+=fit.detach()*len(b);count+=len(b)
 value=float(total/count);assert np.isfinite(value);return value
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
 if (HERE/'run_manifest.json').exists() and not args.resume:raise RuntimeError('Refusing overwrite')
 if args.resume and not (HERE/'latest_training.pt').exists():raise RuntimeError('No resumable checkpoint')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert checkpoint_selftest()
 assert '3060 Ti' in torch.cuda.get_device_name(0);s.p.HERE=HERE;clients=s.p.prepare();states={};checks={}
 for seedval in SEEDS:
  initial,templates=initialize(seedval,clients);check=s.startup(initial,templates,clients[0]);folder=HERE/f'seed{seedval}';folder.mkdir(exist_ok=args.resume);counts={}
  for arm in ARMS:
   models=[s.make(arm).cuda() for _ in range(8)]
   for cid,m in enumerate(models):m.load_state_dict(templates[cid],strict=arm=='specres')
   state=v.cpu_state(models[0]);alln=sum(z.numel() for z in state.values());public=s.shared(state,arm);pubn=sum(z.numel() for z in public.values());assert pubn==26636 and alln-pubn==(512 if arm=='specres' else 710)
   counts[arm]=dict(total=alln,private=alln-pubn,up_per_round=pubn*32)
   states[seedval,arm]=dict(models=models,opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models],global_state=initial,best=None,history=[],client_history=[])
  check['counts']=counts;checks[seedval]=check
 files=[HERE/'run.py',HERE/'PROTOCOL.md',OLD/'run.py',OLD/'raw_summary.json',OLD/'fp32_selected_check.json',OLD/'gate_diagnostics.csv',OLD/'curves.csv',s.OLD/'run.py',s.OLD/'client_stats.csv',s.OLD/'data_audit.json',s.OLD/'partition_PEMS04.npz',s.OLD/'partition_PEMS08.npz']
 files+=[HERE.parent/'fedst_traffic_v4'/name for name in ['run.py','PROTOCOL.md','completion.json']]
 hashes={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
 elapsed=0.;times=[];rounds=0
 if args.resume:
  ck=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);assert ck['source_sha256']==hashes and ck['test_values_decoded']==0
  rounds=ck['rounds'];times=ck['times'];elapsed=ck['elapsed_seconds']+5
  if (HERE/'progress.json').exists():elapsed=max(elapsed,json.loads((HERE/'progress.json').read_text())['elapsed_seconds'])
  for key,q in states.items():
   saved=ck['states'][key]
   for m,state,opt,adam in zip(q['models'],saved['models'],q['opts'],saved['adam']):m.load_state_dict(state);opt.load_state_dict(adam)
   for name in ['global_state','best','best_states','history','client_history']:q[name]=saved[name]
  random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy']);torch.set_rng_state(ck['rng']['torch']);torch.cuda.set_rng_state_all(ck['rng']['cuda'])
  for seedval in SEEDS:
   for filename,key in [('curves.csv','history'),('clients.csv','client_history')]:
    rows=sorted([row for arm in ARMS for row in states[seedval,arm][key]],key=lambda row:(row['round'],ARMS.index(row['arm'])))
    with (HERE/f'seed{seedval}'/filename).open('w',newline='') as f:
     w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 else:js('run_manifest.json',dict(seeds=SEEDS,rounds=50,local_epochs=2,batch=1024,budget_seconds=int(os.environ.get('FEDST_TIME_LIMIT', '1000')),checks=checks,source_sha256=hashes,test_values_decoded=0))
 start=time.perf_counter()-elapsed;deadline=start+int(os.environ.get('FEDST_TIME_LIMIT', '1000'))
 for rnd in range(rounds,50):
  if time.perf_counter()+max(times[-3:],default=25)*1.1+40>deadline:break
  begin=time.perf_counter()
  for seedval in SEEDS:
   rows=[];cr=[]
   for arm in ARMS:
    q=states[seedval,arm];snapshots=[];results=[];losses=[];armstart=time.perf_counter()
    for cid,(m,opt,c) in enumerate(zip(q['models'],q['opts'],clients)):
     m.load_state_dict(q['global_state'],strict=False);losses.append(np.mean([epoch(m,opt,c,seedval,rnd,cid,ep) for ep in range(2)]));r=v.evaluate(m,c);results.append(r);snapshots.append(v.cpu_state(m));cr.append(dict(seed=seedval,arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_mae_normalized=float(losses[-1]),**r))
    avg=v.mean_metrics(results,clients);messages=[s.shared(x,arm) for x in snapshots];pb=sum(z.numel()*z.element_size() for z in messages[0].values())*8
    row=dict(seed=seedval,arm=arm,round=rnd+1,**avg,train_mae_normalized=float(np.mean(losses)),up_bytes=pb,down_bytes=pb,seconds=time.perf_counter()-armstart);q['history'].append(row);rows.append(row)
    if q['best'] is None or row['mae']<q['best']['mae']:q['best']=dict(row,clients=results);q['best_states']=snapshots
    q['global_state']=v.average_shared(messages,[c['train_count'] for c in clients]);q['client_history'].extend(cr[-8:])
   v.append(HERE/f'seed{seedval}/curves.csv',rows);v.append(HERE/f'seed{seedval}/clients.csv',cr)
  rounds+=1;checkpoint(states,rounds,time.perf_counter()-start,times,checks);times.append(time.perf_counter()-begin)
  js('progress.json',dict(rounds=rounds,elapsed_seconds=time.perf_counter()-start,last_round_seconds=times[-1],test_values_decoded=0))
  if rnd==0 or (rnd+1)%5==0:print('ROUND',rnd+1,round(times[-1],2),round(time.perf_counter()-start,2),flush=True)
 training_seconds=time.perf_counter()-start
 for seedval in SEEDS:
  out=dict(seed=seedval,rounds=rounds,complete=rounds==50,test_values_decoded=0,arms={})
  for arm in ARMS:
   q=states[seedval,arm];out['arms'][arm]=dict(selected=q['best'],final=q['history'][-1],total_up_bytes=sum(x['up_bytes'] for x in q['history']),total_down_bytes=sum(x['down_bytes'] for x in q['history']),compute_seconds=sum(x['seconds'] for x in q['history']))
   torch.save(dict(states=q['best_states'],selected_round=q['best']['round']),HERE/f'seed{seedval}/{arm}_selected.pt')
  js(f'seed{seedval}/raw_summary.json',out)
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;fpstart=time.perf_counter()
 for seedval in SEEDS:
  scores={}
  for arm in ARMS:
   ck=torch.load(HERE/f'seed{seedval}/{arm}_selected.pt',map_location='cpu',weights_only=True);rr=[]
   for state,c in zip(ck['states'],clients):
    m=s.make(arm).cuda();m.load_state_dict(state);rr.append(s.fp32_eval(m,c))
   metrics={k:float(np.mean([r[k] for r in rr])) for k in ['mae','rmse','h3','h6','h12']}
   for group,predicate in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems04',lambda c:c['city']=='PEMS04'),('pems08',lambda c:c['city']=='PEMS08')]:metrics[group+'_mae']=float(np.mean([r['mae'] for r,c in zip(rr,clients) if predicate(c)]))
   scores[arm]=dict(selected_round=ck['selected_round'],metrics=metrics,clients=rr)
  js(f'seed{seedval}/fp32_selected_check.json',dict(seed=seedval,checkpoint_selection_unchanged=True,test_values_decoded=0,arms=scores))
  v.append(HERE/f'seed{seedval}/gate_diagnostics.csv',s.gate_diagnostics(torch.load(HERE/f'seed{seedval}/dynspec_selected.pt',map_location='cpu',weights_only=True),clients))
 total=time.perf_counter()-start;js('completion.json',dict(seeds=SEEDS,rounds=rounds,complete=rounds==50,training_seconds=training_seconds,fp32_and_gate_seconds=time.perf_counter()-fpstart,total_seconds=total,budget_seconds=int(os.environ.get('FEDST_TIME_LIMIT', '1000')),budget_compliant=total<=int(os.environ.get('FEDST_TIME_LIMIT', '1000')),test_values_decoded=0));assert total<=int(os.environ.get('FEDST_TIME_LIMIT', '1000')),total;print('COMPLETE',rounds,round(total,2),flush=True)
if __name__=='__main__':main()
