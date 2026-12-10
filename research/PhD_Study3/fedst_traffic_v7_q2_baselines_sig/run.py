import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,csv,time,hashlib,subprocess,importlib.util,random,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent;FINAL=BASE/'fedst_traffic_final_test';LIMIT=int(os.environ.get('FEDST_TIME_LIMIT', '1500'));ARMS=['fedala','fedbn','fedamp','city']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(name,x):
 p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2));t.replace(p)
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def write(name,rr):
 if not rr:return
 p=HERE/name;t=p.with_suffix('.tmp')
 with t.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 t.replace(p)
def append(name,rr):
 if not rr:return
 p=HERE/name;exists=p.exists()
 with p.open('a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]))
  if not exists:w.writeheader()
  w.writerows(rr)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def preflight():
 frozen=read(FINAL/'provenance.json');files=dict(frozen['historical_sha256']);manifest=read(FINAL/'checkpoint_manifest.json');assert not manifest['core_missing']
 for r in manifest['records']:
  assert r['present'] and sha(ROOT/r['path'])==r['sha256'];files[r['path']]=r['sha256']
 for p in FINAL.iterdir():
  if p.is_file() and p.suffix in ['.csv','.json','.md','.py']:files[str(p.relative_to(ROOT))]=sha(p)
 for name in ['fedst_traffic_v1','fedst_traffic_v3']:
  p=BASE/name/'raw_summary.json';files[str(p.relative_to(ROOT))]=sha(p)
 p=BASE/'fedst_traffic_v4_full/run.py';files[str(p.relative_to(ROOT))]=sha(p)
 record=dict(historical_sha256=files,new_source_sha256={n:sha(HERE/n) for n in ['run.py','statistical.py','report.py','PROTOCOL.md']},network_access_used=False,training_test_values_decoded=0)
 js('provenance.json',record);verify(record);return record
def verify(record):
 assert all(sha(ROOT/p)==h for p,h in record['historical_sha256'].items());assert all(sha(HERE/p)==h for p,h in record['new_source_sha256'].items())
def save_pt(path,payload,torch):
 temporary=path.with_suffix('.tmp');torch.save(payload,temporary);temporary.replace(path)
def checkpoint(arm,q,models,opts,server,weights,wopts,f,clock):
 torch=f.torch;payload=dict(arm=arm,seed=73,round=q['round'],models=[f.v.cpu_state(m) for m in models],adam=[f.cpu(o.state_dict()) for o in opts],server=f.cpu(server),private_weights=f.cpu(weights),weight_optimizer=[f.cpu(o.state_dict()) for o in wopts],history=q['history'],clients=q['clients'],best=q['best'],best_states=q['best_states'],best_private=q['best_private'],rng=dict(python=random.getstate(),numpy=f.np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),elapsed_seconds=clock(),source_sha256=read(HERE/'provenance.json'),test_values_decoded=0)
 save_pt(HERE/arm/'latest_training.pt',payload,torch)
def ala_epoch(m,w,opt,global_state,c,rnd,cid,f):
 torch=f.torch;F=f.F;m.zero_grad(set_to_none=True);m.requires_grad_(False);m.train();own={k:p.detach().clone() for k,p in m.named_parameters()};delta={k:global_state[k].to('cuda:0')-p for k,p in own.items()}
 generator=torch.Generator(device='cuda:0').manual_seed(73000019+rnd*100003+cid*1009+2*5000003);order=torch.randperm(c['train_count'],generator=generator,device='cuda:0');gnorm=torch.zeros((),device='cuda:0');total=torch.zeros_like(gnorm);n=0
 for pos in range(0,len(order),1024):
  b=c['train'][order[pos:pos+1024]];opt.zero_grad(set_to_none=True);mixed={k:own[k]+delta[k]*w[k] for k in own}
  with torch.autocast('cuda',dtype=torch.bfloat16):prediction=torch.func.functional_call(m,mixed,(b[:,:,:12].unsqueeze(1),c['S']))
  loss=F.l1_loss(prediction.float(),b[:,:,12:]);loss.backward();gnorm+=torch.sqrt(sum(z.grad.square().sum() for z in w.values()));opt.step()
  with torch.no_grad():
   for z in w.values():z.clamp_(0,1)
  total+=loss.detach()*len(b);n+=len(b)
 assert all(p.grad is None for p in m.parameters());m.load_state_dict({k:own[k]+delta[k]*w[k].detach() for k in own});m.requires_grad_(True);flat=torch.cat([z.detach().reshape(-1) for z in w.values()]);assert float(flat.min())>=0 and float(flat.max())<=1
 return dict(task_gradient_norm_sum=float(gnorm),ala_train_l1=float(total/n),weight_min=float(flat.min()),weight_max=float(flat.max()),weight_mean=float(flat.mean()))
def aggregate_amp(messages,v,np,torch):
 flat=np.stack([np.concatenate([z.numpy().reshape(-1) for z in m.values()]).astype(np.float64) for m in messages]);distance=((flat[:,None,:]-flat[None,:,:])**2).mean(2);kernel=np.exp(-distance/(2*.05**2));attention=kernel/kernel.sum(1,keepdims=True);assert np.allclose(attention.sum(1),1)
 return [v.average_shared(messages,row.tolist()) for row in attention],attention
def train_arm(arm,clients,initial,f,e,clock):
 torch=f.torch;np=f.np;v=f.v;s=f.s;folder=HERE/arm;folder.mkdir();v.seed(73);models=[v.STGCN().cuda() for _ in range(8)]
 for m in models:m.load_state_dict(initial)
 opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models];weights=[{k:torch.nn.Parameter(torch.ones_like(p)) for k,p in m.named_parameters()} for m in models] if arm=='fedala' else [];wopts=[torch.optim.SGD(list(w.values()),lr=1.0) for w in weights]
 norm_types=(torch.nn.modules.batchnorm._BatchNorm,torch.nn.LayerNorm,torch.nn.GroupNorm,torch.nn.modules.instancenorm._InstanceNorm);norms=[k for k,m in models[0].named_modules() if isinstance(m,norm_types)];private_keys=[k for k in initial if any(k==n or k.startswith(n+'.') for n in norms)];assert not norms and len(private_keys)==0
 count=sum(p.numel() for p in models[0].parameters());assert count==26636;private=count if arm=='fedala' else 0
 server={city:initial for city in ['PEMS04','PEMS08']} if arm=='city' else [initial]*8 if arm=='fedamp' else initial
 q=dict(round=0,history=[],clients=[],best=None,best_states=None,best_private=None);times=[];begin_arm=time.perf_counter();js(arm+'/configuration.json',dict(arm=arm,shared_parameters=count,private_parameters=private,norm_layers=norms,fedbn_degenerates_to_fedavg=arm=='fedbn',local_epochs=2,ala_extra_weight_epochs=1 if arm=='fedala' else 0))
 torch.cuda.empty_cache()
 for rnd in range(50):
  t=time.perf_counter();snapshots=[];results=[];client_rows=[]
  for cid,(m,opt,c) in enumerate(zip(models,opts,clients)):
   if arm=='fedala':aux=ala_epoch(m,weights[cid],wopts[cid],server,c,rnd,cid,f);append('ala_diagnostics.csv',[dict(round=rnd+1,client=cid,**aux)])
   elif arm=='fedbn':m.load_state_dict(server,strict=False)
   elif arm=='city':m.load_state_dict(server[c['city']])
   if arm=='fedamp':
    reference={k:z.to('cuda:0') for k,z in server[cid].items()};losses=[s.train_epoch(m,opt,c,rnd,cid,ep,reference=reference) for ep in range(2)]
   else:losses=[f.epoch(m,opt,c,73,rnd,cid,ep) for ep in range(2)]
   result=v.evaluate(m,c);results.append(result);snapshots.append(v.cpu_state(m));client_rows.append(dict(arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_l1=float(np.mean(losses)),**result))
  sizes=[c['train_count'] for c in clients];payload=sum(z.numel()*z.element_size() for z in snapshots[0].values())*8;assert payload==852352
  if arm=='fedamp':
   server,attention=aggregate_amp(snapshots,v,np,torch);append('amp_attention.csv',[dict(round=rnd+1,client=i,**{'a'+str(j):float(attention[i,j]) for j in range(8)}) for i in range(8)])
  elif arm=='city':server={city:v.average_shared([s for s,c in zip(snapshots,clients) if c['city']==city],[n for n,c in zip(sizes,clients) if c['city']==city]) for city in server}
  else:server=v.average_shared(snapshots,sizes)
  row=dict(arm=arm,round=rnd+1,**e.average(results,clients,np),up_bytes=payload,down_bytes=payload,train_dev_seconds=time.perf_counter()-t)
  if q['best'] is None or row['mae']<q['best']['mae']:q['best']=row.copy();q['best_states']=snapshots;q['best_private']=f.cpu(weights)
  q['round']=rnd+1;q['history'].append(row);q['clients'].extend(client_rows);checkpoint(arm,q,models,opts,server,weights,wopts,f,clock);write(arm+'/curves.csv',q['history']);write(arm+'/clients.csv',q['clients']);times.append(time.perf_counter()-t);js('progress.json',dict(arm=arm,round=rnd+1,elapsed_seconds=clock(),test_values_decoded=0))
  if (rnd+1)%5==0:print('ROUND',arm,rnd+1,round(times[-1],2),round(clock(),2),flush=True)
  if rnd==0:
   check=torch.load(folder/'latest_training.pt',map_location='cpu',weights_only=False);assert all(f.equal(v.cpu_state(m),a) and f.equal(o.state_dict(),b) for m,a,o,b in zip(models,check['models'],opts,check['adam']));js(arm+'/checkpoint_verification.json',dict(models_exact=8,adam_exact=8,rng_keys=list(check['rng']),extra_private_saved=bool(weights),passed=True))
 assert q['round']==50;selected=folder/'selected.pt';save_pt(selected,dict(states=q['best_states'],selected_round=q['best']['round'],private_weights=q['best_private']),torch)
 # DEV FP32 re-evaluation never alters the selected round.
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;scores=[]
 with torch.no_grad():
  for state,c in zip(q['best_states'],clients):
   m=v.STGCN().cuda().eval();m.load_state_dict(state);scores.append(s.fp32_eval(m,c))
 fp=e.average(scores,clients,np);assert all(math.isfinite(x) for x in fp.values());elapsed=time.perf_counter()-begin_arm;record=dict(id='v7_'+arm+'_73',path=str(selected.relative_to(ROOT)),sha256=sha(selected),present=True,arm=arm,seed=73,family='0408',selected_round=q['best']['round'],dev_bf16=q['best'],expected_dev=fp,private_parameters=private,up_bytes_per_round=852352,train_dev_seconds=sum(r['train_dev_seconds'] for r in q['history']),arm_wall_seconds=elapsed)
 js(arm+'/summary.json',record);js(arm+'/fp32_selected_check.json',dict(selected_round=record['selected_round'],checkpoint_selection_unchanged=True,metrics=fp,clients=scores,test_values_decoded=0));print('ARM_COMPLETE',arm,round(elapsed,2),round(clock(),2),flush=True)
 del models,opts,weights,wopts,m;torch.cuda.empty_cache();torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;return record
def test_one(record,clients,s,e,np,torch):
 ck=torch.load(ROOT/record['path'],map_location='cpu',weights_only=False);assert ck['selected_round']==record['selected_round'];scores=[];losses={}
 with torch.no_grad():
  for cid,(state,c) in enumerate(zip(ck['states'],clients)):
   model=e.make(s,record,state,c);ab=torch.zeros(12,device='cuda:0');sq=ab.clone();count=0;sequence=[]
   for start in range(0,len(c['dev']),512):
    b=c['dev'][start:start+512];error=(model(b[:,:,:12].unsqueeze(1),c['S'])-b[:,:,12:])*c['std'];absolute=error.abs();ab+=absolute.sum((0,1));sq+=error.square().sum((0,1));count+=error.shape[0]*error.shape[1];sequence.append(torch.stack([absolute.mean((1,2)),absolute[:,:,2].mean(1),absolute[:,:,5].mean(1),absolute[:,:,11].mean(1)],1).cpu().numpy())
   a=(ab/count).cpu().numpy();b=(sq/count).cpu().numpy();result=dict(mae=float(a.mean()),rmse=float(np.sqrt(b.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11]));scores.append(result);losses['c'+str(cid)]=np.concatenate(sequence);assert abs(float(losses['c'+str(cid)][:,0].astype(np.float64).mean())-result['mae'])<=1e-3
   append('test_clients.csv',[dict(checkpoint=record['id'],arm=record['arm'],seed=record['seed'],family=record['family'],client=cid,city=c['city'],cold=c['cold'],**result)]);del model
 target=HERE/'losses'/(record['id']+'.npz');np.savez_compressed(target,**losses);return dict(checkpoint=record['id'],arm=record['arm'],seed=record['seed'],family=record['family'],selected_round=record['selected_round'],metrics=e.average(scores,clients,np),loss_file=str(target.relative_to(HERE)),loss_sha256=sha(target))
def worker(started):
 import numpy as np
 import torch
 f=module('original_v4',BASE/'fedst_traffic_v4_full/run.py');e=module('frozen_eval',FINAL/'run.py');e.HERE=HERE;e.s=None;f.s.p.HERE=HERE;clock=lambda:time.perf_counter()-started
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;assert '3060 Ti' in torch.cuda.get_device_name(0) and f.checkpoint_selftest()
 js('software.json',dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),cuda_devices=torch.cuda.device_count()))
 proof=read(HERE/'provenance.json');verify(proof);clients=f.s.p.prepare();f.v.seed(73);initial=f.v.cpu_state(f.v.STGCN());assert sum(z.numel() for z in initial.values())==26636;new=[]
 for arm in ARMS:
  new.append(train_arm(arm,clients,initial,f,e,clock));js('new_checkpoints.json',dict(records=new,test_values_decoded=0))
 assert len(new)==4 and all(sha(ROOT/r['path'])==r['sha256'] for r in new);js('stage0_audit.json',dict(passed=True,new_arms=4,rounds=50,fp32_dev_complete=True,checkpoint_sha256={r['id']:r['sha256'] for r in new},test_values_decoded=0,elapsed_seconds=clock()))
 del clients;torch.cuda.empty_cache();assert clock()+180<LIMIT-5,'Insufficient budget for complete frozen statistics; TEST remains sealed'
 verify(proof);assert not (HERE/'test_unsealed.json').exists();js('test_unsealed.json',dict(stage0_passed=True,checkpoint_set_locked=True,elapsed_seconds=clock(),one_time_inference=True));torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
 clients=e.prepare('TEST',np,torch);records=read(FINAL/'checkpoint_manifest.json')['records']+new;reference={r['checkpoint']:r for r in read(FINAL/'test_metrics.json')};summaries=[];replay=[]
 for record in records:
  assert sha(ROOT/record['path'])==record['sha256'];r=test_one(record,clients[record['family']],f.s,e,np,torch)
  if record['id'] in reference:
   delta=max(abs(r['metrics'][k]-reference[record['id']]['metrics'][k]) for k in r['metrics']);assert delta<=1e-3,(record['id'],delta);replay.append(dict(checkpoint=record['id'],max_metric_error=delta,passed=True))
  summaries.append(r);js('test_metrics.json',summaries);write('historical_test_replay.csv',replay);print('TEST',record['id'],round(clock(),2),flush=True)
 for family,cc in clients.items():
  scores=[]
  for cid,c in enumerate(cc):
   score,_=e.test_eval(None,c,None,cid,f.s,np,torch);scores.append(score);append('test_clients.csv',[dict(checkpoint='persistence_'+family,arm='persistence',seed=0,family=family,client=cid,city=c['city'],cold=c['cold'],**score)])
  summaries.append(dict(checkpoint='persistence_'+family,arm='persistence',seed=0,family=family,selected_round=0,metrics=e.average(scores,cc,np)))
 js('test_metrics.json',summaries);write('loss_manifest.csv',[dict(checkpoint=r['checkpoint'],family=r['family'],seed=r['seed'],loss_file=r['loss_file'],sha256=r['loss_sha256'],columns='Mean12,H3,H6,H12') for r in summaries if 'loss_file' in r]);verify(proof)
 import statistical
 statistical.execute();verify(proof);js('worker_completion.json',dict(complete=True,new_arms=4,rounds=50,old_checkpoints=24,new_checkpoints=4,test_values_decoded=read(HERE/'test_data_audit.json')['test_values_decoded'],elapsed_seconds=clock(),historical_files_unchanged=True))
def main():
 started=time.perf_counter();assert not (HERE/'provenance.json').exists(),'Refusing overwrite';proof=preflight();(HERE/'losses').mkdir();remaining=LIMIT-(time.perf_counter()-started)-7
 child=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',__file__,'--worker',str(started)]);code=child.wait();verify(proof);status=read(HERE/'worker_completion.json') if (HERE/'worker_completion.json').exists() else dict(complete=False,test_values_decoded=read(HERE/'test_data_audit.json')['test_values_decoded'] if (HERE/'test_data_audit.json').exists() else 0)
 status.update(total_seconds=time.perf_counter()-started,worker_exit_code=code,budget_seconds=LIMIT,deadline='independent OS GNU timeout SIGKILL',historical_files_unchanged=True);js('completion.json',status)
 remain=LIMIT-(time.perf_counter()-started)-1
 if remain>0:r=subprocess.run(['timeout','--signal=KILL',f'{remain:.3f}s',sys.executable,'-B',str(HERE/'report.py')]);status['report_complete']=r.returncode==0
 status.update(total_seconds=time.perf_counter()-started,budget_compliant=time.perf_counter()-started<=LIMIT);js('completion.json',status)
 if (HERE/'RESULTS.md').exists():
  p=HERE/'RESULTS.md';p.write_text(p.read_text().replace('[[TOTAL_RUNTIME]]',f"{status['total_seconds']:.2f}"))
 print('COMPLETE',json.dumps(status),flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(float(sys.argv[2]))
 else:main()
