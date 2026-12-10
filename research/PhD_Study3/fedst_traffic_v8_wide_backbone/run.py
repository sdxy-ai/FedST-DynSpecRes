import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,csv,time,hashlib,subprocess,importlib.util,random,math,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent;LIMIT=int(os.environ.get('FEDST_TIME_LIMIT', '1800'));ARMS=['fedavg','fedbn','specres','dynspec'];MICRO=512
V1=BASE/'fedst_traffic_v1';V7=BASE/'fedst_traffic_v7_q2_baselines_sig'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(name,x):
 p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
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
 historical={};old=read(V7/'provenance.json')['historical_sha256']
 def lock(p,expected=None):
  digest=sha(p)
  if expected:assert digest==expected,str(p)
  historical[str(p.relative_to(ROOT))]=digest
 for folder,base in [(BASE/'fedst_traffic_v0',BASE/'fedst_traffic_v0/data'),(V1,V1/'data/PEMS04')]:
  lock(folder/'download.json')
  for r in read(folder/'download.json')['files']:
   p=base/r['name'];assert p.stat().st_size==r['bytes'];lock(p,r['sha256'])
 for n in ['client_stats.csv','data_audit.json','partition_PEMS04.npz','partition_PEMS08.npz']:
  p=V1/n;lock(p,old[str(p.relative_to(ROOT))])
 for n in ['fedst_traffic_v0/run.py','fedst_traffic_v1/run.py','fedst_traffic_v2/run.py','fedst_traffic_v3/run.py','fedst_traffic_v4_full/run.py','fedst_traffic_v7_q2_baselines_sig/statistical.py','fedst_traffic_v7_q2_baselines_sig/expanded_test_table.csv','fedst_traffic_v7_q2_baselines_sig/PROTOCOL.md']:
  p=BASE/n;lock(p,old.get(str(p.relative_to(ROOT))))
 proof=dict(historical_sha256=historical,new_source_sha256={n:sha(HERE/n) for n in ['run.py','model.py','statistical.py','report.py','verify_results.py','PROTOCOL.md']},network_access_used=False,training_test_values_decoded=0)
 js('provenance.json',proof);verify(proof);return proof
def verify(p):
 assert all(sha(ROOT/n)==h for n,h in p['historical_sha256'].items())
 assert all(sha(HERE/n)==h for n,h in p['new_source_sha256'].items())
def shared(state,arm):return {k:z for k,z in state.items() if not k.startswith(('res_u.','res_v.','gates.')) and not (arm=='fedbn' and k.startswith('norms.'))}
def save_pt(path,payload,torch):
 tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
def average(scores,clients,np):
 result={k:float(np.mean([r[k] for r in scores])) for k in ['mae','rmse','h3','h6','h12']}
 for name,test in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems04',lambda c:c['city']=='PEMS04'),('pems08',lambda c:c['city']=='PEMS08')]:result[name+'_mae']=float(np.mean([r['mae'] for r,c in zip(scores,clients) if test(c)]))
 return result
def epoch(m,opt,c,rnd,cid,ep,f):
 torch=f.torch;F=f.F;gen=torch.Generator(device='cuda:0').manual_seed(73000019+rnd*100003+cid*1009+ep*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');m.train();total=torch.zeros((),device='cuda:0');count=0
 for start in range(0,len(order),1024):
  ids=order[start:start+1024];opt.zero_grad(set_to_none=True)
  for p in range(0,len(ids),MICRO):
   b=c['train'][ids[p:p+MICRO]]
   with torch.autocast('cuda',dtype=torch.bfloat16):prediction=m(b[:,:,:12].unsqueeze(1),c['S'])
   fit=F.l1_loss(prediction.float(),b[:,:,12:]);loss=fit
   if m.residual:loss=loss+.0005*sum(z.square().sum() for z in m.residuals())
   if m.arm=='dynspec':loss=loss+.0005*sum(z.square().sum() for g in m.gates for z in g.parameters())
   (loss*(len(b)/len(ids))).backward();total+=fit.detach()*len(b);count+=len(b)
  opt.step()
 value=float(total/count);assert math.isfinite(value);return value
def evaluate(m,c,f,bf16=False,sequence=False,gate=False):
 torch=f.torch;np=f.np;m.eval();ab=torch.zeros(12,device='cuda:0');sq=ab.clone();count=0;seq=[];col=[[],[]];high=[];low=[]
 if gate:m.track_gates=True
 with torch.no_grad():
  for start in range(0,len(c['dev']),MICRO):
   b=c['dev'][start:start+MICRO]
   with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):pred=m(b[:,:,:12].unsqueeze(1),c['S'])
   error=(pred.float()-b[:,:,12:])*c['std'];absolute=error.abs();ab+=absolute.sum((0,1));sq+=error.square().sum((0,1));count+=error.shape[0]*error.shape[1]
   if sequence:seq.append(torch.stack([absolute.mean((1,2)),absolute[:,:,2].mean(1),absolute[:,:,5].mean(1),absolute[:,:,11].mean(1)],1).cpu().numpy())
   if gate:
    flow=b[:,:,:12].mean((1,2));high.append((flow>=c['qhi']).cpu().numpy());low.append((flow<=c['qlo']).cpu().numpy())
    for layer,g in enumerate(m.last_gates):col[layer].append(g.float().mean(1).cpu().numpy())
 a=(ab/count).cpu().numpy();b=(sq/count).cpu().numpy();metrics=dict(mae=float(a.mean()),rmse=float(np.sqrt(b.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11]));sequence_array=np.concatenate(seq) if sequence else None;gate_rows=[]
 if sequence:assert abs(float(sequence_array[:,0].astype(np.float64).mean())-metrics['mae'])<=1e-3
 if gate:
  hi=np.concatenate(high);lo=np.concatenate(low)
  for layer in range(2):
   values=np.concatenate(col[layer])
   for k in range(3):
    hh=values[hi,k];ll=values[lo,k];hm=float(hh.mean()) if len(hh) else None;lm=float(ll.mean()) if len(ll) else None
    gate_rows.append(dict(block=layer,order=k,windows=len(values),high_windows=int(hi.sum()),low_windows=int(lo.sum()),gate_mean=float(values[:,k].mean()),gate_std=float(values[:,k].std()),gate_min=float(values[:,k].min()),gate_max=float(values[:,k].max()),high_mean=hm,low_mean=lm,high_minus_low=hm-lm if hm is not None and lm is not None else None,absolute_high_low_difference=abs(hm-lm) if hm is not None and lm is not None else None,train_q25_raw=c['qlo']*c['std']+c['mean'],train_q75_raw=c['qhi']*c['std']+c['mean']))
 return metrics,sequence_array,gate_rows
def startup(clients,f,Wide):
 global MICRO
 torch=f.torch;np=f.np;v=f.v
 v.seed(73);initial=v.cpu_state(Wide());templates=[]
 for cid in range(8):
  m=Wide('specres');m.load_state_dict(initial,strict=False);templates.append(v.cpu_state(m))
 models={a:Wide(a).cuda().eval() for a in ARMS}
 for a,m in models.items():m.load_state_dict(templates[0] if a in ['specres','dynspec'] else initial,strict=a!='dynspec')
 x=clients[0]['train'][:2,:,:12].unsqueeze(1);S=clients[0]['S'];models['dynspec'].track_gates=True
 out={a:m(x,S) for a,m in models.items()};difference=max(float((z-out['fedavg']).abs().max().detach()) for z in out.values());assert difference==0
 assert all(torch.equal(g,torch.ones_like(g)) for g in models['dynspec'].last_gates)
 f.F.l1_loss(out['fedbn'],clients[0]['train'][:2,:,12:]).backward();norm_grad=sum(float(p.grad.norm()) for p in models['fedbn'].norms.parameters());assert norm_grad>0
 dyn=models['dynspec'];f.F.l1_loss(out['dynspec'],clients[0]['train'][:2,:,12:]).backward();gate0=sum(float(p.grad.norm()) for p in dyn.gates.parameters());assert gate0==0
 opt=torch.optim.Adam(dyn.res_v.parameters(),lr=.003);opt.step();dyn.zero_grad(set_to_none=True);f.F.l1_loss(dyn(x,S),clients[0]['train'][:2,:,12:]).backward();gate1=sum(float(p.grad.norm()) for p in dyn.gates.parameters());assert gate1>0
 configurations=[]
 for arm,m in models.items():
  state=v.cpu_state(m);public=shared(state,arm);num=sum(z.numel() for z in public.values());private=sum(p.numel() for p in m.parameters())-num
  if arm=='fedavg':assert num==191852 and private==0
  if arm=='fedbn':assert num==191500 and private==352
  if arm=='specres':assert num==191852 and private==1408
  if arm=='dynspec':assert num==191852 and private==1942
  preserved={k:z.clone() for k,z in state.items() if k not in public};m.load_state_dict(shared(initial,arm),strict=False);assert all(torch.equal(m.state_dict()[k].cpu(),z) for k,z in preserved.items())
  configurations.append(dict(arm=arm,shared_parameters=num,private_parameters=private,total_client_parameters=num+private,private_fraction=private/(num+private),private_to_shared_fraction=private/num,up_bytes_per_round=num*4*8,down_bytes_per_round=num*4*8,layernorm_parameters=352,rank=2,hidden=88))
 del models,m,dyn,out,opt,x;torch.cuda.empty_cache();memory=[];largest=max(clients,key=lambda c:len(c['nodes']))
 with torch.random.fork_rng(devices=[0]):
  for candidate in [512,256,128]:
   try:
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();m=Wide('dynspec').cuda();m.load_state_dict(templates[0],strict=False);size=min(1024,largest['train_count'])
    for p in range(0,size,candidate):
     b=largest['train'][p:p+candidate]
     with torch.autocast('cuda',dtype=torch.bfloat16):pred=m(b[:,:,:12].unsqueeze(1),largest['S'])
     (f.F.l1_loss(pred.float(),b[:,:,12:])*(len(b)/size)).backward()
    torch.cuda.synchronize();memory.append(dict(microbatch=candidate,passed=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),max_nodes=len(largest['nodes'])));MICRO=candidate;del m,pred,b;break
   except torch.cuda.OutOfMemoryError:
    memory.append(dict(microbatch=candidate,passed=False,reason='CUDA OOM'))
    if 'm' in locals():del m
    torch.cuda.empty_cache()
  else:raise RuntimeError('No pre-registered microbatch fits')
 torch.cuda.empty_cache();write('configuration.csv',configurations);js('startup_checks.json',dict(initial_prediction_max_difference=difference,layernorm_task_gradient=norm_grad,initial_gate_gradient=gate0,gate_gradient_after_V_update=gate1,private_broadcast_preserved=True,logical_batch=1024,microbatch=MICRO,memory_tests=memory));return initial,templates,configurations
def train_arm(arm,clients,initial,templates,config,f,Wide,clock):
 torch=f.torch;np=f.np;v=f.v;folder=HERE/arm;folder.mkdir();v.seed(73);models=[Wide(arm).cuda() for _ in range(8)]
 for cid,m in enumerate(models):m.load_state_dict(templates[cid] if arm in ['specres','dynspec'] else initial,strict=arm!='dynspec')
 opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models];server=shared(initial,arm);history=[];clienthistory=[];best=None;best_states=None;begin=time.perf_counter()
 for rnd in range(50):
  tick=time.perf_counter();snapshots=[];scores=[];clientrows=[]
  for cid,(m,o,c) in enumerate(zip(models,opts,clients)):
   m.load_state_dict(server,strict=False);losses=[epoch(m,o,c,rnd,cid,ep,f) for ep in range(2)];score,_,_=evaluate(m,c,f,bf16=True);scores.append(score);snapshots.append(v.cpu_state(m));clientrows.append(dict(arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_l1=float(np.mean(losses)),**score))
  messages=[shared(s,arm) for s in snapshots];assert sum(z.numel()*z.element_size() for z in messages[0].values())*8==config['up_bytes_per_round'];assert all(not k.startswith(('res_u.','res_v.','gates.')) for m in messages for k in m)
  if arm=='fedbn':assert all(not k.startswith('norms.') for m in messages for k in m)
  server=v.average_shared(messages,[c['train_count'] for c in clients]);row=dict(arm=arm,round=rnd+1,**average(scores,clients,np),up_bytes=config['up_bytes_per_round'],down_bytes=config['down_bytes_per_round'],train_dev_seconds=time.perf_counter()-tick)
  if best is None or row['mae']<best['mae']:best=row.copy();best_states=snapshots
  history.append(row);clienthistory.extend(clientrows)
  payload=dict(arm=arm,seed=73,round=rnd+1,models=snapshots,adam=[f.cpu(o.state_dict()) for o in opts],server=f.cpu(server),best=best,best_states=best_states,history=history,clients=clienthistory,rng=dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),elapsed_seconds=clock(),microbatch=MICRO,logical_batch=1024,source_sha256=read(HERE/'provenance.json')['new_source_sha256'],test_values_decoded=0)
  save_pt(folder/'latest_training.pt',payload,torch);write(arm+'/curves.csv',history);write(arm+'/clients.csv',clienthistory);js('progress.json',dict(arm=arm,round=rnd+1,elapsed_seconds=clock(),test_values_decoded=0))
  if rnd==0:
   chk=torch.load(folder/'latest_training.pt',map_location='cpu',weights_only=False);assert f.equal(chk['models'],snapshots) and all(f.equal(a,b.state_dict()) for a,b in zip(chk['adam'],opts)) and torch.equal(chk['rng']['cpu'],torch.get_rng_state());js(arm+'/checkpoint_verification.json',dict(models_exact=8,adam_exact=8,rng_saved=list(chk['rng']),passed=True))
  if (rnd+1)%5==0:print('ROUND',arm,rnd+1,round(row['train_dev_seconds'],2),round(clock(),2),flush=True)
 selected=folder/'selected.pt';save_pt(selected,dict(states=best_states,selected_round=best['round'],arm=arm,hidden=88),torch);frozen=torch.load(selected,map_location='cpu',weights_only=False);assert frozen['selected_round']==best['round'];best_states=frozen['states']
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;scores=[];checks=[]
 for cid,(state,c) in enumerate(zip(best_states,clients)):
  m=Wide(arm).cuda().eval();m.load_state_dict(state);score,seq,_=evaluate(m,c,f,sequence=True);delta=abs(score['mae']-float(seq[:,0].astype(np.float64).mean()));assert delta<=1e-3;scores.append(score);checks.append(dict(client=cid,aggregate_mae=score['mae'],window_mean_mae=float(seq[:,0].astype(np.float64).mean()),absolute_error=delta,passed=True));write(arm+'/fp32_dev_clients.csv',[dict(client=i,**z) for i,z in enumerate(scores)]);del m
 fp=average(scores,clients,np);assert all(math.isfinite(z) for z in fp.values());record=dict(id='wide_'+arm+'_73',path=str(selected.relative_to(ROOT)),sha256=sha(selected),seed=73,family='0408',selected_round=best['round'],dev_bf16=best,expected_dev=fp,**config,train_dev_seconds=sum(z['train_dev_seconds'] for z in history),arm_wall_seconds=time.perf_counter()-begin,microbatch=MICRO)
 js(arm+'/fp32_selected_check.json',dict(selected_round=best['round'],selection_unchanged=True,metrics=fp,clients=scores,independent_window_mean_checks=checks,test_values_decoded=0));js(arm+'/summary.json',record);print('ARM_COMPLETE',arm,round(record['arm_wall_seconds'],2),round(clock(),2),flush=True)
 del models,opts,snapshots,best_states,server,payload,chk;torch.cuda.empty_cache();torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;return record
def prepare_test(f,thresholds):
 assert read(HERE/'stage0_audit.json')['passed'] and (HERE/'test_unsealed.json').exists();np=f.np;torch=f.torch;stats=rows(V1/'client_stats.csv');clients=[];audit=[]
 for city,path in [('PEMS04',V1/'data/PEMS04/pems04.npz'),('PEMS08',BASE/'fedst_traffic_v0/data/pems08.npz')]:
  with zipfile.ZipFile(path) as archive:
   with archive.open('data.npy') as stream:
    ver=np.lib.format.read_magic(stream);shape,fortran,dtype=np.lib.format._read_array_header(stream,ver);assert not fortran;start=int(.8*shape[0]);stride=shape[1]*shape[2]*dtype.itemsize;stream.seek(stream.tell()+start*stride);blob=stream.read((shape[0]-start)*stride);assert len(blob)==(shape[0]-start)*stride;values=np.frombuffer(blob,dtype=dtype).reshape(shape[0]-start,*shape[1:])[:,:,0].astype(np.float32,copy=True)
  with np.load(V1/f'partition_{city}.npz') as part:member=part['membership'];adj=part['adjacency']
  for rid in range(4):
   cid=len(clients);r=stats[cid];nodes=np.where(member==rid)[0];mean=float(r['mean']);std=float(r['std']);assert r['city']==city;dev=torch.tensor((values[:,nodes]-mean)/std,device='cuda:0').unfold(0,24,1);assert start+len(dev)+22==shape[0]-1;local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5
   clients.append(dict(dev=dev,S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0'),mean=mean,std=std,nodes=nodes,city=city,cold=r['cold']=='True',qlo=thresholds[cid][0],qhi=thresholds[cid][1]))
  audit.append(dict(city=city,total_steps=shape[0],start=start,end=shape[0],windows=shape[0]-start-23,first_input=start,last_target=shape[0]-1,test_values_decoded=(shape[0]-start)*shape[1]*shape[2]));del blob,values
 js('test_data_audit.json',dict(cities=audit,test_values_decoded=sum(a['test_values_decoded'] for a in audit)));return clients
def worker(started):
 import numpy as np
 import torch
 from model import Wide
 f=module('frozen_training_v4',BASE/'fedst_traffic_v4_full/run.py');f.s.p.HERE=HERE;clock=lambda:time.perf_counter()-started
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;assert torch.cuda.is_bf16_supported() and f.checkpoint_selftest()
 proof=read(HERE/'provenance.json');verify(proof);clients=f.s.p.prepare()
 if (HERE/'new_checkpoints.json').exists():
  f.v.seed(73);initial=f.v.cpu_state(Wide());templates=[]
  for cid in range(8):
   m=Wide('specres');m.load_state_dict(initial,strict=False);templates.append(f.v.cpu_state(m))
  configs=[{k:(r[k] if k=='arm' else float(r[k]) if 'fraction' in k else int(r[k])) for k in r} for r in rows(HERE/'configuration.csv')]
  globals()['MICRO']=read(HERE/'startup_checks.json')['microbatch']
 else:initial,templates,configs=startup(clients,f,Wide)
 thresholds=[]
 for cid,c in enumerate(clients):
  history=c['train'][:,:,:12].mean((1,2));lo=float(torch.quantile(history,.25));hi=float(torch.quantile(history,.75));thresholds.append((lo,hi))
 write('train_thresholds.csv',[dict(client=i,city=c['city'],q25_normalized=lo,q75_normalized=hi,q25_raw=lo*c['std']+c['mean'],q75_raw=hi*c['std']+c['mean']) for i,(c,(lo,hi)) in enumerate(zip(clients,thresholds))]);js('software.json',dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),logical_batch=1024,microbatch=MICRO))
 new=read(HERE/'new_checkpoints.json')['records'] if (HERE/'new_checkpoints.json').exists() else []
 for arm,config in zip(ARMS,configs):
  existing=[r for r in new if r['arm']==arm]
  if existing:
   assert len(existing)==1 and sha(ROOT/existing[0]['path'])==existing[0]['sha256'] and len(rows(HERE/arm/'curves.csv'))==50
   continue
  new.append(train_arm(arm,clients,initial,templates,config,f,Wide,clock));js('new_checkpoints.json',dict(records=new,test_values_decoded=0))
 assert len(new)==4 and all(sha(ROOT/r['path'])==r['sha256'] for r in new);verify(proof);js('stage0_audit.json',dict(passed=True,arms=4,rounds=50,fp32_dev_complete=True,checkpoint_sha256={r['id']:r['sha256'] for r in new},test_values_decoded=0,elapsed_seconds=clock()))
 assert clock()+35<LIMIT-5,'Insufficient remaining budget; TEST remains sealed';del clients,initial,templates;torch.cuda.empty_cache();js('test_unsealed.json',dict(stage0_passed=True,checkpoint_set_locked=True,elapsed_seconds=clock(),one_time_inference=True));torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest');clients=prepare_test(f,thresholds);summaries=[]
 for record in new:
  assert sha(ROOT/record['path'])==record['sha256'];ck=torch.load(ROOT/record['path'],map_location='cpu',weights_only=False);assert ck['selected_round']==record['selected_round'];scores=[];loss={}
  for cid,(state,c) in enumerate(zip(ck['states'],clients)):
   m=Wide(record['arm']).cuda().eval();m.load_state_dict(state);m.requires_grad_(False);score,seq,gates=evaluate(m,c,f,sequence=True,gate=record['arm']=='dynspec');scores.append(score);loss['c'+str(cid)]=seq;append('test_clients.csv',[dict(checkpoint=record['id'],arm=record['arm'],client=cid,city=c['city'],cold=c['cold'],**score)])
   if gates:append('test_gate_diagnostics.csv',[dict(client=cid,city=c['city'],cold=c['cold'],precision='FP32',**r) for r in gates])
   js(record['arm']+f'/test_client_{cid}.json',dict(metrics=score,gate_components=len(gates)));del m
  target=HERE/'losses'/(record['id']+'.npz');np.savez_compressed(target,**loss);summaries.append(dict(checkpoint=record['id'],arm=record['arm'],seed=73,family='0408',selected_round=record['selected_round'],metrics=average(scores,clients,np),loss_file=str(target.relative_to(HERE)),loss_sha256=sha(target)));js('test_metrics.json',summaries);print('TEST',record['arm'],round(clock(),2),flush=True)
 write('loss_manifest.csv',[dict(checkpoint=r['checkpoint'],family='0408',seed=73,loss_file=r['loss_file'],sha256=r['loss_sha256'],columns='Mean12,H3,H6,H12') for r in summaries]);verify(proof)
 import statistical
 statistical.execute();verify(proof);js('worker_completion.json',dict(complete=True,arms=4,rounds=50,elapsed_seconds=clock(),training_test_values_decoded=0,test_values_decoded=read(HERE/'test_data_audit.json')['test_values_decoded'],historical_files_unchanged=True,microbatch=MICRO))
def main():
 started=time.perf_counter();assert not (HERE/'provenance.json').exists(),'Refusing overwrite';proof=preflight();(HERE/'losses').mkdir();remaining=LIMIT-(time.perf_counter()-started)-8
 child=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',__file__,'--worker',str(started)]);code=child.wait();verify(proof);status=read(HERE/'worker_completion.json') if (HERE/'worker_completion.json').exists() else dict(complete=False,training_test_values_decoded=0,test_values_decoded=read(HERE/'test_data_audit.json')['test_values_decoded'] if (HERE/'test_data_audit.json').exists() else 0)
 status.update(total_seconds=time.perf_counter()-started,worker_exit_code=code,budget_seconds=LIMIT,deadline='independent OS GNU timeout SIGKILL',historical_files_unchanged=True);js('completion.json',status)
 for script in ['report.py','verify_results.py']:
  remaining=LIMIT-(time.perf_counter()-started)-1
  if remaining>0:r=subprocess.run(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B',str(HERE/script)]);status[script+'_complete']=r.returncode==0
 status.update(total_seconds=time.perf_counter()-started,budget_compliant=time.perf_counter()-started<=LIMIT);js('completion.json',status)
 if (HERE/'RESULTS.md').exists():
  p=HERE/'RESULTS.md';p.write_text(p.read_text(encoding='utf-8').replace('[[TOTAL_RUNTIME]]',f"{status['total_seconds']:.2f}"),encoding='utf-8')
 print('COMPLETE',json.dumps(status),flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(float(sys.argv[2]))
 else:main()
