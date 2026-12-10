import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import csv,json,time,hashlib,sys,subprocess,importlib.util,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1];LIMIT=int(os.environ.get('FEDST_TIME_LIMIT', '900'))
V0=BASE/'fedst_traffic_v0';V1=BASE/'fedst_traffic_v1';V2=BASE/'fedst_traffic_v2';V3=BASE/'fedst_traffic_v3';V4=BASE/'fedst_traffic_v4_full';V5=BASE/'fedst_traffic_v5_pems0307';V6=BASE/'fedst_traffic_v6_cycle_gate'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(name,x):
 p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def write(name,data):
 if not data:return
 p=HERE/name;t=p.with_suffix('.tmp')
 with t.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 t.replace(p)
def inventory():
 records=[];files={}
 def lock(p,expected=None):
  digest=sha(p)
  if expected:assert digest==expected,str(p)
  files[str(p.relative_to(ROOT))]=digest;return digest
 def add(id,folder,arm,seed,family,core=False,ref=None,key=None,alias=None):
  path=folder/(('cycle' if arm=='cycle' else arm)+'_selected.pt');ref=ref or folder/'fp32_selected_check.json';key=key or arm
  historical=read(ref);score=historical if arm=='cycle' else historical['arms'][key]
  record=dict(id=id,path=str(path.relative_to(ROOT)),sha256=lock(path) if path.exists() else None,present=path.exists(),arm=arm,seed=seed,family=family,core=core,selected_round=score['selected_round'],expected_dev=score['metrics'],reference=str(ref.relative_to(ROOT)),reference_key=key,alias=alias)
  if arm in ['dynspec','cycle']:record['gate_reference']=str((folder/'gate_diagnostics.csv').relative_to(ROOT));lock(folder/'gate_diagnostics.csv')
  lock(ref);records.append(record)
 for arm in ['local','temporal','fedprox','fedavg']:
  add('v1_'+arm+'_73',V1,arm,73,'0408',arm=='fedavg',V3/'fp32_selected_check.json' if arm in ['local','temporal'] else None,'v1_'+arm if arm in ['local','temporal'] else arm,'v2/FedAvg seed73; inherited v1 checkpoint' if arm=='fedavg' else None)
 add('v2_specres_73',V1,'specres',73,'0408',alias='v2/SpecRes seed73; inherited v1 checkpoint')
 for seed in [74,75]:
  for arm in ['fedavg','specres','dualres']:add(f'v2_{arm}_{seed}',V2/f'seed{seed}',arm,seed,'0408',arm=='fedavg')
 for arm in ['fedrep','ditto','specres','dynspec']:add(f'v3_{arm}_73',V3,arm,73,'0408',arm in ['specres','dynspec'])
 for seed in [74,75]:
  for arm in ['specres','dynspec']:add(f'v4_{arm}_{seed}',V4/f'seed{seed}',arm,seed,'0408',True)
 for arm in ['local','fedavg','specres','dynspec']:add('v5_'+arm+'_73',V5,arm,73,'0307',True)
 add('v6_cycle_73',V6,'cycle',73,'0307')
 for folder,base in [(V0,V0/'data'),(V1,V1/'data/PEMS04'),(V5,V5)]:
  download=read(folder/'download.json');lock(folder/'download.json')
  for item in download['files']:
   path=base/(item.get('name') or item['path']);assert path.stat().st_size==item['bytes'];lock(path,item['sha256'])
 for folder,cities in [(V1,['PEMS04','PEMS08']),(V5,['PEMS03','PEMS07'])]:
  for city in cities:lock(folder/f'partition_{city}.npz')
  for name in ['client_stats.csv','data_audit.json']:lock(folder/name)
 for folder in [V0,V1,V2,V3,V4,V5,V6]:
  lock(folder/'run.py')
  for name in ['RESULTS.md','run_manifest.json']:
   if (folder/name).exists():lock(folder/name)
 manifest=dict(records=records,core_missing=[r['id'] for r in records if r['core'] and not r['present']],optional_missing=[r['id'] for r in records if not r['core'] and not r['present']],seed73_lineage='v2 RESULTS.md explicitly inherits v1 seed73; no replacement training',test_values_decoded=0)
 js('checkpoint_manifest.json',manifest)
 text='\n\n## 已锁定的真实检查点清单\n\n|ID|原路径（仓库根相对）|SHA256|固定选轮|历史FP32 DEV MAE|核心|\n|---|---|---|---:|---:|---|\n'
 for r in records:text+=f"|{r['id']}|{r['path']}|{r['sha256'] or 'MISSING'}|{r['selected_round']}|{r['expected_dev']['mae']:.9f}|{r['core']}|\n"
 text+='\n核心缺失：'+str(manifest['core_missing'])+'；非核心缺失：'+str(manifest['optional_missing'])+'。\n'
 with (HERE/'PROTOCOL.md').open('a',encoding='utf-8') as f:f.write(text)
 proof=dict(historical_sha256=files,protocol_sha256=sha(HERE/'PROTOCOL.md'),manifest_sha256=sha(HERE/'checkpoint_manifest.json'),source_sha256={n:sha(HERE/n) for n in ['run.py','analyze.py']},network_access_used=False,test_values_decoded=0)
 js('provenance.json',proof);verify(proof);return manifest,proof
def verify(proof):
 assert all(sha(ROOT/p)==h for p,h in proof['historical_sha256'].items())
 assert sha(HERE/'PROTOCOL.md')==proof['protocol_sha256'] and sha(HERE/'checkpoint_manifest.json')==proof['manifest_sha256']
 assert all(sha(HERE/p)==h for p,h in proof['source_sha256'].items())
def engine():
 spec=importlib.util.spec_from_file_location('frozen_traffic3',V3/'run.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);return s
def prepare(stage,np,torch):
 if stage=='TEST':
  assert read(HERE/'stage0_audit.json')['passed'] and (HERE/'test_unsealed.json').exists()
 clients={};audit=[]
 for family,folder,cities in [('0408',V1,['PEMS04','PEMS08']),('0307',V5,['PEMS03','PEMS07'])]:
  stats=rows(folder/'client_stats.csv');metadata=read(folder/'data_audit.json')['cities'];clients[family]=[]
  for city in cities:
   old=next(a for a in metadata if a['city']==city)
   path=V0/'data/pems08.npz' if city=='PEMS08' else V1/'data/PEMS04/pems04.npz' if city=='PEMS04' else V5/f'data/{city}/{city}.npz'
   with zipfile.ZipFile(path) as archive:
    with archive.open('data.npy') as stream:
     version=np.lib.format.read_magic(stream);shape,fortran,dtype=np.lib.format._read_array_header(stream,version);assert not fortran and list(shape)==old['shape']
     header_end=stream.tell();tr=int(.6*shape[0]);dv=int(.8*shape[0]);start,end=(tr,dv) if stage=='DEV' else (dv,shape[0]);stride=shape[1]*shape[2]*dtype.itemsize
     if stage=='DEV':
      blob=stream.read(dv*stride);assert len(blob)==dv*stride;values=np.frombuffer(blob,dtype=dtype).reshape(dv,*shape[1:])[tr:dv,:,0].astype(np.float32,copy=True)
     else:
      stream.seek(header_end+dv*stride);blob=stream.read((end-start)*stride);assert len(blob)==(end-start)*stride;values=np.frombuffer(blob,dtype=dtype).reshape(end-start,*shape[1:])[:,:,0].astype(np.float32,copy=True)
   assert np.isfinite(values).all()
   with np.load(folder/f'partition_{city}.npz') as part:member=part['membership'];adj=part['adjacency'];sensor_ids=part['sensor_ids'] if 'sensor_ids' in part else np.arange(shape[1])
   if city=='PEMS03':assert np.array_equal(sensor_ids,np.array([int(v) for v in (V5/'data/PEMS03/PEMS03.txt').read_text().split()]))
   for region in range(4):
    cid=len(clients[family]);r=stats[cid];nodes=np.where(member==region)[0];assert r['city']==city and len(nodes)==int(r['nodes']) and int(r['dev_start'])==tr and int(r['dev_end'])==dv
    mean=float(r['mean']);std=float(r['std']);data=torch.tensor((values[:,nodes]-mean)/std,device='cuda:0').unfold(0,24,1);assert start+len(data)+22==end-1
    local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5
    clients[family].append(dict(dev=data,S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0'),city=city,cold=r['cold']=='True',mean=mean,std=std,nodes=len(nodes),history_steps=int(r['train_end'])-int(r['train_start']),window_start=start,window_end=end))
   audit.append(dict(stage=stage,city=city,shape=list(shape),start=start,end=end,windows=end-start-23,test_values_decoded=(end-start)*shape[1]*shape[2] if stage=='TEST' else 0))
   del blob,values
 js(stage.lower()+'_data_audit.json',dict(cities=audit,test_values_decoded=sum(r['test_values_decoded'] for r in audit)));return clients
def make(s,r,state,c):
 arm=r['arm'];model=s.Dyn() if arm=='dynspec' or arm=='cycle' and any(k.startswith('gates.') for k in state) else s.p.Dual() if arm=='dualres' else s.v.STGCN(arm in ['specres','cycle'])
 model.load_state_dict(state,strict=True);model=model.cuda().eval();model.requires_grad_(False)
 if arm=='temporal':
  original=model.forward;model.forward=lambda x,S,temporal=False,fn=original:fn(x,S,True)
 if arm=='cycle':assert hasattr(model,'gates')==(c['history_steps']>=2016)
 return model
def average(scores,clients,np):
 a={k:float(np.mean([r[k] for r in scores])) for k in ['mae','rmse','h3','h6','h12']}
 for name,select in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold'])]+[(city.lower(),lambda c,city=city:c['city']==city) for city in sorted({c['city'] for c in clients})]:a[name+'_mae']=float(np.mean([r['mae'] for r,c in zip(scores,clients) if select(c)]))
 return a
def threshold(r,cid):
 rr=[a for a in rows(ROOT/r['gate_reference']) if int(a['client'])==cid and a['precision']=='FP32'];assert len(rr)==6
 lo=float(rr[0]['train_q25_raw']);hi=float(rr[0]['train_q75_raw']);assert all(float(z['train_q25_raw'])==lo and float(z['train_q75_raw'])==hi for z in rr);return lo,hi
def test_eval(m,c,r,cid,s,np,torch):
 active=hasattr(m,'gates') if m is not None else False;collection=[[[] for _ in range(3)] for _ in range(2)];high=[];low=[]
 if active:m.track_gates=True;qlo,qhi=threshold(r,cid)
 ab=torch.zeros(12,device='cuda:0');sq=ab.clone();count=0
 with torch.no_grad():
  for offset in range(0,len(c['dev']),512):
   b=c['dev'][offset:offset+512];x=b[:,:,:12].unsqueeze(1);pred=m(x,c['S']) if m is not None else b[:,:,11:12].expand(-1,-1,12)
   error=(pred-b[:,:,12:])*c['std'];ab+=error.abs().sum((0,1));sq+=error.square().sum((0,1));count+=error.shape[0]*error.shape[1]
   if active:
    level=x.mean((1,2,3));high.append((level>=(qhi-c['mean'])/c['std']).cpu().numpy());low.append((level<=(qlo-c['mean'])/c['std']).cpu().numpy())
    for block,g in enumerate(m.last_gates):
     means=g.float().mean(1).cpu().numpy()
     for order in range(3):collection[block][order].append(means[:,order])
 a=(ab/count).cpu().numpy();ss=(sq/count).cpu().numpy();score=dict(mae=float(a.mean()),rmse=float(np.sqrt(ss.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11]));gate=[]
 if active:
  hi=np.concatenate(high);lo=np.concatenate(low)
  for block in range(2):
   for order in range(3):
    val=np.concatenate(collection[block][order]);h=val[hi];l=val[lo];hm=float(h.mean()) if len(h) else None;lm=float(l.mean()) if len(l) else None
    gate.append(dict(checkpoint=r['id'],seed=r['seed'],family=r['family'],client=cid,city=c['city'],cold=c['cold'],precision='FP32',block=block,order=order,train_q25_raw=qlo,train_q75_raw=qhi,windows=len(val),high_windows=len(h),low_windows=len(l),gate_mean=float(val.mean()),gate_std=float(val.std()),high_mean=hm,low_mean=lm,high_minus_low=hm-lm if hm is not None and lm is not None else None))
 return score,gate
def worker(started):
 manifest=read(HERE/'checkpoint_manifest.json');proof=read(HERE/'provenance.json');verify(proof)
 if manifest['core_missing']:js('stage0_audit.json',dict(passed=False,reason='core_checkpoint_missing',missing=manifest['core_missing'],test_values_decoded=0));return
 import numpy as np
 import torch
 s=engine();torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
 assert '3060 Ti' in torch.cuda.get_device_name(0)
 clients=prepare('DEV',np,torch);dev=[];audit=[]
 for r in manifest['records']:
  if not r['present']:continue
  ck=torch.load(ROOT/r['path'],map_location='cpu',weights_only=False);assert ck['selected_round']==r['selected_round'] and len(ck['states'])==8;scores=[]
  for cid,(state,c) in enumerate(zip(ck['states'],clients[r['family']])):
   m=make(s,r,state,c);score=s.fp32_eval(m,c);scores.append(score);dev.append(dict(checkpoint=r['id'],seed=r['seed'],family=r['family'],arm=r['arm'],client=cid,city=c['city'],cold=c['cold'],**score));write('dev_clients.csv',dev);del m
  metrics=average(scores,clients[r['family']],np);difference=abs(metrics['mae']-r['expected_dev']['mae']);audit.append(dict(checkpoint=r['id'],expected_mae=r['expected_dev']['mae'],observed_mae=metrics['mae'],absolute_error=difference,passed=difference<=1e-3));write('dev_validation.csv',audit);print('DEV',r['id'],difference,round(time.perf_counter()-started,2),flush=True)
  if difference>1e-3:js('stage0_audit.json',dict(passed=False,reason='dev_mismatch',failed=[audit[-1]],test_values_decoded=0));return
 verify(proof);js('stage0_audit.json',dict(passed=True,checked=len(audit),max_dev_mae_error=max(x['absolute_error'] for x in audit),protocol_sha256=proof['protocol_sha256'],manifest_sha256=proof['manifest_sha256'],test_values_decoded=0,elapsed_seconds=time.perf_counter()-started));del clients;torch.cuda.empty_cache()
 assert not (HERE/'test_unsealed.json').exists();js('test_unsealed.json',dict(stage0_passed=True,protocol_sha256=proof['protocol_sha256'],manifest_sha256=proof['manifest_sha256'],checkpoint_set_locked=True,elapsed_seconds=time.perf_counter()-started,one_time_only=True))
 clients=prepare('TEST',np,torch);out=[];summaries=[];gate=[]
 for r in manifest['records']:
  if not r['present']:continue
  ck=torch.load(ROOT/r['path'],map_location='cpu',weights_only=False);scores=[]
  for cid,(state,c) in enumerate(zip(ck['states'],clients[r['family']])):
   m=make(s,r,state,c);score,gg=test_eval(m,c,r,cid,s,np,torch);scores.append(score);out.append(dict(checkpoint=r['id'],seed=r['seed'],family=r['family'],arm=r['arm'],client=cid,city=c['city'],cold=c['cold'],selected_round=r['selected_round'],**score));gate.extend(gg);write('test_clients.csv',out);write('test_gate_diagnostics.csv',gate);del m
  summaries.append(dict(checkpoint=r['id'],seed=r['seed'],family=r['family'],arm=r['arm'],selected_round=r['selected_round'],metrics=average(scores,clients[r['family']],np)));js('test_metrics.json',summaries);print('TEST',r['id'],round(time.perf_counter()-started,2),flush=True)
 for family,cc in clients.items():
  scores=[]
  for cid,c in enumerate(cc):
   score,_=test_eval(None,c,None,cid,s,np,torch);scores.append(score);out.append(dict(checkpoint='persistence_'+family,seed=0,family=family,arm='persistence',client=cid,city=c['city'],cold=c['cold'],selected_round=0,**score))
  summaries.append(dict(checkpoint='persistence_'+family,seed=0,family=family,arm='persistence',selected_round=0,metrics=average(scores,cc,np)))
 write('test_clients.csv',out);js('test_metrics.json',summaries);verify(proof);js('worker_completion.json',dict(complete=True,checkpoints=len(audit),test_client_rows=len(out),gate_rows=len(gate),test_values_decoded=read(HERE/'test_data_audit.json')['test_values_decoded'],elapsed_seconds=time.perf_counter()-started,historical_files_unchanged=True))
def main():
 started=time.perf_counter();assert not (HERE/'provenance.json').exists(),'Refusing a repeated final evaluation';manifest,proof=inventory()
 remaining=LIMIT-(time.perf_counter()-started)-6
 child=subprocess.Popen(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B','-u',__file__,'--worker',str(started)]);code=child.wait();verify(proof)
 status=read(HERE/'worker_completion.json') if (HERE/'worker_completion.json').exists() else dict(complete=False,test_values_decoded=read(HERE/'test_data_audit.json')['test_values_decoded'] if (HERE/'test_data_audit.json').exists() else 0)
 status.update(worker_exit_code=code,budget_seconds=LIMIT,total_seconds=time.perf_counter()-started,stage0_passed=(HERE/'stage0_audit.json').exists() and read(HERE/'stage0_audit.json')['passed'],historical_files_unchanged=True,deadline_enforcement='independent OS GNU timeout SIGKILL');js('completion.json',status)
 remaining=LIMIT-(time.perf_counter()-started)-1
 if remaining>0:
  report=subprocess.run(['timeout','--signal=KILL',f'{remaining:.3f}s',sys.executable,'-B',str(HERE/'analyze.py')]);status['report_complete']=report.returncode==0
 status['total_seconds']=time.perf_counter()-started;status['budget_compliant']=status['total_seconds']<=LIMIT;js('completion.json',status)
 if (HERE/'RESULTS.md').exists():
  path=HERE/'RESULTS.md';path.write_text(path.read_text(encoding='utf-8').replace('[[TOTAL_RUNTIME]]',f"{status['total_seconds']:.2f}"),encoding='utf-8')
 print('COMPLETE',json.dumps(status),flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(float(sys.argv[2]))
 else:main()
