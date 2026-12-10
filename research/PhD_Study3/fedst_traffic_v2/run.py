import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import csv,json,time,hashlib,zipfile,importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v1';ZERO=HERE.parent/'fedst_traffic_v0'
spec=importlib.util.spec_from_file_location('traffic1',OLD/'run.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
ARMS=['fedavg','specres','dualres'];SEEDS=[74,75];PRIVATE=('res_u.','res_v.','time_gamma.','time_beta.')
def js(name,x):(HERE/name).write_text(json.dumps(x,indent=2),encoding='utf-8')
def shared(x):return {k:z for k,z in x.items() if not k.startswith(PRIVATE)}

class Dual(v.STGCN):
 def __init__(self):
  super().__init__(True);self.time_gamma=nn.ParameterList([nn.Parameter(torch.zeros(32)) for _ in range(2)]);self.time_beta=nn.ParameterList([nn.Parameter(torch.zeros(32)) for _ in range(2)])
 def forward(self,x,S,temporal=False):
  last=x[:,0,:,-1:];h=x
  for block in range(2):
   a,b=self.times[block*2](h).chunk(2,1);h=a*torch.sigmoid(b)
   t1=torch.einsum('nm,bhmt->bhnt',S,h);t2=2*torch.einsum('nm,bhmt->bhnt',S,t1)-h
   kernel=self.spaces[block]+(self.res_u[block]@self.res_v[block]).reshape(3,32,32)
   h=F.relu(torch.einsum('kbhnt,khc->bcnt',torch.stack([h,t1,t2]),kernel)+self.space_biases[block][None,:,None,None])
   a,b=self.times[block*2+1](h).chunk(2,1);h=a*torch.sigmoid(b)
   h=(1+self.time_gamma[block][None,:,None,None])*h+self.time_beta[block][None,:,None,None]
  return last+self.head(h.permute(0,2,1,3).flatten(2))
def model_for(arm):return Dual() if arm=='dualres' else v.STGCN(arm=='specres')

def prepare():
 with (OLD/'client_stats.csv').open() as f:stats=list(csv.DictReader(f))
 audit=json.loads((OLD/'data_audit.json').read_text());clients=[]
 for city,n,base in [('PEMS04',307,OLD/'data/PEMS04'),('PEMS08',170,ZERO/'data')]:
  a=next(x for x in audit['cities'] if x['city']==city)
  with zipfile.ZipFile(base/f'{city.lower()}.npz') as z:
   with z.open('data.npy') as f:
    ver=np.lib.format.read_magic(f);shape,fortran,dtype=np.lib.format._read_array_header(f,ver);assert not fortran and shape==tuple(a['shape'])
    count=a['dev_end']*n*3;blob=f.read(count*dtype.itemsize);assert len(blob)==count*dtype.itemsize
    prefix=np.frombuffer(blob,dtype=dtype).reshape(a['dev_end'],n,3)[:,:,0].astype(np.float32,copy=True)
  assert np.isfinite(prefix).all();partition=np.load(OLD/f'partition_{city}.npz');member=partition['membership'];adj=partition['adjacency'];boundary=partition['boundary']
  for rid in range(4):
   row=stats[len(clients)];nodes=np.where(member==rid)[0];mean=float(row['mean']);std=float(row['std']);start=int(row['train_start']);end=int(row['train_end'])
   raw=prefix[start:end,nodes];assert abs(float(raw.mean(dtype=np.float64))-mean)<1e-8 and abs(float(raw.std(dtype=np.float64))-std)<1e-8
   train=torch.tensor((raw-mean)/std,device='cuda:0').unfold(0,24,1);dev=torch.tensor((prefix[end:a['dev_end'],nodes]-mean)/std,device='cuda:0').unfold(0,24,1)
   assert len(train)==int(row['train_windows']) and len(dev)==int(row['dev_windows'])
   local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5
   clients.append(dict(train=train,dev=dev,S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0'),mean=mean,std=std,nodes=nodes,boundary=torch.tensor(boundary[nodes],device='cuda:0'),city=city,cold=row['cold']=='True',train_count=len(train)))
  del blob,prefix
 js('data_reference.json',dict(test_values_decoded=0,client_stats=stats,cities=audit['cities'],old_partition_unchanged=True));return clients

def startup(initial,templates,c):
 models={arm:model_for(arm).cuda() for arm in ARMS}
 for arm,m in models.items():m.load_state_dict(initial if arm=='fedavg' else templates[0],strict=arm!='dualres');m.eval()
 x=c['train'][:2,:,:12].unsqueeze(1);outputs={a:m(x,c['S']) for a,m in models.items()};error=max(float((p-outputs['fedavg']).abs().max().detach()) for p in outputs.values());assert error==0
 assert all(torch.equal(a,b) for a,b in zip(models['specres'].res_u,models['dualres'].res_u))
 outputs['dualres'].square().mean().backward();m=models['dualres'];grad=sum(float(p.grad.norm()) for p in list(m.time_gamma)+list(m.time_beta));assert grad>0
 before={k:p.detach().clone() for k,p in m.named_parameters() if k.startswith(PRIVATE)};m.load_state_dict(initial,strict=False);assert all(torch.equal(before[k],p) for k,p in m.named_parameters() if k in before)
 count={a:sum(p.numel() for p in m.parameters()) for a,m in models.items()};payload={a:sum(z.numel()*z.element_size() for z in shared(v.cpu_state(m)).values())*8 for a,m in models.items()};assert len(set(payload.values()))==1 and count['dualres']-count['specres']==128 and count['specres']-count['fedavg']==512
 return dict(initial_prediction_max_difference=error,space_initial_values_paired=True,modulation_gradient=grad,private_broadcast_preserved=True,parameters=count,up_bytes_per_round=payload)

@torch.no_grad()
def fp32_evaluate(model,c):
 model.eval();ab=torch.zeros(12,device='cuda:0');sq=ab.clone();count=0
 for offset in range(0,len(c['dev']),512):
  b=c['dev'][offset:offset+512];error=(model(b[:,:,:12].unsqueeze(1),c['S'])-b[:,:,12:])*c['std'];ab+=error.abs().sum((0,1));sq+=error.square().sum((0,1));count+=error.shape[0]*error.shape[1]
 a=(ab/count).cpu().numpy();s=(sq/count).cpu().numpy();return dict(mae=float(a.mean()),rmse=float(np.sqrt(s.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11]))

def main():
 if (HERE/'run_manifest.json').exists():raise RuntimeError('Refusing overwrite')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert '3060 Ti' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported();clients=prepare();states={};checks={}
 for seedval in SEEDS:
  v.seed(seedval);initial=v.cpu_state(v.STGCN());templates=[]
  for cid in range(8):
   v.seed(seedval*1009+cid*97+701);m=v.STGCN(True);m.load_state_dict(initial,strict=False);templates.append(v.cpu_state(m))
  checks[seedval]=startup(initial,templates,clients[0]);folder=HERE/f'seed{seedval}';folder.mkdir(exist_ok=False)
  for arm in ARMS:
   models=[model_for(arm).cuda() for _ in range(8)]
   for cid,m in enumerate(models):m.load_state_dict(initial if arm=='fedavg' else templates[cid],strict=arm!='dualres')
   states[seedval,arm]=dict(models=models,opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models],global_state=initial,best=None,history=[])
 files=[HERE/'run.py',HERE/'PROTOCOL.md',OLD/'run.py',OLD/'client_stats.csv',OLD/'data_audit.json',OLD/'partition_PEMS04.npz',OLD/'partition_PEMS08.npz',OLD/'raw_summary.json',OLD/'fp32_selected_check.json',OLD/'curves.csv']
 js('run_manifest.json',dict(seeds=SEEDS,rounds=50,local_epochs=2,batch=1024,checks=checks,test_values_decoded=0,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
 start=time.perf_counter();deadline=start+int(os.environ.get('FEDST_TIME_LIMIT', '900'));times=[];rounds=0
 for rnd in range(50):
  if time.perf_counter()+max(times[-3:],default=25)*1.08+13>deadline:break
  begin=time.perf_counter()
  for seedval in SEEDS:
   curve=[];rows=[]
   for arm in ARMS:
    s=states[seedval,arm];uploads=[];results=[];trainloss=[];armstart=time.perf_counter()
    for cid,(m,opt,c) in enumerate(zip(s['models'],s['opts'],clients)):
     m.load_state_dict(s['global_state'],strict=arm=='fedavg');loss_sum=torch.zeros((),device='cuda:0');examples=0
     for epoch in range(2):
      gen=torch.Generator(device='cuda:0').manual_seed(seedval*1000000+19+rnd*100003+cid*1009+epoch*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');m.train()
      for pos in range(0,len(order),1024):
       b=c['train'][order[pos:pos+1024]];opt.zero_grad(set_to_none=True)
       with torch.autocast('cuda',dtype=torch.bfloat16):pred=m(b[:,:,:12].unsqueeze(1),c['S'])
       fit=F.l1_loss(pred.float(),b[:,:,12:]);loss=fit
       if arm!='fedavg':loss=loss+.0005*sum(z.square().sum() for z in m.residuals())
       if arm=='dualres':loss=loss+.0005*sum(p.square().sum() for p in list(m.time_gamma)+list(m.time_beta))
       loss.backward();opt.step();loss_sum+=fit.detach()*len(b);examples+=len(b)
     trainloss.append(float(loss_sum/examples));assert np.isfinite(trainloss[-1]);r=v.evaluate(m,c);results.append(r);uploads.append(v.cpu_state(m));rows.append(dict(seed=seedval,arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_mae_normalized=trainloss[-1],**r))
    avg=v.mean_metrics(results,clients);pb=sum(z.numel()*z.element_size() for z in shared(uploads[0]).values())*8
    row=dict(seed=seedval,arm=arm,round=rnd+1,**avg,train_mae_normalized=float(np.mean(trainloss)),up_bytes=pb,down_bytes=pb,seconds=time.perf_counter()-armstart);s['history'].append(row);curve.append(row)
    if s['best'] is None or row['mae']<s['best']['mae']:s['best']=dict(row,clients=results);s['best_states']=uploads
    s['global_state']=v.average_shared([shared(x) for x in uploads],[c['train_count'] for c in clients])
   v.append(HERE/f'seed{seedval}/curves.csv',curve);v.append(HERE/f'seed{seedval}/clients.csv',rows)
  rounds+=1;times.append(time.perf_counter()-begin)
  if rnd==0 or (rnd+1)%5==0:print('ROUND',rnd+1,round(times[-1],2),round(time.perf_counter()-start,2),flush=True)
 training_seconds=time.perf_counter()-start
 for seedval in SEEDS:
  result=dict(seed=seedval,rounds=rounds,target_rounds=50,complete=rounds==50,test_values_decoded=0,arms={})
  for arm in ARMS:
   s=states[seedval,arm];result['arms'][arm]=dict(selected=s['best'],final=s['history'][-1],total_up_bytes=sum(x['up_bytes'] for x in s['history']),total_down_bytes=sum(x['down_bytes'] for x in s['history']))
   torch.save(dict(states=s['best_states'],selected_round=s['best']['round']),HERE/f'seed{seedval}/{arm}_selected.pt')
  js(f'seed{seedval}/raw_summary.json',result)
 torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;replay_start=time.perf_counter()
 for seedval in SEEDS:
  scores={}
  for arm in ARMS:
   checkpoint=torch.load(HERE/f'seed{seedval}/{arm}_selected.pt',map_location='cpu',weights_only=True);rr=[]
   for state,c in zip(checkpoint['states'],clients):
    m=model_for(arm).cuda();m.load_state_dict(state);rr.append(fp32_evaluate(m,c))
   avg={k:float(np.mean([r[k] for r in rr])) for k in ['mae','rmse','h3','h6','h12']}
   for group,predicate in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems04',lambda c:c['city']=='PEMS04'),('pems08',lambda c:c['city']=='PEMS08')]:avg[group+'_mae']=float(np.mean([r['mae'] for r,c in zip(rr,clients) if predicate(c)]))
   scores[arm]=dict(selected_round=checkpoint['selected_round'],metrics=avg,clients=rr)
  js(f'seed{seedval}/fp32_selected_check.json',dict(seed=seedval,test_values_decoded=0,checkpoint_selection_unchanged=True,arms=scores))
 total=time.perf_counter()-start;assert total<=int(os.environ.get('FEDST_TIME_LIMIT', '900')),total;js('completion.json',dict(seeds=SEEDS,rounds=rounds,complete=rounds==50,training_seconds=training_seconds,fp32_seconds=time.perf_counter()-replay_start,total_seconds=total,budget_seconds=int(os.environ.get('FEDST_TIME_LIMIT', '900')),test_values_decoded=0));print('COMPLETE',rounds,round(total,2),flush=True)
if __name__=='__main__':main()
