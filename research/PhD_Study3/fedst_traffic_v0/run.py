import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import csv,json,hashlib,time,sys,zipfile,gc,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from openfgl.flcore.fedbeso import metis_membership
from openfgl.flcore.fedsla_xn.revision import cpu_state,average_shared
ARMS=['temporal','local','fedavg','specpers'];BATCH=512
def js(name,x):(HERE/name).write_text(json.dumps(x,indent=2),encoding='utf-8')
def append(path,rows):
 if not rows:return
 exists=path.exists()
 with path.open('a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));
  if not exists:w.writeheader()
  w.writerows(rows)
def seed(x):torch.manual_seed(x);torch.cuda.manual_seed_all(x);np.random.seed(x%(2**32))

class STGCN(nn.Module):
 def __init__(self):
  super().__init__();self.time1=nn.Conv2d(1,16,(1,3));self.space=nn.Parameter(torch.empty(3,8,8));self.space_bias=nn.Parameter(torch.zeros(8));self.time2=nn.Conv2d(8,16,(1,3));self.head=nn.Linear(64,12)
  nn.init.xavier_uniform_(self.space)
 def forward(self,x,S,temporal=False):
  last=x[:,0,:,-1:];a,b=self.time1(x).chunk(2,dim=1);h=a*torch.sigmoid(b)
  if temporal:t1=-h;t2=h
  else:t1=torch.einsum('nm,bhmt->bhnt',S,h);t2=2*torch.einsum('nm,bhmt->bhnt',S,t1)-h
  h=F.relu(torch.einsum('kbhnt,khc->bcnt',torch.stack([h,t1,t2]),self.space)+self.space_bias[None,:,None,None])
  a,b=self.time2(h).chunk(2,dim=1);h=a*torch.sigmoid(b)
  return last+self.head(h.permute(0,2,1,3).flatten(2))
def shared(state,arm):return {k:v for k,v in state.items() if not (arm=='specpers' and k in ['space','space_bias'])}

def prepare():
 with zipfile.ZipFile(HERE/'data/pems08.npz') as z:
  with z.open('data.npy') as f:
   version=np.lib.format.read_magic(f);shape,fortran,dtype=np.lib.format._read_array_header(f,version);assert not fortran and shape[1:]==(170,3)
   ntrain=int(.6*shape[0]);ndev=int(.8*shape[0]);count=ndev*170*3;blob=f.read(count*dtype.itemsize);assert len(blob)==count*dtype.itemsize
   prefix=np.frombuffer(blob,dtype=dtype).reshape(ndev,170,3)[:,:,0].astype(np.float32,copy=True)
 assert np.isfinite(prefix).all()
 with (HERE/'data/distance.csv').open() as f:rows=list(csv.DictReader(f))
 dist=np.array([float(x.get('cost',x.get('distance'))) for x in rows]);assert np.isfinite(dist).all() and (dist>0).all();sigma=float(dist.std());assert sigma>0
 adj=np.zeros((170,170),dtype=np.float32)
 for row,d in zip(rows,dist):
  i,j=int(row['from']),int(row['to']);assert 0<=i<170 and 0<=j<170
  if i!=j:adj[i,j]=adj[j,i]=max(float(adj[i,j]),float(np.exp(-(d/sigma)**2)))
 conn=np.array(np.nonzero(adj));membership=metis_membership(torch.tensor(conn),170,4,73);assert len(np.unique(membership))==4
 np.savez_compressed(HERE/'partition.npz',membership=membership,adjacency=adj)
 audit=dict(shape=list(shape),ntrain=ntrain,dev_end=ndev,test_start=ndev,test_end=shape[0],test_values_decoded=0,channel=0,decoded_prefix_bytes=len(blob),gaussian_sigma=sigma,
   full_undirected_edges=int(np.count_nonzero(np.triu(adj,1))),cut_undirected_edges=int(np.count_nonzero(np.triu(adj,1)*(membership[:,None]!=membership[None,:]))),nodes_by_region=[np.where(membership==i)[0].tolist() for i in range(4)],zero_train=int((prefix[:ntrain]==0).sum()),zero_dev=int((prefix[ntrain:]==0).sum()))
 js('data_audit.json',audit);return prefix,adj,membership,audit

def clients_for(setting,prefix,adj,membership,audit):
 clients=[];stats=[];tr=audit['ntrain'];dv=audit['dev_end']
 for cid in range(4):
  nodes=np.where(membership==cid)[0];start=0 if setting=='A' or cid<2 else int(.8*tr)
  raw=prefix[start:tr,nodes];mean=float(raw.mean(dtype=np.float64));std=float(raw.std(dtype=np.float64));assert std>0
  train=torch.tensor((raw-mean)/std,device='cuda:0').unfold(0,24,1);dev=torch.tensor((prefix[tr:dv,nodes]-mean)/std,device='cuda:0').unfold(0,24,1)
  local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5;S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0')
  c=dict(train=train,dev=dev,S=S,mean=mean,std=std,nodes=nodes,train_count=len(train));clients.append(c)
  assert start+len(train)+22==tr-1 and tr+len(dev)+22==dv-1
  stats.append(dict(setting=setting,region=cid,nodes=len(nodes),train_start=start,train_end=tr,dev_start=tr,dev_end=dv,train_windows=len(train),dev_windows=len(dev),mean=mean,std=std,local_edges=int(np.count_nonzero(np.triu(local,1))),isolated=int((degree==0).sum())))
 append(HERE/'client_stats.csv',stats);return clients

@torch.no_grad()
def evaluate(model,c,temporal=False,persistence=False):
 ab=torch.zeros(12,device='cuda:0');sq=ab.clone();count=0
 if model is not None:model.eval()
 for start in range(0,len(c['dev']),BATCH):
  batch=c['dev'][start:start+BATCH];x=batch[:,:,:12].unsqueeze(1);y=batch[:,:,12:]
  pred=x[:,0,:,-1:].expand_as(y) if persistence else model(x,c['S'],temporal)
  error=(pred-y)*c['std'];ab+=error.abs().sum((0,1));sq+=error.square().sum((0,1));count+=error.shape[0]*error.shape[1]
 a=(ab/count).cpu().numpy();s=(sq/count).cpu().numpy()
 return dict(mae=float(a.mean()),rmse=float(np.sqrt(s.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11]),mse=float(s.mean()),values=count*12)

def average_metrics(results):
 return {k:float(np.mean([x[k] for x in results])) for k in ['mae','rmse','h3','h6','h12']}

def setting_run(name,prefix,adj,membership,audit,deadline):
 start=time.perf_counter();folder=HERE/name;folder.mkdir(exist_ok=False);clients=clients_for(name,prefix,adj,membership,audit)
 seed(73);initial=cpu_state(STGCN());states={};persist=[evaluate(None,c,persistence=True) for c in clients]
 js(name+'/persistence.json',dict(mean=average_metrics(persist),regions=persist,parameters=0,communication_bytes=0))
 for arm in ARMS:
  models=[STGCN().cuda() for _ in range(4)];[m.load_state_dict(initial) for m in models]
  states[arm]=dict(models=models,opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models],global_state=shared(initial,arm),best=None,history=[])
 m=states['specpers']['models'][0];private_before=m.space.detach().clone();m.load_state_dict(states['specpers']['global_state'],strict=False);assert torch.equal(private_before,m.space)
 with torch.no_grad():assert states['fedavg']['models'][0](clients[0]['train'][:2,:,:12].unsqueeze(1),clients[0]['S']).shape==(2,len(clients[0]['nodes']),12)
 pb=sum(x.numel()*x.element_size() for x in initial.values());sb=sum(x.numel()*x.element_size() for x in shared(initial,'specpers').values());times=[];rounds=0
 for rnd in range(50):
  estimate=max(times[-5:],default=10)*1.4+2
  if time.perf_counter()+estimate>deadline:break
  begin=time.perf_counter();curve=[];regionrows=[]
  for arm in ARMS:
   s=states[arm];uploads=[];results=[];train_losses=[];arm_start=time.perf_counter()
   for cid,(model,opt,c) in enumerate(zip(s['models'],s['opts'],clients)):
    if arm!='local':model.load_state_dict(s['global_state'],strict=arm!='specpers')
    total_loss=0.;total_examples=0
    for epoch in range(2):
     gen=torch.Generator(device='cuda:0').manual_seed(73000019+rnd*100003+cid*1009+epoch*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0')
     model.train()
     for pos in range(0,len(order),BATCH):
      batch=c['train'][order[pos:pos+BATCH]];x=batch[:,:,:12].unsqueeze(1);y=batch[:,:,12:];opt.zero_grad(set_to_none=True);pred=model(x,c['S'],arm=='temporal');loss=F.l1_loss(pred,y);assert torch.isfinite(loss);loss.backward();opt.step()
      total_loss+=float(loss)*len(batch);total_examples+=len(batch)
    train_losses.append(total_loss/total_examples);results.append(evaluate(model,c,arm=='temporal'));uploads.append(cpu_state(model));regionrows.append(dict(setting=name,arm=arm,round=rnd+1,region=cid,train_mae_normalized=train_losses[-1],**results[-1]))
   avg=average_metrics(results);parameter_bytes=0 if arm=='local' else sb if arm=='specpers' else pb
   row=dict(setting=name,arm=arm,round=rnd+1,**avg,scarce_mae=float(np.mean([x['mae'] for x in results[2:]])),rich_mae=float(np.mean([x['mae'] for x in results[:2]])),train_mae_normalized=float(np.mean(train_losses)),up_bytes=4*parameter_bytes,down_bytes=4*parameter_bytes,seconds=time.perf_counter()-arm_start)
   s['history'].append(row);curve.append(row)
   if s['best'] is None or row['mae']<s['best']['mae']:
    s['best']=dict(row,regions=results);s['best_states']=uploads
   if arm!='local':s['global_state']=average_shared([shared(x,arm) for x in uploads],[c['train_count'] for c in clients])
  rounds+=1;elapsed=time.perf_counter()-begin;times.append(elapsed);append(folder/'curves.csv',curve);append(folder/'regions.csv',regionrows)
  if rnd==0 or (rnd+1)%5==0:print('ROUND',name,rnd+1,round(elapsed,2),round(time.perf_counter()-start,2),flush=True)
 result=dict(setting=name,rounds=rounds,target_rounds=50,complete=rounds==50,seconds=time.perf_counter()-start,parameters=pb//4,shared_parameters=sb//4,arms={},persistence=dict(mean=average_metrics(persist),regions=persist))
 for arm,s in states.items():
  if not s['history']:continue
  result['arms'][arm]=dict(selected=s['best'],final=s['history'][-1],total_up_bytes=sum(x['up_bytes'] for x in s['history']),total_down_bytes=sum(x['down_bytes'] for x in s['history']),total_training_evaluation_seconds=sum(x['seconds'] for x in s['history']))
  torch.save(dict(states=s['best_states'],selected_round=s['best']['round']),folder/f'{arm}_selected.pt')
 js(name+'/summary.json',result);print('COMPLETE',name,rounds,round(result['seconds'],2),flush=True);return result

def main():
 if (HERE/'run_manifest.json').exists():raise RuntimeError('Refusing overwrite')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert '3060 Ti' in torch.cuda.get_device_name(0);prefix,adj,membership,audit=prepare();seed(73)
 files=[HERE/'run.py',HERE/'PROTOCOL.md',ROOT/'openfgl/flcore/fedbeso/operator.py',ROOT/'openfgl/flcore/fedsla_xn/revision.py']
 js('run_manifest.json',dict(seed=73,hidden=8,batch=BATCH,epochs_per_round=2,rounds=50,gpu=torch.cuda.get_device_name(0),test_values_decoded=0,tf32=True,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
 begin=time.perf_counter();deadline=begin+900;results=[]
 a=setting_run('A',prefix,adj,membership,audit,deadline);results.append(a)
 remaining=deadline-time.perf_counter();admit=a['complete'] and remaining>=max(30,.9*a['seconds']+30)
 if admit:
  gc.collect();torch.cuda.empty_cache();results.append(setting_run('B',prefix,adj,membership,audit,deadline))
 js('completion.json',dict(settings=[x['setting'] for x in results],rounds={x['setting']:x['rounds'] for x in results},seconds=time.perf_counter()-begin,train_budget_seconds=900,B_admitted=admit,B_admission_remaining=remaining,test_values_decoded=0))
if __name__=='__main__':main()
