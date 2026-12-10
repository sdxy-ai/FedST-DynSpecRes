import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import csv,json,time,hashlib,sys,zipfile,importlib.util,gc
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=HERE.parent/'fedst_traffic_v0'
spec=importlib.util.spec_from_file_location('traffic0',OLD/'run.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
cpu_state=v.cpu_state;average_shared=v.average_shared;append=v.append;seed=v.seed
ARMS=['temporal','local','fedavg','fedprox','specres'];BATCH=1024;H=32
def js(name,x):(HERE/name).write_text(json.dumps(x,indent=2),encoding='utf-8')
def shared(x):return {k:v for k,v in x.items() if not k.startswith(('res_u.','res_v.'))}

class STGCN(nn.Module):
 def __init__(self,residual=False):
  super().__init__();self.times=nn.ModuleList([nn.Conv2d(1 if i==0 else H,2*H,(1,3)) for i in range(4)])
  self.spaces=nn.ParameterList([nn.Parameter(torch.empty(3,H,H)) for _ in range(2)]);self.space_biases=nn.ParameterList([nn.Parameter(torch.zeros(H)) for _ in range(2)]);self.head=nn.Linear(H*4,12)
  for p in self.spaces:nn.init.xavier_uniform_(p)
  self.residual=residual
  if residual:
   self.res_u=nn.ParameterList([nn.Parameter(torch.randn(3*H,2)*.01) for _ in range(2)]);self.res_v=nn.ParameterList([nn.Parameter(torch.zeros(2,H)) for _ in range(2)])
 def residuals(self):return [(a@b).reshape(3,H,H) for a,b in zip(self.res_u,self.res_v)] if self.residual else []
 def forward(self,x,S,temporal=False):
  last=x[:,0,:,-1:];h=x
  for block in range(2):
   a,b=self.times[block*2](h).chunk(2,1);h=a*torch.sigmoid(b)
   if temporal:t1=-h;t2=h
   else:t1=torch.einsum('nm,bhmt->bhnt',S,h);t2=2*torch.einsum('nm,bhmt->bhnt',S,t1)-h
   kernel=self.spaces[block]
   if self.residual:kernel=kernel+(self.res_u[block]@self.res_v[block]).reshape(3,H,H)
   h=F.relu(torch.einsum('kbhnt,khc->bcnt',torch.stack([h,t1,t2]),kernel)+self.space_biases[block][None,:,None,None])
   a,b=self.times[block*2+1](h).chunk(2,1);h=a*torch.sigmoid(b)
  return last+self.head(h.permute(0,2,1,3).flatten(2))

def prepare():
 clients=[];audits=[];stats=[]
 oldsource=json.loads((OLD/'download.json').read_text());newsource=json.loads((HERE/'download.json').read_text(encoding='utf-8-sig'))
 assert newsource['total_bytes']<=80_000_000 and newsource['seconds']<=180
 for city,n,source,base in [('PEMS04',307,newsource,HERE/'data/PEMS04'),('PEMS08',170,oldsource,OLD/'data')]:
  for info in source['files']:assert hashlib.sha256((base/info['name']).read_bytes()).hexdigest()==info['sha256']
  with zipfile.ZipFile(base/f'{city.lower()}.npz') as z:
   with z.open('data.npy') as f:
    ver=np.lib.format.read_magic(f);shape,fortran,dtype=np.lib.format._read_array_header(f,ver);assert not fortran and shape[1:]==(n,3)
    tr=int(.6*shape[0]);dv=int(.8*shape[0]);needed=dv*n*3*dtype.itemsize;blob=f.read(needed);assert len(blob)==needed
    prefix=np.frombuffer(blob,dtype=dtype).reshape(dv,n,3)[:,:,0].astype(np.float32,copy=True)
  assert np.isfinite(prefix).all()
  with (base/'distance.csv').open() as f:roads=list(csv.DictReader(f))
  dist=np.array([float(x.get('cost',x.get('distance'))) for x in roads]);assert np.isfinite(dist).all() and (dist>0).all();sigma=float(dist.std());adj=np.zeros((n,n),dtype=np.float32);exists=np.zeros((n,n),dtype=bool)
  for row,d in zip(roads,dist):
   i,j=int(row['from']),int(row['to']);assert 0<=i<n and 0<=j<n
   if i!=j:adj[i,j]=adj[j,i]=max(float(adj[i,j]),float(np.exp(-(d/sigma)**2)));exists[i,j]=exists[j,i]=True
  member=v.metis_membership(torch.tensor(np.array(np.nonzero(adj))),n,4,73);boundary=np.any(exists&(member[:,None]!=member[None,:]),axis=1)
  if city=='PEMS08':assert np.array_equal(member,np.load(OLD/'partition.npz')['membership'])
  np.savez_compressed(HERE/f'partition_{city}.npz',membership=member,adjacency=adj,boundary=boundary)
  audits.append(dict(city=city,shape=list(shape),train_end=tr,dev_end=dv,test_start=dv,test_end=shape[0],decoded_prefix_bytes=needed,test_values_decoded=0,gaussian_sigma=sigma,boundary_nodes=int(boundary.sum()),internal_nodes=int((~boundary).sum()),roads=int(np.triu(exists,1).sum()),cut_roads=int(np.count_nonzero(np.triu(exists,1)&(member[:,None]!=member[None,:])))))
  for rid in range(4):
   cid=len(clients);nodes=np.where(member==rid)[0];cold=rid>=2;start=tr-864 if cold else 0;raw=prefix[start:tr,nodes];mean=float(raw.mean(dtype=np.float64));std=float(raw.std(dtype=np.float64));assert std>0
   train=torch.tensor((raw-mean)/std,device='cuda:0').unfold(0,24,1);dev=torch.tensor((prefix[tr:dv,nodes]-mean)/std,device='cuda:0').unfold(0,24,1)
   assert start+len(train)+22==tr-1 and tr+len(dev)+22==dv-1
   local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5;S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0');bm=torch.tensor(boundary[nodes],device='cuda:0')
   clients.append(dict(train=train,dev=dev,S=S,std=std,mean=mean,nodes=nodes,boundary=bm,city=city,cold=cold,train_count=len(train)))
   stats.append(dict(client=cid,city=city,region=rid,cold=cold,nodes=len(nodes),boundary_nodes=int(bm.sum()),internal_nodes=int((~bm).sum()),train_start=start,train_end=tr,dev_start=tr,dev_end=dv,train_windows=len(train),dev_windows=len(dev),mean=mean,std=std))
  del blob,prefix
 js('data_audit.json',dict(cities=audits,test_values_decoded=0));append(HERE/'client_stats.csv',stats);return clients

@torch.no_grad()
def evaluate(model,c,temporal=False):
 model.eval();ab=torch.zeros(12,device='cuda:0');sq=ab.clone();node_ab=torch.zeros(len(c['nodes']),device='cuda:0');count=0
 for start in range(0,len(c['dev']),BATCH):
  batch=c['dev'][start:start+BATCH];x=batch[:,:,:12].unsqueeze(1);y=batch[:,:,12:]
  with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x,c['S'],temporal)
  error=(pred.float()-y)*c['std'];absolute=error.abs();ab+=absolute.sum((0,1));sq+=error.square().sum((0,1));node_ab+=absolute.sum((0,2));count+=len(batch)
 a=(ab/(count*len(c['nodes']))).cpu().numpy();s=(sq/(count*len(c['nodes']))).cpu().numpy();bm=c['boundary'];nb=int(bm.sum());ni=int((~bm).sum())
 return dict(mae=float(a.mean()),rmse=float(np.sqrt(s.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11]),mse=float(s.mean()),values=count*len(c['nodes'])*12,
  boundary_mae=float(node_ab[bm].sum()/(count*12*nb)) if nb else None,internal_mae=float(node_ab[~bm].sum()/(count*12*ni)) if ni else None,boundary_values=count*12*nb,internal_values=count*12*ni)

def mean_metrics(results,clients):
 avg={k:float(np.mean([x[k] for x in results])) for k in ['mae','rmse','h3','h6','h12']}
 for label,predicate in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems04',lambda c:c['city']=='PEMS04'),('pems08',lambda c:c['city']=='PEMS08')]:avg[label+'_mae']=float(np.mean([x['mae'] for x,c in zip(results,clients) if predicate(c)]))
 for label in ['boundary','internal']:
  good=[x for x in results if x[label+'_mae'] is not None];avg[label+'_mae']=float(np.mean([x[label+'_mae'] for x in good])) if good else None
 return avg

def startup(clients,initial):
 seed(7391);plain=STGCN().cuda();personal=STGCN(True).cuda();plain.load_state_dict(initial);personal.load_state_dict(initial,strict=False);c=clients[0];x=c['train'][:2,:,:12].unsqueeze(1)
 assert all(torch.count_nonzero(z)==0 for z in personal.residuals())
 plain.eval();personal.eval();p=plain(x,c['S']);q=personal(x,c['S']);error=float((p-q).abs().max().detach());assert error<1e-6 and p.shape==(2,len(c['nodes']),12)
 q.square().mean().backward();gradient=sum(float(z.grad.norm()) for z in personal.res_v);assert gradient>0;before=[z.detach().clone() for z in personal.res_u];personal.load_state_dict(initial,strict=False);assert all(torch.equal(a,b) for a,b in zip(before,personal.res_u))
 return dict(initial_residual_zero=True,initial_output_difference=error,initial_v_gradient=gradient,private_broadcast_preserved=True,shared_parameters=sum(x.numel() for x in initial.values()),private_parameters=sum(z.numel() for z in personal.res_u)+sum(z.numel() for z in personal.res_v))

def main():
 if (HERE/'run_manifest.json').exists():raise RuntimeError('Refusing overwrite')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert '3060 Ti' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported();clients=prepare();seed(73);initial=cpu_state(STGCN());checks=startup(clients,initial)
 files=[HERE/'run.py',HERE/'PROTOCOL.md',OLD/'run.py',ROOT/'openfgl/flcore/fedbeso/operator.py',ROOT/'openfgl/flcore/fedsla_xn/revision.py']
 js('run_manifest.json',dict(seed=73,hidden=H,batch=BATCH,target_rounds=50,local_epochs=2,prox_mu=.01,residual_rank=2,residual_lambda=.001,bfloat16=True,checks=checks,test_values_decoded=0,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
 start=time.perf_counter();deadline=start+int(os.environ.get('FEDST_TIME_LIMIT', '900'));states={}
 for arm in ARMS:
  models=[STGCN(arm=='specres').cuda() for _ in range(8)];[m.load_state_dict(initial,strict=arm!='specres') for m in models]
  states[arm]=dict(models=models,opts=[torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001) for m in models],global_state=initial,best=None,history=[])
 times=[];rounds=0
 for rnd in range(50):
  if time.perf_counter()+max(times[-3:],default=20)*1.2+3>deadline:break
  begin=time.perf_counter();curves=[];rows=[]
  for arm in ARMS:
   s=states[arm];uploads=[];results=[];training=[];arm_start=time.perf_counter()
   for cid,(model,opt,c) in enumerate(zip(s['models'],s['opts'],clients)):
    if arm!='local':model.load_state_dict(s['global_state'],strict=arm!='specres')
    reference={k:z.to('cuda:0') for k,z in s['global_state'].items()} if arm=='fedprox' else None;loss_sum=0.;examples=0
    for epoch in range(2):
     gen=torch.Generator(device='cuda:0').manual_seed(73000019+rnd*100003+cid*1009+epoch*5000003);order=torch.randperm(c['train_count'],generator=gen,device='cuda:0');model.train()
     for pos in range(0,len(order),BATCH):
      batch=c['train'][order[pos:pos+BATCH]];x=batch[:,:,:12].unsqueeze(1);y=batch[:,:,12:];opt.zero_grad(set_to_none=True)
      with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x,c['S'],arm=='temporal')
      fit=F.l1_loss(pred.float(),y);loss=fit
      if arm=='fedprox':loss=loss+.005*sum((p-reference[k]).square().sum() for k,p in model.named_parameters())
      if arm=='specres':loss=loss+.0005*sum(z.square().sum() for z in model.residuals())
      assert torch.isfinite(loss);loss.backward();opt.step();loss_sum+=float(fit.detach())*len(batch);examples+=len(batch)
    training.append(loss_sum/examples);metrics=evaluate(model,c,arm=='temporal');results.append(metrics);uploads.append(cpu_state(model));rows.append(dict(arm=arm,round=rnd+1,client=cid,city=c['city'],cold=c['cold'],train_mae_normalized=training[-1],**metrics))
   metrics=mean_metrics(results,clients);pb=0 if arm=='local' else sum(x.numel()*x.element_size() for x in shared(uploads[0]).values());rn=float(np.mean([np.sqrt(sum(float(z.square().sum()) for z in m.residuals())) for m in s['models']])) if arm=='specres' else 0.
   row=dict(arm=arm,round=rnd+1,**metrics,train_mae_normalized=float(np.mean(training)),up_bytes=8*pb,down_bytes=8*pb,residual_norm=rn,seconds=time.perf_counter()-arm_start);curves.append(row);s['history'].append(row)
   if s['best'] is None or row['mae']<s['best']['mae']:s['best']=dict(row,clients=results);s['best_states']=uploads
   if arm!='local':s['global_state']=average_shared([shared(x) for x in uploads],[c['train_count'] for c in clients])
  rounds+=1;times.append(time.perf_counter()-begin);append(HERE/'curves.csv',curves);append(HERE/'clients.csv',rows)
  if rnd==0 or (rnd+1)%5==0:print('ROUND',rnd+1,round(times[-1],2),round(time.perf_counter()-start,2),flush=True)
 result=dict(rounds=rounds,target_rounds=50,complete=rounds==50,seconds=time.perf_counter()-start,test_values_decoded=0,arms={})
 for arm,s in states.items():
  if not s['history']:continue
  result['arms'][arm]=dict(selected=s['best'],final=s['history'][-1],total_up_bytes=sum(x['up_bytes'] for x in s['history']),total_down_bytes=sum(x['down_bytes'] for x in s['history']),compute_seconds=sum(x['seconds'] for x in s['history']))
  torch.save(dict(states=s['best_states'],selected_round=s['best']['round']),HERE/f'{arm}_selected.pt')
 js('raw_summary.json',result);print('COMPLETE',rounds,round(result['seconds'],2),flush=True)
if __name__=='__main__':main()
