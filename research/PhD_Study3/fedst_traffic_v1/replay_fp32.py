"""Numerical check only: rescore fixed selected DEV checkpoints in full FP32."""
import csv,json,time,zipfile,importlib.util
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'fedst_traffic_v0'
spec=importlib.util.spec_from_file_location('traffic1',HERE/'run.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
start=time.perf_counter();torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
raw=json.loads((HERE/'raw_summary.json').read_text())
with (HERE/'client_stats.csv').open() as f:stats=list(csv.DictReader(f))
clients=[]
for city,n,base in [('PEMS04',307,HERE/'data/PEMS04'),('PEMS08',170,OLD/'data')]:
 audit=next(x for x in json.loads((HERE/'data_audit.json').read_text())['cities'] if x['city']==city)
 with zipfile.ZipFile(base/f'{city.lower()}.npz') as z:
  with z.open('data.npy') as f:
   version=np.lib.format.read_magic(f);shape,fortran,dtype=np.lib.format._read_array_header(f,version);assert not fortran
   count=audit['dev_end']*n*3;blob=f.read(count*dtype.itemsize);assert len(blob)==count*dtype.itemsize
   prefix=np.frombuffer(blob,dtype=dtype).reshape(audit['dev_end'],n,3)[:,:,0].astype(np.float32,copy=True)
 partition=np.load(HERE/f'partition_{city}.npz');member=partition['membership'];adj=partition['adjacency']
 for rid in range(4):
  row=stats[len(clients)];nodes=np.where(member==rid)[0];mean=float(row['mean']);std=float(row['std']);dev=torch.tensor((prefix[audit['train_end']:,nodes]-mean)/std,device='cuda:0').unfold(0,24,1)
  local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5;S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0')
  clients.append(dict(dev=dev,S=S,std=std,cold=row['cold']=='True',city=city))
 del blob,prefix
scores={}
for arm in ['fedavg','fedprox','specres']:
 checkpoint=torch.load(HERE/f'{arm}_selected.pt',map_location='cpu',weights_only=True);assert checkpoint['selected_round']==raw['arms'][arm]['selected']['round'];results=[]
 for state,c in zip(checkpoint['states'],clients):
  model=v.STGCN(arm=='specres').cuda();model.load_state_dict(state);model.eval();ab=torch.zeros(12,device='cuda:0');sq=ab.clone();count=0
  with torch.no_grad():
   for offset in range(0,len(c['dev']),512):
    batch=c['dev'][offset:offset+512];error=(model(batch[:,:,:12].unsqueeze(1),c['S'])-batch[:,:,12:])*c['std'];ab+=error.abs().sum((0,1));sq+=error.square().sum((0,1));count+=error.shape[0]*error.shape[1]
  a=(ab/count).cpu().numpy();s=(sq/count).cpu().numpy();results.append(dict(mae=float(a.mean()),rmse=float(np.sqrt(s.mean())),h3=float(a[2]),h6=float(a[5]),h12=float(a[11])))
 score={k:float(np.mean([r[k] for r in results])) for k in ['mae','rmse','h3','h6','h12']}
 for group,predicate in [('rich',lambda c:not c['cold']),('scarce',lambda c:c['cold']),('pems04',lambda c:c['city']=='PEMS04'),('pems08',lambda c:c['city']=='PEMS08')]:score[group+'_mae']=float(np.mean([r['mae'] for r,c in zip(results,clients) if predicate(c)]))
 scores[arm]=dict(selected_round=checkpoint['selected_round'],metrics=score,clients=results)
result=dict(seconds=time.perf_counter()-start,precision='FP32 without TF32',batch=512,checkpoint_selection_unchanged=True,test_values_decoded=0,arms=scores)
(HERE/'fp32_selected_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
