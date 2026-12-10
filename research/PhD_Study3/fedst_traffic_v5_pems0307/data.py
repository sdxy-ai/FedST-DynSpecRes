"""TRAIN/DEV-only new-city preparation; no complete NPZ array loading."""
import csv,json,hashlib,zipfile
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent

def save(name,value):(HERE/name).write_text(json.dumps(value,indent=2),encoding='utf-8')

def mapping(ids):
 assert len(ids)==len(set(ids))
 return {sensor:index for index,sensor in enumerate(ids)}

def mapping_test():
 ids=[901,17,120003];lookup=mapping(ids)
 assert (lookup[120003],lookup[901])==(2,0)
 assert all(ids[lookup[sensor]]==sensor for sensor in ids)
 try:lookup[18]
 except KeyError:pass
 else:raise AssertionError('Unknown ID must not silently map')
 return True

def write_csv(name,rows):
 with (HERE/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def prepare(v):
 assert mapping_test();download=json.loads((HERE/'download.json').read_text(encoding='utf-8-sig'));assert download['complete'] and download['total_bytes']<=200_000_000 and download['seconds']<=1500
 for source in download['files']:
  path=HERE/source['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256']
 clients=[];audits=[];stats=[];id_checks=[]
 for city,n in [('PEMS03',358),('PEMS07',883)]:
  base=HERE/'data'/city
  with zipfile.ZipFile(base/f'{city}.npz') as z:
   with z.open('data.npy') as f:
    version=np.lib.format.read_magic(f);shape,fortran,dtype=np.lib.format._read_array_header(f,version);assert not fortran and len(shape)==3 and shape[1]==n and shape[2]>=1
    train_end=int(.6*shape[0]);dev_end=int(.8*shape[0]);needed=dev_end*n*shape[2]*dtype.itemsize
    blob=f.read(needed);assert len(blob)==needed
    prefix=np.frombuffer(blob,dtype=dtype).reshape(dev_end,n,shape[2])[:,:,0].astype(np.float32,copy=True)
  assert np.isfinite(prefix).all()
  ids=[int(x) for x in (base/'PEMS03.txt').read_text().split()] if city=='PEMS03' else list(range(n))
  assert len(ids)==n;lookup=mapping(ids);assert all(ids[lookup[sensor]]==sensor for sensor in ids)
  with (base/f'{city}.csv').open() as f:roads=list(csv.DictReader(f))
  endpoints=[(int(row['from']),int(row['to'])) for row in roads]
  assert all(a in lookup and b in lookup for a,b in endpoints),'Road endpoint not present in declared sensor order'
  dist=np.array([float(row.get('cost',row.get('distance'))) for row in roads]);assert np.isfinite(dist).all() and (dist>=0).all();sigma=float(dist.std());assert sigma>0
  adj=np.zeros((n,n),dtype=np.float32);exists=np.zeros((n,n),dtype=bool)
  for (a,b),distance in zip(endpoints,dist):
   i,j=lookup[a],lookup[b];assert ids[i]==a and ids[j]==b
   if i!=j:adj[i,j]=adj[j,i]=max(float(adj[i,j]),float(np.exp(-(distance/sigma)**2)));exists[i,j]=exists[j,i]=True
  assert np.array_equal(adj,adj.T) and np.all(np.diag(adj)==0)
  member=v.v.metis_membership(torch.tensor(np.array(np.nonzero(adj))),n,4,73);assert set(member)=={0,1,2,3}
  boundary=np.any(exists&(member[:,None]!=member[None,:]),axis=1)
  partition=dict(membership=member,adjacency=adj,boundary=boundary,sensor_ids=np.asarray(ids,dtype=np.int64));path=HERE/f'partition_{city}.npz'
  if path.exists():
   with np.load(path) as old:assert all(np.array_equal(old[key],value) for key,value in partition.items())
  else:np.savez_compressed(path,**partition)
  id_checks.append(dict(city=city,nodes=n,unique_ids=True,roundtrip=True,road_endpoints_mapped=len(endpoints)*2,id_min=min(ids),id_max=max(ids),requires_nonidentity_map=bool(ids!=list(range(n))),synthetic_noncontinuous_id_test=True))
  audits.append(dict(city=city,shape=list(shape),dtype=str(dtype),train_end=train_end,dev_end=dev_end,test_start=dev_end,test_end=shape[0],decoded_prefix_bytes=needed,test_values_decoded=0,gaussian_sigma=sigma,zero_distance_rows=int((dist==0).sum()),boundary_nodes=int(boundary.sum()),roads=int(np.triu(exists,1).sum()),cut_roads=int(np.count_nonzero(np.triu(exists,1)&(member[:,None]!=member[None,:])))))
  for rid in range(4):
   cid=len(clients);nodes=np.where(member==rid)[0];cold=rid>=2;start=train_end-864 if cold else 0;raw=prefix[start:train_end,nodes];mean=float(raw.mean(dtype=np.float64));std=float(raw.std(dtype=np.float64));assert std>0
   train=torch.tensor((raw-mean)/std,device='cuda:0').unfold(0,24,1);dev=torch.tensor((prefix[train_end:dev_end,nodes]-mean)/std,device='cuda:0').unfold(0,24,1)
   assert start+len(train)+22==train_end-1 and train_end+len(dev)+22==dev_end-1
   local=adj[np.ix_(nodes,nodes)];degree=local.sum(1);inv=np.zeros_like(degree);inv[degree>0]=degree[degree>0]**-.5
   clients.append(dict(train=train,dev=dev,S=torch.tensor(-local*inv[:,None]*inv[None,:],device='cuda:0'),mean=mean,std=std,nodes=nodes,boundary=torch.tensor(boundary[nodes],device='cuda:0'),city=city,cold=cold,train_count=len(train)))
   stats.append(dict(client=cid,city=city,region=rid,cold=cold,nodes=len(nodes),train_start=start,train_end=train_end,dev_start=train_end,dev_end=dev_end,train_windows=len(train),dev_windows=len(dev),mean=mean,std=std))
  del blob,prefix
 save('data_audit.json',dict(cities=audits,test_values_decoded=0));save('mapping_checks.json',id_checks);write_csv('client_stats.csv',stats)
 return clients
