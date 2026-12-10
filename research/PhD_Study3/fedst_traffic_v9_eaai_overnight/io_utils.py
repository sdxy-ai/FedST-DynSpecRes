"""Local-only atomic IO. Every output is confined to this experiment directory."""
import os,json,csv,hashlib,importlib.util,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent;CAP=23400
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def target(path):
 path=Path(path);path=path if path.is_absolute() else HERE/path;assert path.resolve().is_relative_to(HERE);path.parent.mkdir(parents=True,exist_ok=True);return path
def temporary(path):return path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
def js(path,obj):
 path=target(path);tmp=temporary(path);tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def write(path,data):
 if not data:return
 path=target(path);tmp=temporary(path)
 with tmp.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 tmp.replace(path)
def npz(path,np,**arrays):
 path=target(path);tmp=temporary(path)
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 tmp.replace(path)
def pt(path,obj,torch):
 path=target(path);tmp=temporary(path);torch.save(obj,tmp);tmp.replace(path)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def stage_dir(stage):return HERE/'stages'/stage
def arm_id(stage,kind,seed,param=0.):return stage+'_'+kind+'_s'+str(seed)+(('_p'+format(param,'g').replace('.','p')) if param else '')
def plans(stage):
 if stage=='A':return [dict(id=arm_id(stage,k,73,p),stage=stage,kind=k,seed=73,param=p,width='small',family='0408',micro=1024) for k,grid in [('fedprox',[.001,.01,.1]),('ditto',[.01,.1,1.])] for p in grid]
 if stage=='B':seeds=[74,75];kinds=['fedavg','fedbn','specres','dynspec']
 elif stage=='C':seeds=[73,74,75];kinds=['fedala','city']
 else:assert stage=='D';seeds=[73];kinds=['fedavg','fedbn','specres','dynspec']
 return [dict(id=arm_id(stage,k,s),stage=stage,kind=k,seed=s,param=0.,width='wide',family='0307' if stage=='D' else '0408',micro=128 if stage=='D' else 512) for s in seeds for k in kinds]
def verify(proof):
 for name,digest in proof['historical_sha256'].items():assert sha(ROOT/name)==digest,name
 for name,digest in proof['source_sha256'].items():assert sha(HERE/name)==digest,name
def progress(stage,arm,round,clock,phase='TRAIN',decoded=0):
 old=read(HERE/'resume_state.json') if (HERE/'resume_state.json').exists() else {}
 old.update(status='RUNNING',stage=stage,arm=arm,round=round,phase=phase,cumulative_seconds=clock(),test_values_decoded=decoded,test_counter_scope='current Stage',updated_unix=time.time());js('resume_state.json',old)
