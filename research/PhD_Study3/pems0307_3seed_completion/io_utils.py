"""Local-only atomic IO. Every output is confined to this experiment directory."""
import os,json,csv,hashlib,importlib.util,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent;CAP=28800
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
