import hashlib,json,time,urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent;DATA=HERE/'data';DATA.mkdir(exist_ok=True)
start=time.monotonic();total=0;records=[];maximum=50_000_000
for name in ['pems08.npz','distance.csv']:
 path=DATA/name
 if path.exists():raise RuntimeError('Refusing overwrite')
 url='https://raw.githubusercontent.com/wanhuaiyu/ASTGCN/master/data/PEMS08/'+name
 remaining=120-(time.monotonic()-start)
 if remaining<=0:raise TimeoutError('120 second download budget')
 digest=hashlib.sha256();size=0
 with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'TrafficForecasting/1.0'}),timeout=remaining) as response:
  advertised=response.headers.get('Content-Length')
  if advertised and total+int(advertised)>maximum:raise RuntimeError('50MB download cap')
  final=response.url
  with path.with_suffix(path.suffix+'.part').open('xb') as f:
   while True:
    if time.monotonic()-start>=120:raise TimeoutError('120 second download budget')
    available=maximum-total
    if available<=0:raise RuntimeError('50MB download cap')
    chunk=response.read(min(65536,available))
    if not chunk:break
    f.write(chunk);digest.update(chunk);size+=len(chunk);total+=len(chunk)
 path.with_suffix(path.suffix+'.part').replace(path)
 records.append(dict(name=name,url=url,final_url=final,bytes=size,sha256=digest.hexdigest()))
result=dict(source='ASTGCN author repository',files=records,total_bytes=total,seconds=time.monotonic()-start,cap_bytes=maximum,timeout_seconds=120)
(HERE/'download.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
