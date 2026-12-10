"""Pinned primary-research repository files, bounded cumulative transfer."""
import hashlib,json,time,urllib.request
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;COMMIT='9c2e19b98c4cedf1f35214d8789685b6381b3aad'
FILES=[('PEMS03','PEMS03.npz',15800415),('PEMS03','PEMS03.csv',11994),('PEMS03','PEMS03.txt',2862),('PEMS07','PEMS07.npz',43705518),('PEMS07','PEMS07.csv',15016)]
def main():
 authorization=HERE/'source_authorization.json'
 assert authorization.exists() and json.loads(authorization.read_text())['approved_repo']=='guoshnBJTU/ASTGNN','Explicit source-substitution approval is pending'
 assert not (HERE/'download.json').exists(),'Refusing overwrite'
 started=time.perf_counter();total=0;records=[];cap=200_000_000;deadline=started+240
 try:
  for city,name,size in FILES:
   assert total+size<=cap
   folder=HERE/'data'/city;folder.mkdir(parents=True,exist_ok=True);path=folder/name;assert not path.exists()
   url=f'https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/{COMMIT}/data/{city}/{name}';hasher=hashlib.sha256();count=0
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'FedST-research-data-fetch'}),timeout=min(20,max(.1,deadline-time.perf_counter()))) as response:
    final_url=response.geturl();length=response.headers.get('Content-Length');assert length is None or int(length)==size
    with path.with_suffix(path.suffix+'.partial').open('wb') as out:
     while True:
      assert time.perf_counter()<deadline,'240-second cumulative download deadline'
      chunk=response.read(min(1024*1024,cap-total+1))
      if not chunk:break
      count+=len(chunk);total+=len(chunk);assert total<=cap;out.write(chunk);hasher.update(chunk)
   assert count==size,(name,count,size);path.with_suffix(path.suffix+'.partial').replace(path)
   records.append(dict(url=url,final_url=final_url,path=str(path.relative_to(HERE)),bytes=count,sha256=hasher.hexdigest()));print(name,count,flush=True)
 finally:
  result=dict(repo='guoshnBJTU/ASTGNN',commit=COMMIT,source_substitution_authorized=authorization.exists(),files=records,total_bytes=total,cap_bytes=cap,seconds=time.perf_counter()-started,timeout_seconds=240,complete=len(records)==5,finished_utc=datetime.now(timezone.utc).isoformat())
  (HERE/'download.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 assert result['complete'] and result['seconds']<=240;print('DOWNLOAD_COMPLETE',total,round(result['seconds'],2),flush=True)
if __name__=='__main__':main()
