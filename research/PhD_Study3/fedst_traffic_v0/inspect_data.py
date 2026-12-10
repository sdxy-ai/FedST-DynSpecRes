import hashlib,json,zipfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;records=[]
for name in ['pems08.npz','distance.csv']:
 p=HERE/'data'/name
 records.append(dict(name=name,url='https://api.github.com/repos/wanhuaiyu/ASTGCN/contents/data/PEMS08/'+name,accept='application/vnd.github.raw+json',bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
result=dict(source='ASTGCN author repository via official GitHub Contents raw media',files=records,total_bytes=sum(x['bytes'] for x in records),cap_bytes=50_000_000,timeout_seconds=120,network_attempt_window_utc='2026-11-24 08:57:50 to 08:59:43 (approximately 113 seconds)',fallback='raw.githubusercontent.com DNS failure; Windows curl used official api.github.com endpoints',test_values_decoded=0)
assert result['total_bytes']<result['cap_bytes'];(HERE/'download.json').write_text(json.dumps(result,indent=2))
with zipfile.ZipFile(HERE/'data/pems08.npz') as z:
 print(z.namelist())
 with z.open('data.npy') as f:
  version=np.lib.format.read_magic(f);header=np.lib.format._read_array_header(f,version)
  print('NPY_HEADER',version,header)
print('DOWNLOAD_BYTES',result['total_bytes'])
