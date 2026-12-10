"""City-stratified paired DM/HAC and synchronized day-length block bootstrap."""
import math,json,time
import numpy as np
import scipy
from scipy.special import ndtr
import run
P=run.HERE;OUTCOMES=['Mean12','H3','H6','H12'];GROUPS=['All','Rich','Scarce'];REPS=2000;BLOCK=288;SEED=20261125
def core(arm,seed):return 'v1_fedavg_73' if arm=='fedavg' and seed==73 else f'v2_fedavg_{seed}' if arm=='fedavg' else f'v3_{arm}_73' if seed==73 else f'v4_{arm}_{seed}'
def nw(series,h):
 x=np.asarray(series,dtype=np.float64);n=len(x);assert n>h+2 and np.isfinite(x).all();center=x-x.mean();denom=float(center[:-1]@center[:-1]);rho=float(center[:-1]@center[1:]/denom) if denom>0 else 0.;rho=float(np.clip(rho,-.99,.99));A=4*rho*rho/(1-rho*rho)**2;lag=min(n-2,max(h-1,math.ceil(1.1447*(n*A)**(1/3))));variance=float(center@center/n)
 for k in range(1,lag+1):variance+=2*(1-k/(lag+1))*float(center[k:]@center[:-k]/n)
 assert variance>=-1e-10,(variance,rho,lag)
 return max(variance,0.),rho,lag,n
def bootstrap_means(matrix,starts):
 n=len(matrix);blocks=starts.shape[1];tail=n-(blocks-1)*BLOCK;extended=np.concatenate([matrix,matrix[:BLOCK]],axis=0);prefix=np.concatenate([np.zeros((1,matrix.shape[1])),np.cumsum(extended,axis=0,dtype=np.float64)],axis=0)
 full=(prefix[starts[:,:-1]+BLOCK]-prefix[starts[:,:-1]]).sum(1);last=starts[:,-1];return (full+prefix[last+tail]-prefix[last])/n
def planned_tests():
 tests=[]
 def add(scenario,family,label,method,base):
  for group in GROUPS:
   for j,outcome in enumerate(OUTCOMES):tests.append(dict(scenario=scenario,family=family,seed=label,method=method,baseline=base,group=group,outcome=outcome,column=j))
 for seed in [73,74,75]:
  for method,base in [('dynspec','fedavg'),('dynspec','specres'),('specres','fedavg')]:add('core_seed','0408',str(seed),[core(method,seed)],[core(base,seed)])
 for method,base in [('dynspec','fedavg'),('dynspec','specres'),('specres','fedavg')]:add('core_three_seed_mean','0408','mean_73_74_75',[core(method,s) for s in [73,74,75]],[core(base,s) for s in [73,74,75]])
 for method in ['dynspec','specres']:
  for base in ['v7_fedala_73','v7_fedbn_73','v7_fedamp_73','v7_city_73','v1_local_73','v3_ditto_73','v3_fedrep_73','v1_fedprox_73','v1_temporal_73']:add('baseline_seed73','0408','73',[core(method,73)],[base])
 for method,base in [('dynspec','fedavg'),('dynspec','specres'),('specres','fedavg')]:add('new_city_seed73','0307','73',['v5_'+method+'_73'],['v5_'+base+'_73'])
 assert len(tests)==396;return tests
def selftest():
 # Paired block aggregation is checked against explicit concatenated indices.
 x=np.arange(1000*3,dtype=np.float64).reshape(1000,3)/100;starts=np.array([[0,10,999,300],[35,500,200,999]]);b=bootstrap_means(x,starts);manual=[]
 for s in starts:
  ids=np.concatenate([(start+np.arange(BLOCK))%len(x) for start in s])[:len(x)];manual.append(x[ids].mean(0))
 assert np.allclose(b,manual,rtol=0,atol=1e-10)
 omega,rho,lag,n=nw(np.zeros(1000),12);assert omega==0 and lag==11
 run.js('statistics_selftest.json',dict(paired_block_sums_match_explicit_indices=True,zero_differential_handled=True,passed=True,synthetic_inputs_not_scientific_results=True))
def execute():
 start=time.perf_counter();selftest();manifest=run.rows(P/'loss_manifest.csv');raw={};citymeta={};series={};reps={};lookup={};blockstarts={};rng=np.random.default_rng(SEED)
 for m in manifest:
  assert run.sha(P/m['loss_file'])==m['sha256']
  with np.load(P/m['loss_file']) as z:raw[m['checkpoint']]={k:np.asarray(z[k],dtype=np.float64) for k in z.files}
  for city_index in range(2):
   ids=range(city_index*4,city_index*4+4);lengths={len(raw[m['checkpoint']]['c'+str(cid)]) for cid in ids};assert len(lengths)==1
   citymeta[m['family'],city_index]=lengths.pop()
 # Each city is a separate chronology; resampling indices are shared by every method and seed.
 for family in ['0408','0307']:
  keys=[m['checkpoint'] for m in manifest if m['family']==family]
  for city in range(2):
   cols=[];columnkeys=[]
   for key in keys:
    for group in GROUPS:
     ids=list(range(city*4,city*4+4)) if group=='All' else [city*4,city*4+1] if group=='Rich' else [city*4+2,city*4+3]
     local=np.mean([raw[key]['c'+str(cid)] for cid in ids],axis=0)
     for j,outcome in enumerate(OUTCOMES):cols.append(local[:,j]);columnkeys.append((key,group,j))
   matrix=np.column_stack(cols);n=len(matrix);starts=rng.integers(0,n,size=(REPS,math.ceil(n/BLOCK)),dtype=np.int32);blockstarts[family+'_city'+str(city)]=starts;boot=bootstrap_means(matrix,starts)
   for j,key in enumerate(columnkeys):series[(family,city)+key]=matrix[:,j];reps[(family,city)+key]=boot[:,j]
 np.savez_compressed(P/'bootstrap_block_starts.npz',**blockstarts)
 results=[]
 for q in planned_tests():
  family=q['family'];group=q['group'];column=q['column'];h=12 if q['outcome']=='Mean12' else int(q['outcome'][1:]);delta=[];boot=[];hac=[]
  for city in range(2):
   a=np.mean([series[family,city,k,group,column] for k in q['method']],axis=0);b=np.mean([series[family,city,k,group,column] for k in q['baseline']],axis=0);difference=b-a;delta.append(float(difference.mean()));hac.append(nw(difference,h))
   boot.append(np.mean([reps[family,city,k,group,column] for k in q['baseline']],axis=0)-np.mean([reps[family,city,k,group,column] for k in q['method']],axis=0))
  mean=float(np.mean(delta));variance=sum(x[0]/x[3] for x in hac)/4;se=math.sqrt(variance)
  if se==0:z=0. if mean==0 else math.copysign(math.inf,mean);p=1. if mean==0 else 0.
  else:z=mean/se;p=float(2*ndtr(-abs(z)))
  samples=(boot[0]+boot[1])/2;lower,upper=np.quantile(samples,[.025,.975]);row=dict(scenario=q['scenario'],family=family,seed=q['seed'],method='+'.join(q['method']),baseline='+'.join(q['baseline']),group=group,outcome=q['outcome'],mean_mae_improvement=mean,dm_z=z,p_two_sided=p,ci95_low=float(lower),ci95_high=float(upper),bootstrap_reps=REPS,block_length=BLOCK,degenerate_variance=se==0)
  for city,(omega,rho,lag,n) in enumerate(hac):row.update({f'city{city}_mean_improvement':delta[city],f'city{city}_n':n,f'city{city}_hac_lag':lag,f'city{city}_rho':rho,f'city{city}_lrv':omega})
  results.append(row)
 order=np.argsort([r['p_two_sided'] for r in results]);adjusted=0.
 for i,index in enumerate(order):adjusted=max(adjusted,min(1.,(len(results)-i)*results[index]['p_two_sided']));results[index]['p_holm_global']=adjusted
 for r in results:
  r['ci_excludes_zero']=r['ci95_low']>0 or r['ci95_high']<0;r['supports_method_improvement']=r['mean_mae_improvement']>0 and r['ci95_low']>0 and r['p_holm_global']<.05;r['supports_baseline_improvement']=r['mean_mae_improvement']<0 and r['ci95_high']<0 and r['p_holm_global']<.05
 run.write('statistics.csv',results)
 run.js('statistics_summary.json',dict(complete=True,tests=len(results),holm_family_size=len(results),method_improvements=sum(r['supports_method_improvement'] for r in results),baseline_improvements=sum(r['supports_baseline_improvement'] for r in results),non_significant_is_not_equivalence=True,elapsed_seconds=time.perf_counter()-start,bootstrap_seed=SEED,block_length=BLOCK,replicates=REPS,numpy=np.__version__,scipy=scipy.__version__,loss_files=len(manifest),city_window_counts={str(k):v for k,v in citymeta.items()}))
 print('STATISTICS_COMPLETE',len(results),round(time.perf_counter()-start,2),flush=True)
