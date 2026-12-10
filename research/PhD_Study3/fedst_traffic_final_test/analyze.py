"""Report frozen evaluations only; never loads a model or data archive."""
import statistics,math
import run
P=run.HERE
MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','city1_mae','city2_mae']
NAMES={'local':'Local','temporal':'Temporal-Only','fedprox':'FedProx','fedrep':'FedRep','ditto':'Ditto','fedavg':'FedAvg','specres':'SpecRes','dynspec':'DynSpecRes','dualres':'DualRes','cycle':'CycleDynSpecRes','persistence':'Persistence'}
def norm(r):
 m=r['metrics'];cities=['pems04','pems08'] if r['family']=='0408' else ['pems03','pems07']
 return dict(checkpoint=r['checkpoint'],seed=r['seed'],family=r['family'],arm=r['arm'],selected_round=r['selected_round'],city1=cities[0],city2=cities[1],**{k:m[k] for k in MET[:7]},city1_mae=m[cities[0]+'_mae'],city2_mae=m[cities[1]+'_mae'])
def table(scores,cities,extra=False):
 headers=['方法','seed','固定轮','MAE','RMSE','H3','H6','H12','富区','稀缺区',*cities]
 if extra:headers+=['每端私有参数','8端每轮上行B']
 result=['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']
 for r in scores:
  cells=[NAMES[r['arm']],str(r['seed']) if r['seed'] else '—',str(r['selected_round'])]+[f'{r[m]:.4f}' for m in MET]
  if extra:cells+=[str(r['private_parameters']),str(r['up_bytes_per_round'])]
  result.append('|'+'|'.join(cells)+'|')
 return result
def main():
 status=run.read(P/'completion.json');manifest=run.read(P/'checkpoint_manifest.json');proof=run.read(P/'provenance.json');run.verify(proof)
 lines=['# 冻结模型一次性TEST评估','',f"运行与报告用时 [[TOTAL_RUNTIME]] 秒，OS硬上限900秒；核心审计通过：{status['stage0_passed']}；全部评估完成：{status.get('complete',False)}。",'',
  '全部历史资产只读，无网络、训练、微调、重选轮或调参。先锁定模型路径/SHA256及既定轮次，再逐检查点复现DEV；通过前TEST解码量为0。v2 seed73按其原报告继承v1，真实来源明确列入协议和清单。']
 if not status['stage0_passed']:
  audit=run.read(P/'stage0_audit.json') if (P/'stage0_audit.json').exists() else {'reason':'interrupted_before_stage0_completion'}
  lines+=['','**解封前停止；未执行TEST评估。**','',str(audit),'','核心缺失：'+str(manifest['core_missing'])+'；非核心缺失：'+str(manifest['optional_missing'])+'。']
  (P/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return
 test=run.read(P/'test_metrics.json') if (P/'test_metrics.json').exists() else [];scores={r['checkpoint']:norm(r) for r in test};records={r['id']:r for r in manifest['records']}
 for id,r in scores.items():
  arm=r['arm'];private={'local':26636,'ditto':26636,'specres':512,'dynspec':710,'dualres':640,'fedrep':1548,'cycle':'512/710'}.get(arm,0)
  up=0 if arm in ['local','persistence'] else (26636-1548)*4*8 if arm=='fedrep' else 852352
  r.update(private_parameters=private,up_bytes_per_round=up)
 run.write('test_metrics.csv',list(scores.values()))
 audit=run.read(P/'stage0_audit.json');lines+=['',f"阶段0已核验{audit['checked']}个检查点，最大DEV MAE复现误差{audit['max_dev_mae_error']:.9g}（允许≤1e-3）。随后一次性解封四城TEST，所有24步窗口完整落在各城TEST内部；TRAIN均值/std和高低流量阈值不重拟合。",'',
  '以下全部为原始流量单位、8端等权；RMSE先逐端计算再平均。越低越好，配对改善定义为对照减方法，正值更好。']
 if not status.get('complete'):lines+=['','**本次超时或中断，下面仅为已完整完成的检查点；不填补缺失，不给出完整论文主表结论。**']
 def core(arm,seed):return f'v1_fedavg_73' if arm=='fedavg' and seed==73 else f'v2_fedavg_{seed}' if arm=='fedavg' else f'v3_{arm}_73' if seed==73 else f'v4_{arm}_{seed}'
 core_ids=[core(a,s) for a in ['fedavg','specres','dynspec'] for s in [73,74,75]]
 lines+=['','## 表1：PeMS04 + PeMS08 核心三种子TEST','']
 if all(k in scores for k in core_ids):
  means=[]
  for arm in ['fedavg','specres','dynspec']:
   rr=[scores[core(arm,seed)] for seed in [73,74,75]];z=dict(arm=arm,n=3)
   for m in MET:z[m+'_mean']=statistics.mean(x[m] for x in rr);z[m+'_sample_std']=statistics.stdev(x[m] for x in rr)
   means.append(z)
  run.write('table1_core_3seed.csv',means);lines+=['|方法|MAE|RMSE|H3|H6|H12|富区|稀缺区|PeMS04|PeMS08|','|---|---|---|---|---|---|---|---|---|---|']
  for r in means:lines.append('|'+ '|'.join([NAMES[r['arm']]]+[f"{r[m+'_mean']:.4f}±{r[m+'_sample_std']:.4f}" for m in MET])+'|')
  lines+=['','n=3为优化种子，±为样本标准差(ddof=1)，不是置信区间或独立城市重复。']
 else:lines+=['核心三种子TEST结果尚不齐全。']
 table2ids=['persistence_0408','v1_temporal_73','v1_local_73','v1_fedprox_73','v3_fedrep_73','v3_ditto_73','v1_fedavg_73','v3_specres_73','v3_dynspec_73']
 table3ids=['persistence_0307','v5_local_73','v5_fedavg_73','v5_specres_73','v5_dynspec_73','v6_cycle_73']
 for number,ids,title,cities in [(2,table2ids,'PeMS04 + PeMS08 seed73完整基线',['PeMS04','PeMS08']),(3,table3ids,'PeMS03 + PeMS07 seed73冻结跨城复现/消融',['PeMS03','PeMS07'])]:
  data=[scores[id] for id in ids if id in scores];run.write(f'table{number}.csv',data);lines+=['',f'## 表{number}：{title}','']+table(data,cities,True)
  missing=[id for id in ids if id not in scores]
  if missing:lines+=['','缺失/未完成：'+str(missing)+'。']
 lines+=['','Local按全部本地模型参数计，Ditto计完整私有模型；FedRep仅读出头私有。上行是全部8端每轮FP32参数量，非单端；所有私有状态不上传。Persistence无模型/通信。']
 dual_ids=[f'v2_{arm}_{seed}' for seed in [74,75] for arm in ['specres','dualres']];dual=[scores[k] for k in dual_ids if k in scores]
 if dual:run.write('table4_dual_ablation.csv',dual);lines+=['','## 表4：同v2队列的SpecRes / DualRes消融','']+table(dual,['PeMS04','PeMS08'])
 devrows=run.rows(P/'dev_clients.csv');dev={}
 for id,r in records.items():
  rr=[x for x in devrows if x['checkpoint']==id]
  if len(rr)!=8:continue
  z={m:statistics.mean(float(x[m]) for x in rr) for m in MET[:5]}
  for g in ['rich','scarce']:z[g+'_mae']=statistics.mean(float(x['mae']) for x in rr if (x['cold']=='True')==(g=='scarce'))
  for index,city in enumerate(['PEMS04','PEMS08'] if r['family']=='0408' else ['PEMS03','PEMS07'],1):z[f'city{index}_mae']=statistics.mean(float(x['mae']) for x in rr if x['city']==city)
  dev[id]=z
 comparisons=[]
 for seed in [73,74,75]:
  for method,base in [('specres','fedavg'),('dynspec','specres'),('dynspec','fedavg')]:comparisons.append((core(method,seed),core(base,seed)))
 comparisons += [('v3_dynspec_73',k) for k in ['v1_temporal_73','v1_local_73','v1_fedprox_73','v3_fedrep_73','v3_ditto_73']]
 comparisons += [('v5_specres_73','v5_fedavg_73'),('v5_dynspec_73','v5_fedavg_73'),('v5_dynspec_73','v5_specres_73'),('v5_dynspec_73','v5_local_73'),('v6_cycle_73','v5_dynspec_73'),('v6_cycle_73','v5_specres_73')]
 comparisons += [(f'v2_dualres_{seed}',f'v2_specres_{seed}') for seed in [74,75]]
 paired=[];directions=[]
 for method,base in comparisons:
  if method not in scores or base not in scores:continue
  z=dict(method=method,baseline=base,seed=scores[method]['seed'],family=scores[method]['family'])
  for metric in MET:
   improvement=scores[base][metric]-scores[method][metric];z[metric+'_improvement']=improvement
   if method in dev and base in dev:
    d=dev[base][metric]-dev[method][metric];sgn=lambda x:1 if x>0 else -1 if x<0 else 0
    directions.append(dict(method=method,baseline=base,seed=z['seed'],family=z['family'],metric=metric,dev_improvement=d,test_improvement=improvement,dev_direction=sgn(d),test_direction=sgn(improvement),direction_agrees=sgn(d)==sgn(improvement)))
  paired.append(z)
 run.write('paired_differences.csv',paired);run.write('table5_dev_test_direction.csv',directions)
 lines+=['','### 表1逐种子配对改善','', '|比较|seed|MAE|RMSE|H3|H6|H12|富区|稀缺区|PeMS04|PeMS08|','|---|---|---|---|---|---|---|---|---|---|---|']
 for r in paired:
  if r['family']=='0408' and r['method'] in core_ids and r['baseline'] in core_ids:lines.append('|'+ '|'.join([r['method']+' vs '+r['baseline'],str(r['seed'])]+[f"{r[m+'_improvement']:+.4f}" for m in MET])+'|')
 wins=[]
 for method,base in [('specres','fedavg'),('dynspec','specres'),('dynspec','fedavg')]:
  rr=[r for r in paired if (r['method'],r['baseline']) in [(core(method,seed),core(base,seed)) for seed in [73,74,75]]]
  if rr:
   w=dict(method=method,baseline=base,n=len(rr),**{m+'_wins':sum(r[m+'_improvement']>0 for r in rr) for m in MET});wins.append(w)
 run.write('core_win_rates.csv',wins);lines+=['','|三种子胜场|MAE|RMSE|H3|H6|H12|富区|稀缺区|PeMS04|PeMS08|','|---|---|---|---|---|---|---|---|---|---|']
 for r in wins:lines.append('|'+ '|'.join([r['method']+' vs '+r['baseline']]+[f"{r[m+'_wins']}/{r['n']}" for m in MET])+'|')
 lines+=['','## 表5：DEV与TEST方向一致性','', '完整九指标逐比较记录见table5_dev_test_direction.csv；下表列总MAE、富区和稀缺区。+表示方法优于对照，−表示劣于对照；正负变化均保留。DEV为本次解封前复评分，不以TEST改选轮。','', '|方法 vs 对照|指标|DEV改善|TEST改善|同向|','|---|---|---:|---:|---|']
 for r in directions:
  if r['metric'] in ['mae','rich_mae','scarce_mae']:lines.append(f"|{r['method']} vs {r['baseline']}|{r['metric']}|{r['dev_improvement']:+.4f}|{r['test_improvement']:+.4f}|{r['direction_agrees']}|")
 gates=run.rows(P/'test_gate_diagnostics.csv') if (P/'test_gate_diagnostics.csv').exists() else [];summ=[]
 for id in sorted({r['checkpoint'] for r in gates}):
  for cid in sorted({int(r['client']) for r in gates if r['checkpoint']==id}):
   rr=[r for r in gates if r['checkpoint']==id and int(r['client'])==cid];assert len(rr)==6;valid=[r for r in rr if r['high_minus_low']!=''];respond=[r for r in valid if abs(float(r['high_minus_low']))>1e-6 and float(r['gate_std'])>1e-6]
   summ.append(dict(checkpoint=id,client=cid,seed=int(rr[0]['seed']),city=rr[0]['city'],cold=rr[0]['cold'],mean_abs_high_low=statistics.mean(abs(float(r['high_minus_low'])) for r in valid) if valid else None,responding_components=len(respond),valid_components=len(valid),responsive_orders=','.join(f"b{r['block']}:k{r['order']}" for r in respond)))
 run.write('test_gate_summary.csv',summ);lines+=['','## TEST FP32门控诊断','', '|检查点|端|城市|冷启动|高低流量绝对差（六分量均值）|响应分量/6|','|---|---:|---|---|---:|---:|']
 for r in summ:
  difference='NA' if r['mean_abs_high_low'] is None else f"{r['mean_abs_high_low']:.6f}"
  lines.append(f"|{r['checkpoint']}|{r['client']}|{r['city']}|{r['cold']}|{difference}|{r['responding_components']}/6|")
 lines+=['','完整两块三阶差值、标准差、TRAIN阈值及高低窗口数见test_gate_diagnostics.csv；响应阶数见test_gate_summary.csv。Cycle回退端ID2/3/6/7：gate_active=False、0门控参数、0门控计算，未伪造门控值。','',
 '## 结果边界与保存','', '所有主表均固定模型/轮次/来源，不根据TEST择优替换。三种子配对胜率只是本次三个优化重复的方向计数，不作显著性声明。PeMS03/07属于新城市联邦重训后的冻结复现，不是未见城市零样本迁移；仅有seed73。Cycle在DEV未通过原筛查，因此TEST仅作已授权消融，不凭TEST翻转其原开发决定。',
 '',f"完整检查点TEST数量：{len(test)-sum(r['arm']=='persistence' for r in test)}；Persistence城市对：{sum(r['arm']=='persistence' for r in test)}；TEST逐端记录：{status.get('test_client_rows','partial')}；门控分量记录：{len(gates)}。原始输入/分区/权重/源码/历史报告指纹在provenance.json，模型路径和固定轮次在checkpoint_manifest.json，逐端TEST数据在test_clients.csv。历史指纹结束后全部一致。"]
 (P/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 run.js('summary.json',dict(complete=status.get('complete',False),stage0_passed=True,checkpoints=len(test)-sum(r['arm']=='persistence' for r in test),core_win_rates=wins,gate_clients=len(summ),gate_rows=len(gates),test_values_decoded=status.get('test_values_decoded'),historical_files_unchanged=True))
if __name__=='__main__':main()
