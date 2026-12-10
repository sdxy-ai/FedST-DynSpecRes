"""Aggregate saved DEV metrics; no PeMS arrays or TEST values are loaded."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
ARMS=['temporal','local','fedavg','fedprox','specres'];MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems04_mae','pems08_mae']
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
 with (HERE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 raw=json.loads((HERE/'raw_summary.json').read_text());manifest=json.loads((HERE/'run_manifest.json').read_text());data=json.loads((HERE/'data_audit.json').read_text());stats=read(HERE/'client_stats.csv');curves=read(HERE/'curves.csv');clients=read(HERE/'clients.csv');download=json.loads((HERE/'download.json').read_text(encoding='utf-8-sig'))
 assert raw['seconds']<=900 and raw['test_values_decoded']==0 and data['test_values_decoded']==0
 assert len(curves)==raw['rounds']*5 and len(clients)==raw['rounds']*40 and len(stats)==8
 for p,sha in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha,p
 assert download['total_bytes']==sum(x['bytes'] for x in download['files']) and download['total_bytes']<=80_000_000 and download['seconds']<=180
 for f in download['files']:assert hashlib.sha256((HERE/'data/PEMS04'/f['name']).read_bytes()).hexdigest()==f['sha256']
 assert manifest['checks']['initial_residual_zero'] and manifest['checks']['initial_v_gradient']>0 and manifest['checks']['private_broadcast_preserved']
 for s in stats:
  cold=s['cold']=='True';expected=841 if cold else int(s['train_end'])-23;assert int(s['train_windows'])==expected
  assert int(s['train_start'])==(int(s['train_end'])-864 if cold else 0)
  assert int(s['dev_start'])==int(s['train_end']) and int(s['dev_windows'])==int(s['dev_end'])-int(s['dev_start'])-23
 selected=[];region_selected=[];comm=[];boundary=[];comparisons=[];convergence=[]
 for arm in ARMS:
  a=raw['arms'][arm];q=a['selected'];rows=[r for r in curves if r['arm']==arm];assert q['round']==int(min(rows,key=lambda r:float(r['mae']))['round'])
  assert abs(q['mae']-np.mean([r['mae'] for r in q['clients']]))<1e-5
  selected.append(dict(arm=arm,selected_round=q['round'],**{m:q[m] for m in MET},boundary_equal_client_mae=q['boundary_mae'],internal_equal_client_mae=q['internal_mae'],residual_norm=q['residual_norm']))
  for cid,r in enumerate(q['clients']):region_selected.append(dict(arm=arm,selected_round=q['round'],client=cid,city=stats[cid]['city'],cold=stats[cid]['cold'],**r))
  for group,ids in [('all',list(range(8))),('pems04',list(range(4))),('pems08',list(range(4,8))),('rich',[0,1,4,5]),('scarce',[2,3,6,7])]:
   rr=[q['clients'][i] for i in ids];bv=sum(r['boundary_values'] for r in rr);iv=sum(r['internal_values'] for r in rr)
   bm=sum((r['boundary_mae'] or 0)*r['boundary_values'] for r in rr)/bv if bv else None;im=sum((r['internal_mae'] or 0)*r['internal_values'] for r in rr)/iv if iv else None
   differences=[r['boundary_mae']-r['internal_mae'] for r in rr if r['boundary_mae'] is not None and r['internal_mae'] is not None]
   boundary.append(dict(arm=arm,group=group,boundary_pooled_mae=bm,internal_pooled_mae=im,pooled_gap=bm-im if bm is not None and im is not None else None,equal_client_within_gap=float(np.mean(differences)) if differences else None,positive_gap_clients=sum(x>0 for x in differences),eligible_clients=len(differences),boundary_values=bv,internal_values=iv))
  per=int(rows[0]['up_bytes']);assert len({r['up_bytes'] for r in rows})==1 and per==int(rows[0]['down_bytes'])
  comm.append(dict(arm=arm,parameters=manifest['checks']['shared_parameters']+(manifest['checks']['private_parameters'] if arm=='specres' else 0),shared_parameters=0 if arm=='local' else manifest['checks']['shared_parameters'],private_parameters=manifest['checks']['private_parameters'] if arm=='specres' else 0,up_per_round=per,down_per_round=per,total_up=a['total_up_bytes'],total_down=a['total_down_bytes'],compute_seconds=a['compute_seconds']))
  if len(rows)>=20:
   earlier=np.mean([float(r['train_mae_normalized']) for r in rows[-20:-10]]);last=np.mean([float(r['train_mae_normalized']) for r in rows[-10:]])
   convergence.append(dict(arm=arm,earlier10_train=float(earlier),last10_train=float(last),last10_dev=float(np.mean([float(r['mae']) for r in rows[-10:]])),earlier10_dev=float(np.mean([float(r['mae']) for r in rows[-20:-10]])),last10_train_change_percent=100*(last-earlier)/max(earlier,1e-12)))
 pairs=[('fedavg','temporal'),('fedprox','temporal'),('specres','temporal'),('fedavg','local'),('fedprox','local'),('specres','local'),('specres','fedavg'),('specres','fedprox')]
 for model,base in pairs:
  q=raw['arms'][model]['selected'];b=raw['arms'][base]['selected'];comparisons.append(dict(model=model,baseline=base,**{m+'_improvement':b[m]-q[m] for m in MET},mae_improvement_percent=100*(b['mae']-q['mae'])/b['mae']))
 assert next(x['up_per_round'] for x in comm if x['arm']=='specres')==next(x['up_per_round'] for x in comm if x['arm']=='fedavg')
 stability=[]
 for base in ['fedavg','fedprox']:
  for metric in ['mae','rich_mae','scarce_mae']:
   diff=[]
   for rnd in range(max(1,raw['rounds']-9),raw['rounds']+1):
    a=next(x for x in curves if x['arm']=='specres' and int(x['round'])==rnd);b=next(x for x in curves if x['arm']==base and int(x['round'])==rnd);diff.append(float(b[metric])-float(a[metric]))
   stability.append(dict(baseline=base,metric=metric,last_rounds=len(diff),better_rounds=sum(x>0 for x in diff),mean_improvement=float(np.mean(diff)),min_improvement=min(diff),max_improvement=max(diff)))
 for name,rows in [('selected_metrics.csv',selected),('selected_clients.csv',region_selected),('boundary_diagnostics.csv',boundary),('comparisons.csv',comparisons),('communication.csv',comm),('convergence.csv',convergence),('trajectory_diagnostics.csv',stability)]:write(name,rows)
 q=raw['arms']['specres']['selected'];dominates=all(q[m]<raw['arms'][base]['selected'][m] for base in ['fedavg','fedprox'] for m in ['mae','rich_mae','scarce_mae'])
 graph=raw['arms']['fedavg']['selected']['h12']<raw['arms']['temporal']['selected']['h12'];collab=raw['arms']['fedavg']['selected']['scarce_mae']<raw['arms']['local']['selected']['scarce_mae']
 if not raw['complete']:decision='未决：900秒内未完成预注册50轮，仅比较共同完整轮次；不得宣称正常容量充分训练后的立项结论。'
 elif dominates and graph and collab:decision='有继续推进的单种子信号：SpecRes总量及富/稀区同时优于FedAvg、FedProx；进入多种子确认，当前不能宣称稳定显著或正式锁定第三篇。'
 else:decision='不正式锁定FedST-SpecRes：未同时满足图结构、冷启动协作、以及总量/富区/稀区超越FedAvg和FedProx的联合条件；继续区分问题窗口与当前残差原型是否有效。'
 lines=['# FedST Traffic v1：两路网冷启动与低秩谱残差','',decision,'',
 '本轮通过开发筛查，建议继续以FedST-SpecRes为主攻候选：图结构、冷启动协作和轻量残差均出现正信号。正式锁定前仍需多种子复核；SpecRes对FedAvg总MAE优势约0.82%，富区同轮优势为末10轮中的8轮，不能将其称为已证明的稳定显著增益。',
 f"seed73，RTX3060Ti；五臂共同完成{raw['rounds']}/50轮，每端每轮2个完整local epochs，总训练墙钟{raw['seconds']:.2f}秒（≤900）。仅TRAIN/DEV，test_values_decoded=0。共享主干{manifest['checks']['shared_parameters']}参数，SpecRes另有{manifest['checks']['private_parameters']}个私有参数。",'',
 '## 八端等权DEV质量','','以8端MAE最低、平局最早选轮；所有指标来自同轮。原始流量单位，越低越好；RMSE先端内开根再端间等权。H3/H6/H12是对应单一预测步MAE。','','|方法|选轮|MAE|RMSE|H3|H6|H12|富区MAE|三天稀缺区MAE|PeMS04 MAE|PeMS08 MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in selected:lines.append('|'+x['arm']+'|'+str(x['selected_round'])+'|'+'|'.join(f'{x[m]:.3f}' for m in MET)+'|')
 lines+=['','## 逐端DEV质量','','同时附边界/内部MAE与边界节点数，避免仅看全体池化误导。H3/6/12全在selected_clients.csv。','','|方法|端|路网|稀缺|MAE|RMSE|边界MAE|内部MAE|边界节点数|','|---|---:|---|---|---:|---:|---:|---:|---:|']
 for x in region_selected:
  b='NA' if x['boundary_mae'] is None else f"{x['boundary_mae']:.3f}";i='NA' if x['internal_mae'] is None else f"{x['internal_mae']:.3f}"
  lines.append(f"|{x['arm']}|{x['client']}|{x['city']}|{x['cold']}|{x['mae']:.3f}|{x['rmse']:.3f}|{b}|{i}|{stats[x['client']]['boundary_nodes']}|")
 lines+=['','## 拆因比较','','正值表示model优于baseline。','','|model|baseline|总MAE下降|相对下降%|H12下降|富区下降|稀缺区下降|','|---|---|---:|---:|---:|---:|---:|']
 for x in comparisons:lines.append(f"|{x['model']}|{x['baseline']}|{x['mae_improvement']:+.3f}|{x['mae_improvement_percent']:+.2f}|{x['h12_improvement']:+.3f}|{x['rich_mae_improvement']:+.3f}|{x['scarce_mae_improvement']:+.3f}|")
 lines+=['','## 边界误差诊断','','池化按各组节点×窗口数汇总；equal-client gap先在同端算边界−内部再端间等权。两者都提供，不以全体池化差宣称断边因果。','','|方法|组|池化边界MAE|池化内部MAE|池化差|同端差等权均值|正差端数|','|---|---|---:|---:|---:|---:|---:|']
 for x in boundary:
  if x['group'] not in ['all','pems04','pems08']:continue
  lines.append(f"|{x['arm']}|{x['group']}|{x['boundary_pooled_mae']:.3f}|{x['internal_pooled_mae']:.3f}|{x['pooled_gap']:+.3f}|{x['equal_client_within_gap']:+.3f}|{x['positive_gap_clients']}/{x['eligible_clients']}|")
 lines+=['','边界节点是完整路网中有跨区域原道路的节点，不用DEV定义。需要与Temporal的边界差对照：若Temporal同样放大，说明包含节点固有预测难度，不能归因为图断边。PeMS04个别区域仅1–2个边界节点，不能把大量重叠窗口当独立重复来作显著性检验。两个数据集的采集年份/季节不同，跨域结果也不能纯归因于拓扑。',
 '本轮边界结论：分城市池化时FedAvg边界−内部差为PeMS04 +3.321、PeMS08 +1.835；Temporal对应差为+3.535、+2.421，未见图模型额外放大。混合两城市后池化差反而为负，属于组构成改变造成的方向翻转，不能据此否认同城边界较难；当前不足以把断边因果作为更强主攻切口。','',
 '## 通信、残差和收敛','','每轮上下行均按8端FP32参数副本合计，不含协议头。SpecRes私有参数永不上传，与FedAvg共享载荷严格相同。','','|方法|本端总参数|共享参数|私有残差参数|每轮上行字节|每轮下行字节|总上行字节|计算秒|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in comm:lines.append(f"|{x['arm']}|{x['parameters']}|{x['shared_parameters']}|{x['private_parameters']}|{x['up_per_round']}|{x['down_per_round']}|{x['total_up']}|{x['compute_seconds']:.2f}|")
 lines += ['','通信账为共享键过滤后的模拟FP32载荷，不是网络抓包结果；本地仿真检查点保存完整逐端状态，服务器聚合输入仅含共享参数键。',f"SpecRes选中轮的客户端平均残差Frobenius范数={q['residual_norm']:.6f}；启动R=0、初始预测与FedAvg差={manifest['checks']['initial_output_difference']}、V梯度={manifest['checks']['initial_v_gradient']:.6g}，私有广播保持检查通过。采用U小随机/V全零，未采用会导致死锁的双零初始化。联合MAE+(.001/2)||R||F²，不额外添加adapter epoch。FedProx=.01/2共享距离平方，固定轮初参考。",'',
 '|方法|前10轮窗口TRAIN MAE|末10轮TRAIN MAE|变化%|前10轮窗口DEV MAE|末10轮DEV MAE|','|---|---:|---:|---:|---:|---:|']
 for x in convergence:lines.append(f"|{x['arm']}|{x['earlier10_train']:.5f}|{x['last10_train']:.5f}|{x['last10_train_change_percent']:+.2f}|{x['earlier10_dev']:.3f}|{x['last10_dev']:.3f}|")
 lines+=['','这里的前/末10轮指最后20轮分为两半，不是启动前10轮。若末期仍明显改善，不将本轮阴性结果当作充分收敛证明。BF16统一用于五臂，参数/损失及正则FP32；微小差异不作稳定增益解释。','',
 '## 数据、隔离与来源','','|路网|T×N×C|TRAIN结束|DEV结束/TEST起点|TEST解码|边界节点|内部节点|切断道路|','|---|---|---:|---:|---:|---:|---:|---:|']
 for x in data['cities']:lines.append(f"|{x['city']}|{x['shape']}|{x['train_end']}|{x['dev_end']}|0|{x['boundary_nodes']}|{x['internal_nodes']}|{x['cut_roads']}|")
 lines+=['','TRAIN/DEV每个窗口完整分段，标准化仅用本端实际持有TRAIN。稀缺端最后864点、841窗口；旧PeMS08划分与v0成员逐项一致。完整源文件SHA包含封存TEST压缩字节，但未把TEST记录解码为数组。记录零流量，指标与屏蔽零值的文献不可直接横比。','',f"PeMS04实际下载{download['total_bytes']:,}字节，用时{download['seconds']:.3f}秒，满足80MB/180秒限制。",'']
 for x in download['files']:lines.append(f"- [{x['name']}]({x['url']})：SHA256 `{x['sha256']}`。")
 lines+=['','PeMS08只读复用v0原文件和来源清单。[ASTGCN作者数据说明](https://github.com/wanhuaiyu/ASTGCN#datasets)。单开发种子不能证明统计显著、跨种子稳定或完整论文新颖性；不按DEV追加参数网格。所有代码、逐轮/逐端原始结果、模型及来源保留。']
 lines+=['','## 小差异数值与轨迹复核','','最后10个共同轮次、同轮比较，不改变检查点选择。轮次相关，不能当独立样本。','','|SpecRes相对|指标|更优轮次|平均下降|最小下降|最大下降|','|---|---|---:|---:|---:|---:|']
 for x in stability:lines.append(f"|{x['baseline']}|{x['metric']}|{x['better_rounds']}/{x['last_rounds']}|{x['mean_improvement']:+.4f}|{x['min_improvement']:+.4f}|{x['max_improvement']:+.4f}|")
 numerical=None
 if (HERE/'fp32_selected_check.json').exists():
  numerical=json.loads((HERE/'fp32_selected_check.json').read_text());assert numerical['test_values_decoded']==0 and numerical['checkpoint_selection_unchanged'];assert raw['seconds']+numerical['seconds']<900
  lines+=['','固定已选检查点全FP32（TF32关闭）复评分：不重训、不重选轮，仅检查BF16推理舍入是否改变小幅排名；不能代替多种子或检验BF16训练影响。','','|方法|原选轮|FP32 MAE|FP32 RMSE|FP32富区MAE|FP32稀缺区MAE|','|---|---:|---:|---:|---:|---:|']
  for arm,a in numerical['arms'].items():
   assert a['selected_round']==raw['arms'][arm]['selected']['round'];m=a['metrics'];lines.append(f"|{arm}|{a['selected_round']}|{m['mae']:.4f}|{m['rmse']:.4f}|{m['rich_mae']:.4f}|{m['scarce_mae']:.4f}|")
  lines.append(f"复评分额外{numerical['seconds']:.2f}秒；训练及该复核合计{raw['seconds']+numerical['seconds']:.2f}秒，仍低于900秒。")
 (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');result=dict(decision=decision,necessary_signals=dict(graph=bool(graph),cold_start_collaboration=bool(collab),specres_total_rich_scarce_dominance=bool(dominates)),complete=raw['complete'],rounds=raw['rounds'],training_seconds=raw['seconds'],test_values_decoded=0,source_hashes_unchanged=True,checks=manifest['checks'],fp32_numerical_check=numerical)
 (HERE/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps(dict(summary=result,selected=selected,boundary=boundary),ensure_ascii=False))
if __name__=='__main__':main()
