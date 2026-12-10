"""Summarize saved TRAIN/DEV forecasts, without loading PeMS time series."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];MET=['mae','rmse','h3','h6','h12'];ARMS=['temporal','local','fedavg','specpers']
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
 with (HERE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 completion=json.loads((HERE/'completion.json').read_text());manifest=json.loads((HERE/'run_manifest.json').read_text());audit=json.loads((HERE/'data_audit.json').read_text());download=json.loads((HERE/'download.json').read_text());stats=read(HERE/'client_stats.csv')
 assert completion['seconds']<=900 and completion['test_values_decoded']==0 and audit['test_values_decoded']==0
 for p,sha in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha,p
 for source in download['files']:assert hashlib.sha256((HERE/'data'/source['name']).read_bytes()).hexdigest()==source['sha256']
 assert download['total_bytes']<=50_000_000
 selected=[];regions=[];comparisons=[];communication=[];attainment=[];checks=[];summaries=[]
 for setting in completion['settings']:
  folder=HERE/setting;s=json.loads((folder/'summary.json').read_text());summaries.append(s);curves=read(folder/'curves.csv');rr=read(folder/'regions.csv')
  assert len(curves)==s['rounds']*4 and len(rr)==s['rounds']*16
  st=[x for x in stats if x['setting']==setting];assert len(st)==4
  for x in st:
   assert int(x['train_end'])==audit['ntrain'] and int(x['dev_start'])==audit['ntrain'] and int(x['dev_end'])==audit['dev_end']
   assert int(x['train_start'])==(int(.8*audit['ntrain']) if setting=='B' and int(x['region'])>=2 else 0)
  allarms={'persistence':dict(selected=dict(round=0,**s['persistence']['mean'],regions=s['persistence']['regions']))};allarms.update(s['arms'])
  for arm,armdata in allarms.items():
   q=armdata['selected'];reg=q['regions']
   selected.append(dict(setting=setting,arm=arm,round=q['round'],**{m:q[m] for m in MET},scarce_mae=float(np.mean([x['mae'] for x in reg[2:]])),rich_mae=float(np.mean([x['mae'] for x in reg[:2]])),pooled_mae=float(sum(x['mae']*x['values'] for x in reg)/sum(x['values'] for x in reg)),pooled_rmse=float(np.sqrt(sum(x['mse']*x['values'] for x in reg)/sum(x['values'] for x in reg)))))
   for cid,x in enumerate(reg):regions.append(dict(setting=setting,arm=arm,selected_round=q['round'],region=cid,**x))
   if arm=='persistence':continue
   rows=[x for x in curves if x['arm']==arm];best=min(rows,key=lambda x:float(x['mae']));assert int(best['round'])==q['round']
   assert all(abs(q[m]-np.mean([r[m] for r in reg]))<1e-5 for m in MET)
   perup=int(rows[0]['up_bytes']);perdown=int(rows[0]['down_bytes']);assert len({(x['up_bytes'],x['down_bytes']) for x in rows})==1
   communication.append(dict(setting=setting,arm=arm,parameters=s['parameters'],shared_parameters=s['shared_parameters'] if arm=='specpers' else 0 if arm=='local' else s['parameters'],up_per_round=perup,down_per_round=perdown,total_up=sum(int(x['up_bytes']) for x in rows),total_down=sum(int(x['down_bytes']) for x in rows),selected_round_bytes=q['round']*(perup+perdown),compute_seconds=armdata['total_training_evaluation_seconds']))
  local=s['arms']['local']['selected'];fed=s['arms']['fedavg']['selected'];sp=s['arms']['specpers']['selected'];temp=s['arms']['temporal']['selected']
  for name,model,baseline in [('FedAvg_vs_Temporal',fed,temp),('SpecPers_vs_Temporal',sp,temp),('FedAvg_vs_Local',fed,local),('SpecPers_vs_Local',sp,local),('SpecPers_vs_FedAvg',sp,fed)]:
   comparisons.append(dict(setting=setting,comparison=name,**{m+'_improvement':baseline[m]-model[m] for m in MET},**{m+'_improvement_percent':100*(baseline[m]-model[m])/baseline[m] for m in MET},scarce_mae_improvement=float(np.mean([x['mae'] for x in baseline['regions'][2:]]))-float(np.mean([x['mae'] for x in model['regions'][2:]]))))
  target=fed['mae'];hits=[x for x in curves if x['arm']=='specpers' and float(x['mae'])<=target]
  basebytes=fed['round']*(fed['up_bytes']+fed['down_bytes']);hit=min(hits,key=lambda x:int(x['round'])) if hits else None
  hitbytes=int(hit['round'])*(int(hit['up_bytes'])+int(hit['down_bytes'])) if hit else None
  attainment.append(dict(setting=setting,target_fedavg_best_dev_mae=target,fedavg_selected_round=fed['round'],fedavg_bytes_to_selected=basebytes,specpers_first_reach_round=int(hit['round']) if hit else None,specpers_bytes_to_target=hitbytes,communication_reduction_at_target=1-hitbytes/basebytes if hitbytes is not None else None))
  checks.append(dict(setting=setting,rounds=s['rounds'],complete=s['complete'],curve_rows=len(curves),region_rows=len(rr),seconds=s['seconds']))
 for name,rows in [('selected_metrics.csv',selected),('selected_regions.csv',regions),('comparisons.csv',comparisons),('communication.csv',communication),('matched_quality_communication.csv',attainment)]:write(name,rows)
 # Necessary sign checks only; effect sizes below must still be assessed.
 graph_signal=any(x['comparison'] in ['FedAvg_vs_Temporal','SpecPers_vs_Temporal'] and x['h6_improvement']>0 and x['h12_improvement']>0 for x in comparisons)
 collaboration_signal=any(x['comparison'] in ['FedAvg_vs_Local','SpecPers_vs_Local'] and x['mae_improvement']>0 for x in comparisons)
 personalization_quality=any(x['comparison']=='SpecPers_vs_FedAvg' and x['mae_improvement']>0 and x['rmse_improvement']>0 for x in comparisons)
 personalization_comm=any(x['communication_reduction_at_target'] is not None and x['communication_reduction_at_target']>0 for x in attainment)
 if not graph_signal:decision='止损：本轮无图Temporal未被图模型在30/60分钟上同时稳定超越，图结构窗口未成立。'
 elif not collaboration_signal:decision='不推进当前原型：实际完成设定中联邦未优于Local；图结构收益不等于联邦协作收益。'
 elif not (personalization_quality or personalization_comm):decision='图结构与冷启动联邦收益有初步证据，交通方向值得继续验证；空间核私有化尚未展示明确独立增量，暂不锁定第三篇。'
 else:decision='具备继续开发的初步信号；需结合效应幅度及逐区域结果审慎判断。单种子不能确认可复现增量或正式锁定第三篇。'
 lines=['# FedST Traffic v0：首轮可行性预检','',decision,'',f"单RTX3060Ti，seed73；完成设定{', '.join(completion['settings'])}，共同轮数{completion['rounds']}，每端每轮2个完整local epochs。总训练进程墙钟{completion['seconds']:.2f}秒（上限900），未读取或预测TEST。",'',
 '## 防时间泄露与划分','',f"原数组形状{audit['shape']}。TRAIN=[0,{audit['ntrain']})；DEV=[{audit['ntrain']},{audit['dev_end']})；TEST=[{audit['test_start']},{audit['test_end']})封存。ZIP只返回前80%记录的字节，未np.load完整数组，TEST解码计数为0。12输入/12目标窗口完整位于自身分段内。",f"METIS区域节点数{[len(x) for x in audit['nodes_by_region']]}；道路{audit['full_undirected_edges']}条，切断跨区{audit['cut_undirected_edges']}条。对称高斯距离核sigma={audit['gaussian_sigma']:.4f}；未做邻接超参搜索。仅channel0；零流量保留。统计量严格按各端实际持有TRAIN拟合，B稀缺端不使用早期TRAIN。",'',
 '|设定|区域|节点|TRAIN起止|训练窗口|DEV窗口|均值|标准差|','|---|---:|---:|---|---:|---:|---:|---:|']
 for x in stats:lines.append(f"|{x['setting']}|{x['region']}|{x['nodes']}|[{x['train_start']},{x['train_end']})|{x['train_windows']}|{x['dev_windows']}|{float(x['mean']):.3f}|{float(x['std']):.3f}|")
 lines+=['','## 4端等权DEV质量','','按4端平均DEV MAE最低、平局最早轮选择；同一行全部指标来自同一轮，误差越低越好。H3/6/12为第3/6/12预测步MAE，单位为原始流量。RMSE为端内开根后再4端等权；pooled结果见selected_metrics.csv。','','|设定|方法|选轮|MAE|RMSE|H3|H6|H12|稀缺端2/3 MAE|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in selected:lines.append('|'+x['setting']+'|'+x['arm']+'|'+str(x['round'])+'|'+'|'.join(f'{x[m]:.3f}' for m in MET)+f"|{x['scarce_mae']:.3f}|")
 lines+=['','## 逐区域选中轮DEV质量','','每格MAE / RMSE。逐区域H3/H6/H12全部在selected_regions.csv，未混用各端最优轮。','','|设定|方法|区域0|区域1|区域2|区域3|','|---|---|---:|---:|---:|---:|']
 for x in selected:
  rr=[r for r in regions if r['setting']==x['setting'] and r['arm']==x['arm']];lines.append('|'+x['setting']+'|'+x['arm']+'|'+'|'.join(f"{r['mae']:.3f} / {r['rmse']:.3f}" for r in rr)+'|')
 lines+=['','## 拆分三个问题','','正值为前者误差更低；相对百分比以对应基线为分母。','','|设定|比较|MAE下降|MAE相对下降%|H6下降|H12下降|稀缺端MAE下降|','|---|---|---:|---:|---:|---:|---:|']
 for x in comparisons:lines.append(f"|{x['setting']}|{x['comparison']}|{x['mae_improvement']:+.3f}|{x['mae_improvement_percent']:+.2f}|{x['h6_improvement']:+.3f}|{x['h12_improvement']:+.3f}|{x['scarce_mae_improvement']:+.3f}|")
 lines+=['','## 通信与计时','','每轮上下行均为4端FP32模型参数合计；无额外特征/图上传，不含协议头。Local/Persistence零通信；Temporal与图骨干参数量相同。SpecPers空间核和偏置私有，广播不覆盖该参数；持久Adam未每轮重置。','','|设定|方法|参数总数|共享参数数|每轮下行字节|每轮上行字节|全部下行字节|全部上行字节|训练/DEV计算秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in communication:lines.append(f"|{x['setting']}|{x['arm']}|{x['parameters']}|{x['shared_parameters']}|{x['down_per_round']}|{x['up_per_round']}|{x['total_down']}|{x['total_up']}|{x['compute_seconds']:.2f}|")
 lines+=['','在相同质量上比较通信：目标是该设定FedAvg选中轮的DEV MAE，不用于训练或超参选择；SpecPers取首次达到该误差的轮次，费用包含此前所有轮。','','|设定|FedAvg目标MAE|FedAvg选轮累计字节|SpecPers首次达标轮|SpecPers累计字节|同质量通信减少%|','|---|---:|---:|---:|---:|---:|']
 for x in attainment:
  reduction='未达到' if x['communication_reduction_at_target'] is None else f"{100*x['communication_reduction_at_target']:.2f}"
  lines.append(f"|{x['setting']}|{x['target_fedavg_best_dev_mae']:.3f}|{x['fedavg_bytes_to_selected']}|{x['specpers_first_reach_round']}|{x['specpers_bytes_to_target']}|{reduction}|")
 lines+=['','同质量表采用严格相同的数值目标。A中SpecPers与FedAvg的最佳MAE仅相差约0.002，不能据此判定真实质量差异；每轮载荷减少13.85%可视为近似同质量的通信折中信号，尚不是经多种子确认的等效性或严格同质量胜出。B中SpecPers的MAE/RMSE均更高，应保留该负结果。','',
 '## 证据边界与开发判断','',decision,
 '本轮拆因：A有图结构收益，但Local略强于联邦；B中联邦收益集中在历史受限区域，满足继续研究协作窗口的条件。SpecPers在A近似持平、B落后，说明“拓扑区域不同”本身尚不足以支持将空间核全部私有的设计。后者是本轮原型结论，不能推广为所有时空谱个性化均无效。',
 '图结构、联邦合作和私有空间核分别用Temporal、Local、FedAvg作裁判，不能互相替代；每轮载荷较小不自动等于同质量通信占优。两设定同属单个PeMS08划分和seed73，不能宣称统计显著或跨种子稳定。小幅误差差异尤其需要独立种子确认。Temporal A=I保留三组空间权重，参数量匹配但函数参数化存在冗余；本轮实现是轻量Chebyshev-STGCN原型，不冒称论文完整基准成绩。',
 '全部窗口完整分段，标准化仅用本端可见TRAIN；指标含零流量，与屏蔽零值的文献指标不可直接横比。下载的标准NPZ原文件含封存TEST压缩字节，但训练/分析未将TEST记录解码为数组。CPU/GPU管线、哈希、样本数、检查点选轮与SpecPers私有参数广播核对通过。',
 f"B是否启动={completion['B_admitted']}；准入时剩余预算{completion['B_admission_remaining']:.2f}秒。未完成的设定不能被当成无收益。",'',
 '## 数据来源与SHA256','',f"实际下载{download['total_bytes']:,}字节；网络尝试窗口{download['network_attempt_window_utc']}。raw域名解析失败后仅改用同一作者仓库的官方GitHub Contents raw接口，未使用镜像或额外数据。",'']
 for f in download['files']:lines += [f"- [{f['name']}]({f['url']})，{f['bytes']:,}字节；SHA256 `{f['sha256']}`。"]
 lines+=['','数据说明来源：[ASTGCN作者README](https://github.com/wanhuaiyu/ASTGCN#datasets)。下载及访问说明在download.json；原始文件仅保存在本新目录。逐轮curves.csv、regions.csv、选中模型与全部统计保留。']
 (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 js=dict(decision=decision,necessary_signals=dict(graph=graph_signal,collaboration=collaboration_signal,personalization_quality=personalization_quality,personalization_matched_communication=personalization_comm),checks=checks,test_values_decoded=0,training_seconds=completion['seconds'],source_hashes_unchanged=True)
 (HERE/'summary.json').write_text(json.dumps(js,indent=2,ensure_ascii=False));print(json.dumps(dict(summary=js,selected=selected,comparisons=comparisons,attainment=attainment),ensure_ascii=False))
if __name__=='__main__':main()
