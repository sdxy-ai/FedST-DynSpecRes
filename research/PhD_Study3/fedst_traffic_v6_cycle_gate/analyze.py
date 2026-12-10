"""Preregistered single-city-pair DEV screen; no model inference here."""
import csv,json,math,pathlib
import numpy as np
import torch
import run
HERE=run.HERE;OLD=run.OLD
ARMS=['local','fedavg','specres','dynspec','cycle'];MET=['mae','rmse','h3','h6','h12','rich_mae','scarce_mae','pems03_mae','pems07_mae'];WIN_MET=['mae','rmse','h12','rich_mae','scarce_mae','pems03_mae','pems07_mae']
read=run.read_json;csv_read=run.read_csv;write=run.write_csv
def main():
 status=read(HERE/'completion.json');proof=read(HERE/'provenance.json');run.verify_provenance(proof)
 raw=read(HERE/'raw_summary.json');manifest=read(HERE/'run_manifest.json');q=torch.load(HERE/'latest_training.pt',map_location='cpu',weights_only=False);assert q['rounds']==raw['rounds']
 curves=csv_read(HERE/'curves.csv');clients=csv_read(HERE/'clients.csv');assert len(curves)==q['rounds'] and len(clients)==q['rounds']*8
 assert len(q['models'])==len(q['adam'])==8 and set(q['rng'])=={'python','numpy','torch','cuda'}
 stats=csv_read(OLD/'client_stats.csv');policy=manifest['policy'];assert [p['client'] for p in policy if p['gate_active']]==[0,1,4,5]
 for cid,(state,opt,p) in enumerate(zip(q['models'],q['adam'],policy)):
  gate=sum(v.numel() for k,v in state.items() if k.startswith('gates.'));assert p['gate_active']==(p['history_steps']>=2016) and gate==p['gate_parameters']==(198 if p['gate_active'] else 0)
  assert sum(v.numel() for k,v in state.items() if not k.startswith(('res_u.','res_v.','gates.')))==26636
  expected=q['rounds']*2*math.ceil(int(stats[cid]['train_windows'])/1024);assert opt['state'] and all(int(z['step'].item())==expected for z in opt['state'].values())
 assert all(int(r['up_bytes'])==int(r['down_bytes'])==852352 for r in curves)
 chosen=raw['selected'];assert chosen['round']==int(min(curves,key=lambda r:float(r['mae']))['round'])
 fp=read(HERE/'fp32_selected_check.json') if (HERE/'fp32_selected_check.json').exists() else None
 if fp:assert fp['selected_round']==chosen['round'] and fp['checkpoint_selection_unchanged'] and len(fp['clients'])==8 and fp['checkpoint_sha256']==run.sha(HERE/'cycle_selected.pt')
 baseline_raw=read(OLD/'raw_summary.json');baseline_fp=read(OLD/'fp32_selected_check.json');assert baseline_raw['rounds']==50
 selected=[]
 for arm in ARMS:
  scores=[('BF16',chosen if arm=='cycle' else baseline_raw['arms'][arm]['selected'])]
  if arm!='cycle' or fp:scores.append(('FP32',fp['metrics'] if arm=='cycle' else baseline_fp['arms'][arm]['metrics']))
  rnd=chosen['round'] if arm=='cycle' else baseline_raw['arms'][arm]['selected']['round']
  for precision,values in scores:selected.append(dict(precision=precision,arm=arm,selected_round=rnd,training_rounds=q['rounds'] if arm=='cycle' else 50,**{m:values[m] for m in MET}))
 write('aligned_metrics.csv',selected)
 reference_curves=csv_read(OLD/'curves.csv');trajectory=[];deltas=[]
 if q['rounds']==50:
  for arm in ['specres','dynspec']:
   diffs={m:[] for m in WIN_MET}
   for rnd in range(41,51):
    a=next(r for r in reference_curves if r['arm']==arm and int(r['round'])==rnd);b=next(r for r in curves if int(r['round'])==rnd);row=dict(baseline=arm,round=rnd)
    for m in WIN_MET:delta=float(a[m])-float(b[m]);diffs[m].append(delta);row[m+'_improvement']=delta
    deltas.append(row)
   trajectory.append(dict(baseline=arm,start_round=41,end_round=50,n=10,**{m+'_wins':sum(d>0 for d in values) for m,values in diffs.items()},**{m+'_mean_improvement':float(np.mean(values)) for m,values in diffs.items()}))
  old_wins=sum(float(next(r for r in reference_curves if r['arm']=='dynspec' and int(r['round'])==rnd)['pems07_mae'])<float(next(r for r in reference_curves if r['arm']=='specres' and int(r['round'])==rnd)['pems07_mae']) for rnd in range(41,51));assert old_wins==1
 write('last10_win_rates.csv',trajectory);write('last10_paired_differences.csv',deltas)
 gate_rows=csv_read(HERE/'gate_diagnostics.csv') if (HERE/'gate_diagnostics.csv').exists() else []
 if not gate_rows and (HERE/'gate_clients_partial.json').exists():
  fingerprint=run.sha(HERE/'cycle_selected.pt');cache=read(HERE/'gate_clients_partial.json')
  gate_rows=[{k:str(v) if v is not None else '' for k,v in r.items()} for key,rows in cache.items() if key.startswith(fingerprint+':') for r in rows]
  write('gate_diagnostics_partial.csv',gate_rows)
 gate_clients=sorted({int(r['client']) for r in gate_rows});gate_summary=[]
 for cid in gate_clients:
  assert policy[cid]['gate_active']
  for precision in ['BF16','FP32']:
   rr=[r for r in gate_rows if int(r['client'])==cid and r['precision']==precision];assert len(rr)==6;valid=[r for r in rr if r['high_minus_low']!='']
   responsive=[r for r in valid if abs(float(r['high_minus_low']))>1e-6 and float(r['gate_std'])>1e-6]
   gate_summary.append(dict(client=cid,city=policy[cid]['city'],precision=precision,mean_abs_high_low=float(np.mean([abs(float(r['high_minus_low'])) for r in valid])),valid_components=len(valid),responsive_components=len(responsive),responsive_block_orders=','.join(f"b{r['block']}:k{r['order']}" for r in responsive)))
 gate_complete=len(gate_rows)==48 and gate_clients==[0,1,4,5];write('gate_summary.csv',gate_summary)
 complete=bool(status['complete'] and q['rounds']==50 and fp and gate_complete)
 cycle=fp['metrics'] if fp else None;spec=baseline_fp['arms']['specres']['metrics'];dyn=baseline_fp['arms']['dynspec']['metrics'];local=baseline_fp['arms']['local']['metrics']
 gates={};rich_clear=False;precision_scale=None
 if complete:
  stability=next(r for r in trajectory if r['baseline']=='specres')['pems07_mae_wins']
  gates=dict(total_better_than_spec=cycle['mae']<spec['mae'],total_at_most_23_82=cycle['mae']<=23.82,scarce_better_than_dyn=cycle['scarce_mae']<dyn['scarce_mae'],scarce_at_most_24_75=cycle['scarce_mae']<=24.75,rich_better_than_spec=cycle['rich_mae']<spec['rich_mae'],rich_better_than_local=cycle['rich_mae']<local['rich_mae'],pems07_win_rate_better_than_1_of_10=stability>1)
  precision_scale=max(abs(chosen['rich_mae']-cycle['rich_mae']),abs(baseline_raw['arms']['specres']['selected']['rich_mae']-spec['rich_mae']),abs(baseline_raw['arms']['local']['selected']['rich_mae']-local['rich_mae']))
  rich_clear=min(spec['rich_mae']-cycle['rich_mae'],local['rich_mae']-cycle['rich_mae'])>precision_scale and chosen['rich_mae']<baseline_raw['arms']['specres']['selected']['rich_mae'] and chosen['rich_mae']<baseline_raw['arms']['local']['selected']['rich_mae']
 if not complete:decision='未决：运行或诊断未完整完成，不能判定通过。'
 elif not all(gates.values()):decision='不通过本城市对、seed73的DEV筛查：至少一个预注册必要门未满足。'
 elif not rich_clear:decision='未决：数值门满足，但富区优势接近复评分数值差或精度方向不一致，不能称明确优势。'
 else:decision='通过本城市对、seed73的DEV筛查；不等同于TEST有效、多种子稳健或周周期机制的因果证明。'
 communication=[]
 for arm in ARMS:
  old=raw if arm=='cycle' else baseline_raw['arms'][arm];up=0 if arm=='local' else 852352
  communication.append(dict(arm=arm,private_parameters_per_client='active710/inactive512' if arm=='cycle' else {'specres':512,'dynspec':710}.get(arm,0),up_per_round=up,down_per_round=up,total_up=old['total_up_bytes'],total_down=old['total_down_bytes'],train_and_dev_seconds=old['compute_seconds']))
 write('communication.csv',communication)
 render(status,proof,raw,selected,trajectory,gate_summary,policy,communication,gates,rich_clear,precision_scale,complete,decision)
 summary=dict(arm='CycleDynSpecRes',complete=complete,rounds=q['rounds'],selected_round=chosen['round'],fp32_complete=bool(fp),gate_complete=gate_complete,active_clients=[0,1,4,5],gate_diagnosed_clients=gate_clients,inactive_clients=[2,3,6,7],test_values_decoded=0,historical_files_unchanged=True,total_seconds=status['total_seconds'],budget_seconds=run.LIMIT,budget_compliant=status['budget_compliant'],numeric_gates=gates,rich_advantage_clear=rich_clear,rich_precision_scale=precision_scale,screen_pass=complete and bool(gates) and all(gates.values()) and rich_clear,decision=decision)
 run.atomic('summary.json',summary);print(json.dumps(summary,ensure_ascii=False))

def render(status,proof,raw,selected,trajectory,gate_summary,policy,communication,gates,rich_clear,precision_scale,complete,decision):
 lines=['# CycleDynSpecRes：PeMS03 + PeMS07 开发验证','',decision,'',
  f"仅一条新臂，seed=73；完成 {raw['rounds']}/50 轮，选中第 {raw['selected']['round']} 轮。累计进程运行与收尾报告用时 [[TOTAL_RUNTIME]] 秒，实验规定累计硬上限{run.LIMIT:,}秒，包含前阶段1,196.0182秒。独立 GNU timeout/SIGKILL 控制工作进程；每轮原子保存模型、Adam及Python/NumPy/CPU/CUDA随机状态。",
  '', '全部指标仅来自DEV。仅解码至各城 floor(0.8*T) 的NPZ字节前缀，`test_values_decoded == 0`。原始五文件、分区、v5结果及依赖源码启动前和结束后SHA256一致；无联网、无下载、无历史目录写入。',
  '', '## 固定检查点对齐','', 'MAE/RMSE均为原始流量单位、8端等权；H3/H6/H12分别为15/30/60分钟MAE。BF16按8端DEV MAE最低、平局最早选轮，FP32只复评固定轮，不重新择模。v5四臂均50轮；本轮若不足50轮，其结果只供中期诊断。','',
  '|精度|方法|完成轮数|选中轮|MAE|RMSE|H3|H6|H12|富区|稀缺区|PeMS03|PeMS07|',
  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 names={'local':'Local','fedavg':'FedAvg','specres':'SpecRes','dynspec':'DynSpecRes','cycle':'CycleDynSpecRes'}
 for precision in ['BF16','FP32']:
  for r in selected:
   if r['precision']==precision:lines.append('|'+ '|'.join([precision,names[r['arm']],str(r['training_rounds']),str(r['selected_round'])]+[f'{r[m]:.4f}' for m in MET])+'|')
 if (HERE/'selection_verification.json').exists():
  selection=read(HERE/'selection_verification.json')
  lines+=['',f"最终选中第{selection['selected_round']}轮（比较1–{selection['selection_over_rounds']}轮）。复用同一SHA256检查点的FP32客户端：{selection['reused_fp32_clients']}；本次计算客户端：{selection['new_fp32_clients']}。选中模型文件逐项核验并原样保留：{selection['reused_identical_selected_file']}。未将其他检查点缓存混入评分。"]
 lines+=['','## 预注册判据','']
 if not complete:
  lines+=['运行或逐端诊断未完整完成，不进行通过判定；中期指标不能替代统一50轮结果。']
 else:
  c=next(r for r in selected if r['arm']=='cycle' and r['precision']=='FP32');refs={r['arm']:r for r in selected if r['precision']=='FP32'}
  labels={'total_better_than_spec':'总MAE低于SpecRes（24.1917）','total_at_most_23_82':'总MAE ≤ 23.82','scarce_better_than_dyn':'稀缺区MAE低于DynSpecRes（25.5470）','scarce_at_most_24_75':'稀缺区MAE ≤ 24.75','rich_better_than_spec':'富区MAE低于SpecRes（23.8108）','rich_better_than_local':'富区MAE低于Local（23.4190）','pems07_win_rate_better_than_1_of_10':'PeMS07末10轮对SpecRes胜场 > 1/10'}
  lines+=['|必要门|结果|','|---|---|']+[f"|{labels[k]}|{'满足' if val else '未满足'}|" for k,val in gates.items()]
  lines+=['',f"富区相对SpecRes改善 {refs['specres']['rich_mae']-c['rich_mae']:.4f}、相对Local改善 {refs['local']['rich_mae']-c['rich_mae']:.4f}；BF16/FP32富区最大复评分差 {precision_scale:.4f}。富区优势是否清楚且双精度同向：{rich_clear}。",f"稀缺区相对DynSpecRes改善 {refs['dynspec']['scarce_mae']-c['scarce_mae']:.4f}，相对SpecRes改善 {refs['specres']['scarce_mae']-c['scarce_mae']:.4f}（正数更好）。"]
  lines+=['',f"富区相对误差降幅：对SpecRes为{(1-c['rich_mae']/refs['specres']['rich_mae'])*100:.2f}%，对Local为{(1-c['rich_mae']/refs['local']['rich_mae'])*100:.2f}%。"]
  failed=[labels[k] for k,value in gates.items() if not value]
  if failed:lines+=['','未满足的必要门：'+'；'.join(failed)+'。其他指标改善不能替代这些预注册必要条件，不事后放宽阈值。']
 lines+=['','## 共同末10轮（41–50）','', '同轮指标来自BF16 DEV；胜场按Cycle误差严格更低计，平局不计胜。PeMS07的预注册稳定性参照始终是SpecRes，v5 DynSpecRes对SpecRes为1/10，不更换比较基准。','']
 if trajectory:
  lines+=['|对照|总MAE|RMSE|H12|富区|稀缺区|PeMS03|PeMS07|','|---|---:|---:|---:|---:|---:|---:|---:|']
  for r in trajectory:lines.append('|'+ '|'.join([names[r['baseline']]]+[f"{r[m+'_wins']}/10" for m in WIN_MET])+'|')
  lines+=['','同轮平均改善（对照减Cycle，正数更好）：','', '|对照|总MAE|RMSE|H12|富区|稀缺区|PeMS03|PeMS07|','|---|---:|---:|---:|---:|---:|---:|---:|']
  for r in trajectory:lines.append('|'+ '|'.join([names[r['baseline']]]+[f"{r[m+'_mean_improvement']:.4f}" for m in WIN_MET])+'|')
 else:lines+=['未完成50轮，41–50轮统一胜率不适用。']
 lines+=['','## 门控与回退','', '周周期阈值固定2016步，仅依据各端实际可见TRAIN长度。富区激活动态门控；864步冷启动区实例化原静态SpecRes类，没有gates模块、门控参数、动态forward或门控正则计算。','',
 '|客户端|城市|TRAIN步数|gate_active|私有参数|门控参数|门控计算|', '|---:|---|---:|---|---:|---:|---|']
 for p in policy:lines.append('|'+ '|'.join(str(p[k]) for k in ['client','city','history_steps','gate_active','private_parameters','gate_parameters','gate_computation'])+'|')
 lines+=['','高低流量阈值沿用v5，仅由各端自身TRAIN历史q25/q75确定；诊断使用固定选中轮的DEV。下表绝对差在两空间块×三阶上平均；响应阶数仅作数值诊断（高低差和门控标准差均 > 1e-6），不等于统计显著性。逐层逐阶数值见 `gate_diagnostics.csv`。','', '|客户端|精度|高低流量门控平均绝对差|响应分量/6|','|---:|---|---:|---:|']
 for r in gate_summary:lines.append(f"|{r['client']}|{r['precision']}|{r['mean_abs_high_low']:.6f}|{r['responsive_components']}/6 ({r['responsive_block_orders']})|")
 for p in policy:
  if not p['gate_active']:lines.append(f"|{p['client']}|BF16 / FP32|不适用：gate_active=False，分支不存在|不适用|")
 lines+=['','## 通信与计算','', '按实际传输FP32参数计：26,636 × 4 × 8 = 852,352字节/轮/方向，双向合计1,704,704字节/轮；全部私有残差与门控不上传，无额外消息。Local没有联邦通信。','',
 '|方法|每端私有参数|每轮上行B|每轮下行B|累计上行B|累计下行B|训练+DEV秒|','|---|---|---:|---:|---:|---:|---:|']
 for r in communication:lines.append('|'+ '|'.join([names[r['arm']],str(r['private_parameters_per_client'])]+[str(r[k]) for k in ['up_per_round','down_per_round','total_up','total_down']]+[f"{r['train_and_dev_seconds']:.2f}"])+'|')
 seconds=raw['compute_seconds'];spec_s=next(r['train_and_dev_seconds'] for r in communication if r['arm']=='specres');dyn_s=next(r['train_and_dev_seconds'] for r in communication if r['arm']=='dynspec')
 if raw['rounds']==50:lines+=['',f"Cycle训练+DEV为{seconds:.2f}s；相对v5 SpecRes {spec_s:.2f}s的耗时变化为{(seconds/spec_s-1)*100:+.2f}%，相对v5 DynSpecRes {dyn_s:.2f}s为{(seconds/dyn_s-1)*100:+.2f}%。"]
 else:lines+=['','本轮训练轮数不完整，不将部分运行耗时与v5完整50轮解释为加速比。']
 if raw['rounds']==50 and seconds>=dyn_s:lines+=['','本次实测没有支持训练+DEV计算开销降低；冷启动端0门控参数/0门控计算只证明删除了该分支，不能代替端到端计时优势。历史计时与多次恢复存在运行条件差异，不能据此单独证明结构门控导致变慢。']
 lines+=['','上述是同单卡历史实测参考，并非同期配对计时。累计运行还包含校验、加载、预热、断点、FP32及门控诊断。第20轮中断后只在本新目录增加CUDA未用缓存清理并恢复；原代码、协议与断点保存在 `runtime_phase1/`。迁移仅修改源指纹元数据，模型、Adam、全部随机状态及历史逐项一致，详见 `operational_resume.json`。当时软诊断预留90秒改60秒、硬上限1200秒未变；本次经用户明确授权提高累计上限至1800秒。不得将硬件缓存波动解释为方法计算优势。',
  '', '1800秒续跑从第40轮恢复，8模型、8个Adam与四类随机状态逐项核验见 `resume_verification.json`。1200秒阶段原始资产保存在 `phase_1200_snapshot/`；预算扩展和指纹迁移见 `continuation_approved.json`，科学字段未修改。固定选中轮与FP32缓存复用核验见 `selection_verification.json`。',
  '', '## 只读指纹与结论边界','', '|v5文件|SHA256|','|---|---|']
 for suffix in ['RESULTS.md','fp32_selected_check.json']:
  key=str((OLD/suffix).relative_to(run.ROOT));lines.append(f'|{suffix}|`{proof["historical_sha256"][key]}`|')
 lines+=['','完整原始五文件、分区、统计和依赖指纹及来源见 `provenance.json`；RESULTS.md指纹为运行前快照，FP32等文件另与v5已保存的冻结指纹核对。',
  '', '本轮只检查一个城市对、一个开发种子，不包含TEST、跨种子显著性或未见城市零样本迁移。2016步门控与历史量/冷启动状态同时变化，本实验不能单独证明“完整周周期”本身的因果作用。通过所有门也仅表示通过本城市对DEV筛查；任一必要门未满足则不通过，完成度不足则未决。','',decision,'']
 (HERE/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':main()
