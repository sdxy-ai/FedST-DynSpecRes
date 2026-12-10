"""Describe budget-limited assets only; never train, infer, or unseal TEST."""
import time,sys,math
import run
P=run.HERE
def main():
 started=time.perf_counter();status=run.read(P/'completion.json')
 if status['complete']:return
 import torch
 torch.set_num_threads(2)
 proof=run.read(P/'provenance.json');run.verify(proof);configs=run.rows(P/'configuration.csv');records=run.read(P/'new_checkpoints.json')['records'];out=[];norm_check=None;states={}
 for c in configs:
  arm=c['arm'];folder=P/arm;path=folder/'latest_training.pt';r=next((r for r in records if r['arm']==arm),None);ck=torch.load(path,map_location='cpu',weights_only=False) if path.exists() else None
  if ck:
   assert len(ck['models'])==len(ck['adam'])==8 and set(ck['rng'])=={'python','numpy','cpu','cuda'}
   assert all(torch.isfinite(t).all() for s in ck['models'] for t in s.values());assert ck['source_sha256'] in [proof['new_source_sha256'],proof['source_amendment']['original_source_sha256']] or all(ck['source_sha256'][k]==v for k,v in proof['new_source_sha256'].items() if k in ck['source_sha256'])
   states[arm]=dict(round=ck['round'],models=8,adam=8,rng=list(ck['rng']),latest_path=str(path.relative_to(run.ROOT)),latest_sha256=run.sha(path),train_dev_test_values_decoded=ck['test_values_decoded'])
   if arm=='fedbn':
    assert not any(k.startswith('norms.') for k in ck['server']);vectors=[torch.cat([z.flatten() for k,z in s.items() if k.startswith('norms.')]) for s in ck['models']];norm_check=dict(parameters_per_client=len(vectors[0]),mean_distance_from_client0=sum(float((v-vectors[0]).norm()) for v in vectors[1:])/7,server_has_layernorm=False,round=ck['round']);assert norm_check['parameters_per_client']==352 and norm_check['mean_distance_from_client0']>0
  out.append(dict(arm=arm,completed_rounds=ck['round'] if ck else 0,target_rounds=50,selected_round=r['selected_round'] if r else '',fp32_dev_mae=r['expected_dev']['mae'] if r else '',fp32_dev_complete=bool(r),selected_checkpoint=r['path'] if r else '',selected_sha256=r['sha256'] if r else '',latest_checkpoint=str(path.relative_to(run.ROOT)) if ck else '',**{k:c[k] for k in ['shared_parameters','private_parameters','private_fraction','up_bytes_per_round','down_bytes_per_round']},train_dev_seconds=sum(z['train_dev_seconds'] for z in ck['history']) if ck else 0))
 assert not (P/'test_unsealed.json').exists() and not (P/'test_data_audit.json').exists() and not (P/'statistics.csv').exists()
 run.write('training_status.csv',out);run.js('resume_state.json',dict(status='HOLD',states=states,remaining_rounds={r['arm']:50-r['completed_rounds'] for r in out},fedbn_private_layernorm_diagnostic=norm_check,test_values_decoded=0,test_unsealed=False))
 lines=['# v8：宽主干稳健性实验（预算截止，HOLD）','',
 '四臂尚未全部完成50轮，因此严格保持TEST封存。没有本轮TEST指标、DM、Bootstrap或Holm结果，不能判断宽主干下FedBN或动态谱残差的优劣。','',
 f"独立OS GNU timeout/SIGKILL硬截止1800秒；之前运行及失败启动均计入累计预算。主进程累计{status['total_seconds']:.2f}秒。",'',
 '|臂|完整轮数/50|固定选轮|FP32 DEV MAE|共享参数|私有参数/端|8端上行B/轮|训练+DEV秒|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in out:
  mae=f"{r['fp32_dev_mae']:.4f}" if r['fp32_dev_complete'] else '未复评'
  lines.append(f"|{r['arm']}|{r['completed_rounds']}/50|{r['selected_round']}|{mae}|{r['shared_parameters']}|{r['private_parameters']}|{r['up_bytes_per_round']}|{r['train_dev_seconds']:.2f}|")
 lines += ['',
 '所有数字为TRAIN/DEV阶段结果。未完成臂即使断点中保留阶段最佳状态，也不作为完成50轮的冻结检查点，不提前解封TEST。私有比例与上下行原始计数见configuration.csv / training_status.csv。','',
 '191852参数主干约为原26636参数的7.203倍，隐藏88，每个时空块的真实LayerNorm只归一化通道。FedBN私有352参数，上行较FedAvg少11264字节/轮；Spec/Dyn私有1408/1942参数，上行与FedAvg一致。logical batch1024、microbatch512，峰值分配显存2748029440字节。','',
 f"FedBN最终检查：私有LN维度{norm_check['parameters_per_client']}；7端相对客户端0的平均LN向量距离{norm_check['mean_distance_from_client0']:.6f}，服务端不包含LN参数。该臂真实非退化，但尚不能据DEV比较替代TEST结论。",'',
 '## 资产与恢复','',
 '- PROTOCOL.md：训练前固定协议与60项统计计划；原v7统计实现仅替换比较集合和城市集合。',
 '- 各臂/latest_training.pt：逐轮原子模型、持久Adam、服务器、最佳状态及全部随机状态；精确轮数和SHA256见resume_state.json。',
 '- 已完成臂/selected.pt与fp32_selected_check.json：DEV固定选轮及FP32结果；路径/哈希见new_checkpoints.json。',
 '- phase0/：FedAvg完成后汇总重复键错误的原始代码、日志、指纹和完成状态。该错误已修复，FedAvg未重训，模型/超参未改。原阶段未持久化逐窗MAE精确核验差，仅原运行assert<=1e-3可追溯，恢复记录明确记None而不捏造0。',
 '- provenance.json：读取的历史文件SHA256、源码修复记录；全部历史文件指纹复核一致。','',
 '## 明确结论','',
 'HOLD，原因是30分钟内计算量不足，不是方法成功或失败。剩余轮数保留在resume_state.json。本轮未生成四臂TEST对照表、规模TEST比较、60项显著性检验或TEST门控诊断；这些任务仍待完整训练闸门通过后执行。没有用缩短epoch、调超参或提前TEST替代要求。','']
 elapsed=time.perf_counter()-started;status['status_reporting_seconds']=elapsed;status['cumulative_execution_seconds_including_status']=status['total_seconds']+elapsed;assert status['cumulative_execution_seconds_including_status']<1800;run.js('completion.json',status)
 lines.insert(6,f"只读状态核验另耗{elapsed:.2f}秒；计入后累计{status['cumulative_execution_seconds_including_status']:.2f}秒，低于1800秒。")
 lines.insert(7,'')
 (P/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');run.js('verification.json',dict(status='HOLD',asset_verification_passed=True,historical_files_unchanged=True,test_values_decoded=0,test_unsealed=False,latest_states_verified=states,fedbn_non_degenerate=norm_check,remaining_rounds={r['arm']:50-r['completed_rounds'] for r in out},post_status_seconds=elapsed))
 print('STATUS_REPORT',status['cumulative_execution_seconds_including_status'],{r['arm']:r['completed_rounds'] for r in out},flush=True)
if __name__=='__main__':main()
