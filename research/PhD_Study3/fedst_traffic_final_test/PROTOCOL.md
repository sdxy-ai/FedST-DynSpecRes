# 冻结模型的一次性最终TEST评估

2026-11-25，TEST解封前锁定。单RTX3060Ti，累计运行硬上限900秒；独立OS进程GNU timeout/SIGKILL控制，包含清点、DEV核验、TEST、门控与报告。只写本目录；所有历史目录只读，禁止网络、下载、训练、微调、重选轮、调参或依据TEST增删方法。历史原始文件、模型、结果、分区、统计及源码记录SHA256，结束后核对。

阶段0：清点下表全部实际冻结检查点，把真实路径、SHA256、既定选轮及历史FP32 DEV MAE写入本协议和checkpoint_manifest.json，然后锁定评估集合。v2原RESULTS.md明确seed73只读引用v1，因此v2的FedAvg/SpecRes seed73沿用v1对应原文件，显式保留来源关系；不伪造v2/seed73目录。v1 Local/Temporal历史FP32参考采用v3固定原轮复评结果。核心集合为PeMS04/08的FedAvg三种子（v2队列，73沿v1）、SpecRes/DynSpecRes三种子（v3及v4_full），以及PeMS03/07的v5四臂。任一核心缺失立即停止、不解码TEST；仅早期或消融缺失则如实标记。任何已锁定可用检查点的DEV复现不通过（8端等权MAE误差>1e-3）亦停止解封，不放宽误差。

阶段0只读取各NPZ data.npy至floor(.8*T)的字节前缀；TEST数值解码量必须为0。不调用历史prepare（防止写回历史），直接复用各历史membership、adjacency、sensor_ids、TRAIN mean/std及既定选中轮。只做eval+torch.no_grad纯FP32前向，关闭TF32和autocast、cudnn.benchmark=False，批大小512，复用原STGCN、Dual、Dyn定义及FP32指标实现。每端和每检查点结果立即落盘。协议与清单在DEV核验前哈希锁定；所有DEV通过并写出stage0_audit.json后，才允许写test_unsealed.json并读取TEST。已有解封标记时拒绝重新执行。

阶段1：每城仅一次读取后20% TEST数值[ floor(.8*T), T )；ZIP可跳过前缀但不把前缀转换为TEST数组。窗口24步（12→12）完整落在该TEST片段，不借用DEV输入。标准化只用保存的本地TRAIN mean/std，绝不重新拟合。原图和本地节点顺序不变，推理固定所有8端的冻结私有/共享状态；不聚合、不更新参数。Persistence用输入最后一步重复12次。所有指标还原原流量单位，MAE/RMSE/H3/H6/H12先逐端计算，再8端等权平均；富/稀各4端、城市各4端等权。RMSE为客户端RMSE的均值，不与池化RMSE混用。

Dyn三种子04/08、Dyn seed73 03/07及Cycle激活ID0/1/4/5的TEST门控随同一次FP32预测收集。每端高低流量阈值从对应历史gate_diagnostics.csv的TRAIN q25/q75精确复用，不用TEST分位数。两层三阶记录高低均值差、绝对差、门控标准差和有效窗口数；差与标准差均>1e-6仅记数值响应，不称统计显著性。Cycle回退端无门控模块、0门控参数与0门控计算。

预定表：表1三种子FedAvg/SpecRes/Dyn，均值±样本标准差(ddof=1)、逐种子配对差与胜率；表2 seed73全部强基线及私有参数/8端每轮上行FP32字节；表3新城市对四父臂+Cycle+Persistence；表4同v2队列SpecRes与DualRes seed74/75；表5同一冻结模型比较的DEV/TEST九指标方向一致性及TEST门控。表1、2的SpecRes/Dyn来源固定v3+v4_full，表4固定v2两臂，不因TEST换版本。Local私有参数按完整本地模型计，其他个性化方法按不上传部分计，Ditto为完整私有模型。结果可正可负，3个优化种子不是独立城市重复；本评估不能支持零样本城市迁移、统计显著性或基于TEST再择方法。

输出checkpoint_manifest.json、provenance.json、stage0逐端DEV CSV、逐端TEST CSV、全部冻结检查点汇总、表1–5及门控CSV、RESULTS.md。超时或审计失败保存已完成结果并明确不完整，禁止填补缺失或自动重跑。以下清单由只读清点程序在任何模型推理前补全，随后锁定。


## 已锁定的真实检查点清单

|ID|原路径（仓库根相对）|SHA256|固定选轮|历史FP32 DEV MAE|核心|
|---|---|---|---:|---:|---|
|v1_local_73|research/PhD_Study3/fedst_traffic_v1/local_selected.pt|f6be78f572394000bf878914a1d001fa70f213169d59aff5e07fc279ad952805|44|25.728721857|False|
|v1_temporal_73|research/PhD_Study3/fedst_traffic_v1/temporal_selected.pt|465fa562587b15bd10c26adf63e36ea78728316fb39cb5f07a60715c03a74b81|50|24.724457741|False|
|v1_fedprox_73|research/PhD_Study3/fedst_traffic_v1/fedprox_selected.pt|6ace0f72b033468a53674153f7fe095702f026707151aaa3dbda4002ae14be05|50|25.992255449|False|
|v1_fedavg_73|research/PhD_Study3/fedst_traffic_v1/fedavg_selected.pt|78947a8a866d7b7088980ca8c21fe1dfc26b24c2e33865ee40b77b51ade2e998|47|23.821424484|True|
|v2_specres_73|research/PhD_Study3/fedst_traffic_v1/specres_selected.pt|84c70be00078afcf7f988069a296869f89c759b5d89950e0f1a9516b86101780|50|23.626445532|False|
|v2_fedavg_74|research/PhD_Study3/fedst_traffic_v2/seed74/fedavg_selected.pt|e5083aec9c3adb5e0cefbe13f94cd9a6df66b135ea62e9b3b09b609cab08688a|50|23.613455057|True|
|v2_specres_74|research/PhD_Study3/fedst_traffic_v2/seed74/specres_selected.pt|d1b2a06c0e608eec7ef7eefe8da77ee2f56ac51d9c57c9eb760ab7a20e38f372|50|23.414441109|False|
|v2_dualres_74|research/PhD_Study3/fedst_traffic_v2/seed74/dualres_selected.pt|2e6a97d1d564f5b5cffb2b3002ca391b71b644ecfc9add027d2e881e33911ca4|49|23.898286104|False|
|v2_fedavg_75|research/PhD_Study3/fedst_traffic_v2/seed75/fedavg_selected.pt|3f79b90eadbba46b4d145aa7ca02d944bda799501d8d63a67b366861d28064ff|50|23.666529179|True|
|v2_specres_75|research/PhD_Study3/fedst_traffic_v2/seed75/specres_selected.pt|97554a2d2f49913e722eccb62b2d07961c28a49d6b785f047c69ec2c7d23ce70|50|23.393079758|False|
|v2_dualres_75|research/PhD_Study3/fedst_traffic_v2/seed75/dualres_selected.pt|5f4a7de8e58c961be3c4a421d4fa3f9c6f879fa0ea569b79dae421bb2b5c450f|49|23.436966419|False|
|v3_fedrep_73|research/PhD_Study3/fedst_traffic_v3/fedrep_selected.pt|79697b00cde154e8aa576eabd78b23ff21e4c9970bbe7fd216643175c5d2a5f4|41|26.649576902|False|
|v3_ditto_73|research/PhD_Study3/fedst_traffic_v3/ditto_selected.pt|c28755aee9c9f6836e340f180f6996d268f3a65206a1df5be4c52246e39c1ecb|48|25.933866024|False|
|v3_specres_73|research/PhD_Study3/fedst_traffic_v3/specres_selected.pt|1ea60ad9e9b852880cb134fb16fbe751075af544b0c7615fff9dc3c91a0b6018|50|23.676915407|True|
|v3_dynspec_73|research/PhD_Study3/fedst_traffic_v3/dynspec_selected.pt|29e708a79e0c1639c6b955272015b581bf535306bf0e479570d47dab2467827f|48|23.497384071|True|
|v4_specres_74|research/PhD_Study3/fedst_traffic_v4_full/seed74/specres_selected.pt|e2ab44826e3d947a2407dca5b0931f48bd7197c398dd9790319960f271087f03|49|23.471776485|True|
|v4_dynspec_74|research/PhD_Study3/fedst_traffic_v4_full/seed74/dynspec_selected.pt|e5a0f7c08138b1b5f62a401cf081b5cbe3b23d4fe9cce07d13d2caf4ce529ba0|50|23.205275059|True|
|v4_specres_75|research/PhD_Study3/fedst_traffic_v4_full/seed75/specres_selected.pt|6c07d9f35f8189fddabd3eb93d788dde0136211d6997ff566b7843b1a628112d|49|23.635914087|True|
|v4_dynspec_75|research/PhD_Study3/fedst_traffic_v4_full/seed75/dynspec_selected.pt|59414f51a0cb1a8e24e2d0f0f9a46686ff120efa0c4c794be3d5319ee8738bcc|50|23.314249754|True|
|v5_local_73|research/PhD_Study3/fedst_traffic_v5_pems0307/local_selected.pt|af2f6fdf0ce0a8137f559d116a33a1ce78e2b9ee0592e9528e0e5d9bf2851296|50|25.469334841|True|
|v5_fedavg_73|research/PhD_Study3/fedst_traffic_v5_pems0307/fedavg_selected.pt|ee35655b58e2f2f5770c5b31aeebf92ad8c7b47249d718fb250380cac34878c8|46|24.371514082|True|
|v5_specres_73|research/PhD_Study3/fedst_traffic_v5_pems0307/specres_selected.pt|ada01ea7b9a7310b3d3bfe97c1410c2d955a38f24675af80b18bf014a9b1e8d9|50|24.191747427|True|
|v5_dynspec_73|research/PhD_Study3/fedst_traffic_v5_pems0307/dynspec_selected.pt|2be929120a3954a0b9773a2719075217bb7fa92715dd5812e0f74bffba2b867b|50|23.773906231|True|
|v6_cycle_73|research/PhD_Study3/fedst_traffic_v6_cycle_gate/cycle_selected.pt|5ea1320f69ba5e70eb1b9c37aab75c3657b9a23704d84fc809d98b02ca53b152|49|23.680313110|False|

核心缺失：[]；非核心缺失：[]。
