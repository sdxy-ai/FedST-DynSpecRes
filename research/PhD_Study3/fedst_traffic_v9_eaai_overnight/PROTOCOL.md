# v9 EAAI overnight: P2 → P1 → P3 → P4

2026-11-25，所有新训练及新TEST推理前固定。仅写本目录。v1–v8、paper3_assets及其他历史目录只读，无联网/下载/安装。启动、阶段结束和全部退出时校验所有引用文件SHA256；verification.json保存前后指纹。v8 seed73四臂selected.pt、TEST指标、逐窗误差和门控只读复用，绝不重训/重选轮/重新TEST推理。

## 预算、隔离与恢复

独立OS GNU timeout/SIGKILL累计硬截止23400秒；监督进程和各Stage子进程均由独立OS截止控制，保留末尾报告/指纹时间。仅运行一个Stage子进程；每阶段独立Python/CUDA进程，依次A/B/C/D，完成阶段立即落盘。budget_ledger.json累计有效运行时间，恢复不归零；同目录flock防并发启动。监督器心跳、进程PID、完整日志和resume_state.json可供后台监控。

各Stage训练/DEV阶段只读取官方NPZ前缀到floor(.8T)，stage内test_values_decoded=0；分阶段TEST计数与全程累计计数分列，不把前阶段已解封伪装成全程未见TEST。单Stage全部新臂50轮、超参选择、selected SHA锁定和FP32 DEV复评分通过后，才写阶段stage0_audit/test_unsealed，读取本Stage TEST。已解封Stage的结果不改变后续阶段预注册设置。TEST已经在既有第三篇研究使用，属于事后补强，不声称研究者完全未见的确认集。

checkpoints/<arm_id>/latest_training.pt每轮原子覆盖，含8模型（共享/私有参数）、8个持久Adam、服务器、历史最优与曲线、Python/NumPy/CPU/CUDA RNG。Ditto另外保存8个完整私有模型及其Adam；FedALA另存逐元素私有聚合权重及SGD状态。完整轮结束后再提交曲线/进度。恢复从断点中的模型/Adam/RNG逐项精确回读验证；未完整提交的一轮从上一完整断点重做，已花时间仍记账。已有selected及通过DEV检查的完整臂不再训练。TEST逐客户端原子缓存指标、门控与有序误差，崩溃后复用已提交缓存，禁止对同一固定检查点已完成客户端重复推理。

## 数据与统一训练

只读复用v1的PeMS04/08和v5的PeMS03/07分区、TRAIN统计及正式原文件；PeMS03显式核验PEMS03.txt与冻结分区sensor_ids。两城各4端，端0/1及4/5富区，端2/3及6/7只有TRAIN最后864步。分区始终固定原seed73，开发种子只改变模型初始化/训练洗牌。

TRAIN[0,floor(.6T))、DEV[floor(.6T),floor(.8T))、TEST[floor(.8T),T)；12→12完整24步窗不跨分段；标准化严格沿用每端可见TRAIN均值/std，并数值复核。仅流量channel0。局部图与原对称归一化负邻接S完全一致，不重跑METIS。

原26.6K STGCN来自v1；Wide-STGCN-LN直接导入v8/model.py，H88、K3、两块、191852主干参数。Adam lr=.003、weight_decay=.0001，L1；新训练仍BF16，所有逐轮DEV与最终复评分均为真正FP32（autocast/TF32关闭）。每端每轮总2 local epochs、50轮、8端等权FP32 DEV MAE最低/平局最早选择本地训练后8端状态。所有新臂按seed配对主干初值；Spec/Dyn同端rank2 U/V初值相同。洗牌公式seed*1000000+19+round0*100003+client*1009+epoch*5000003，保持原实现的ep0/ep1配对。

逻辑batch最大1024；保留原epoch最后不足1024的余批，不丢弃/重复冷启动窗口。原小主干micro1024；04/08宽主干micro512（完整逻辑批accum2），03/07宽主干固定micro128（accum8）。每micro损失按其样本数/当前逻辑批实际样本数加权，私有正则同权重累积；每逻辑批只step一次。FP32评价micro为小主干512、宽主干对应512/128。微批变化仅为显存分块，非额外训练数据/更新步。

共享按TRAIN窗口数加权。FedBN仅真实LN的352参数私有；Spec有1408私有rank2谱残差，正则.001/2*sum||UV||²；Dyn加534私有门控，合计1942，门控参数正则.001/2*sum||gate||²。Spec/Dyn上行与FedAvg同为6139264 B/轮（8端）；FedBN6128000。各臂按实际参数枚举记录共享/私有/每轮双向FP32字节；优化器与参考缓存不冒充额外模型参数。

**历史复用边界**：v8 seed73按原BF16 DEV选轮且已冻结；本轮不得因FP32重新选轮。seed74/75及C/D新臂按本轮FP32 DEV择模。三种子表显式保留selection_rule字段，不能称三种子选轮精度协议完全一致。v8已有FP32 DEV核验及TEST结果直接引用。

## A / P2

小主干04/08、seed73。FedProx mu={.001,.01,.1}，本地损失L1+mu/2*||w-w_global||²，2 epochs。Ditto lambda={.01,.1,1}，沿用v3：全局模型1 epoch（ep0）上传，完整私有模型1 epoch（ep1）以lambda/2向本轮下发全局模型拉齐；总本地优化量2 epochs，不额外给Ditto预算。6条轨迹全部50轮后，各方法仅按最优FP32 DEV选一个超参，平局按网格顺序，TEST只推理这两个赢家。

输出p2_tuning_summary.csv（全部6候选及DEV胜出标记，未选候选TEST留空）、p2_test_table.csv。引用v7保存的26K FedAvg/Spec/Dyn冻结TEST指标与有序误差，不重新推理历史模型。统计3个冻结方法分别对2个调优方法×All/Rich/Scarce×Mean12/H3/H6/H12=72项统一Stage-A Holm。

## B / P1

04/08宽主干seed74、75×FedAvg/FedBN/Spec/Dyn，共8条轨迹；全部50轮后一次性TEST。合并v8 seed73四臂只读结果/损失/门控，wide_3seed_table.csv为3种子mean±sample SD(ddof1)，另存逐种子数据、时耗、通信、私有参数、选轮及历史规则差异。门控3种子×8端×6阶逐项保留，原TRAIN输入流量q25/q75阈值不重拟合于DEV/TEST。

4臂全部6个无序配对，按固定臂序后者为method、前者为baseline；每种子及3种子同城同原点均值分别检验，6×4×3×4=288项统一Stage-B Holm。

## C / P3

04/08宽主干seed73/74/75×FedALA/City，共6条轨迹，全部50轮后一次性TEST。

FedALA完全沿用v7机制：全参数逐元素W_i初始化1，冻结本地/全局参数，以theta_local+(theta_global-theta_local)*W_i构造初始化，SGD eta1/no momentum/no decay在本地TRAIN额外1 epoch（ep2）更新W，逻辑批后裁剪[0,1]；再正常Adam 2 epochs（ep0/1）。额外epoch如实计时，不宣称总优化量与其他臂相同。为新seed和显存仅扩展配对洗牌种子与micro累积，算法不改。W191852私有参数永不上传；记录梯度与W范围，若接近全1照实披露。

City在每城4端内独立按TRAIN窗口数FedAvg，完全不跨城共享；私有参数0。两臂正常主干预算50×2本地epoch。合并B的4臂（含v8 seed73），输出wide_6arm_3seed_table.csv、wide_6arm_3seed_stats.csv。六臂固定顺序FedAvg,FedBN,City,FedALA,Spec,Dyn，全部15个配对×3单种子及同城同步3种子均值×3组×4指标=720项作为单一Stage-C Holm家族。

## D / P4

03/07、固定seed73，宽主干4臂、50×2、micro128；与04/08完全相同超参，零调参。输出wide_pems0307_table.csv、wide_pems0307_stats.csv，另存8端FP32 TEST门控。4臂6对×3组×4指标=72项统一Stage-D Holm。

## 统计与诚实报告

直接复用v8/statistical.py的执行器（v7同一nw/bootstrap函数），只替换数据清单、比较ID和写出目录。改善=baseline-method。每城同一时刻先按组等权平均客户端损失，城市不拼接；全局等权平均两城。3种子汇总先同城同原点平均配对差，不把种子/客户端/传感器当独立时间重复。

Newey–West HAC：demeaned差值AR1 rho限[-.99,.99]，A=4rho²/(1-rho²)²，L=min(n-2,max(h-1,ceil(1.1447*(nA)^(1/3))))；Mean12按h12。gamma分母n、Bartlett权重1-k/(L+1)，城市独立工作假设，Var(global)=sum(Omega/n)/4，双侧正态p。日级循环移动块bootstrap固定seed20261125、2000次、288原点块，同城所有方法/组/种子共用起点，城市独立抽块，保存起点。CI为逐项95%分位区间，不称同时区间。

Holm统一于各Stage预定完整家族72/288/720/72；不在有利子集上重校正，也不冒称跨未完成阶段统一校正。支持改善须正差、CI下界>0且Holm p<.05；反向显著同样输出。全部点估计胜出、不显著和冷启动权衡在RESULTS.md突出，不能由不显著断言等效。弱依赖/城市独立是工作假设，单条TEST时间段和固定seed集合不外推随机初始化或所有城市总体。

所有Stage原始CSV、核验、冻结清单、误差序列、负结果及运行/预算状态留在本目录；已完成Stage不因后续超时失效。任何故障或超时保留已完成资产、标HOLD并记录原因，不自行跳过阶段、调参、缩短轮次或提前解封TEST。
