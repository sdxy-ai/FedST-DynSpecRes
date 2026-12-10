# v7：冻结协议的新基线与时间序列统计补强

2026-11-25，训练、TEST损失提取和统计比较之前锁定。只写本目录，所有PhD_Study3历史目录只读；无联网、下载、安装或历史文件改写。单RTX3060Ti，完整进程独立GNU timeout/SIGKILL硬截止1500秒。各臂逐轮原子checkpoint，保存8模型、8个持久Adam、服务端状态、私有ALA权重及优化器、最佳状态、曲线、Python/NumPy/CPU/CUDA RNG和源码指纹；每臂结束立刻保存50轮结果与选中模型。若预算不能完成全部4×50轮及FP32 DEV闸门，保留资产、标HOLD，不解封TEST。

## A：完全固定的训练协议

PeMS04/08原文件、v1两份METIS分区和TRAIN统计，先按既有下载清单/指纹校验SHA256。8端固定（两城各2富区+2仅864步TRAIN的稀缺区），seed73，12→12窗口独立落在TRAIN/DEV内。仅读取NPZ到floor(.8T)字节前缀，test_values_decoded=0。复用v2只读prepare（重定向其输出到本目录）及v4_full的原epoch；共享初始STGCN按原seed73构造，26636参数，无私有谱残差。2完整local epochs/轮、50轮、logical=microbatch1024、L1、持久Adam lr=.003/wd=.0001、原BF16训练和DEV评价；按8端等权DEV MAE最低/平局最早选轮。正常本地epoch洗牌原样配对（epoch0/1），不按结果改任何超参。

四臂串行运行，训练期间禁止TEST推理、TEST损失提取及统计结果反馈。所有“FedALA/FedAMP”均为用户指定机制在本STGCN上的受控适配，不冒充离线无法核查的作者原实现精确复现。

* **FedALA**：全26636维逐元素私有聚合权重，初始化1、每次更新后裁剪[0,1]。每轮固定本地theta_local及global快照，冻结主干，用theta_local+(theta_global-theta_local)*W在完整本地TRAIN上额外跑1 epoch，仅以L1更新W；该辅助权重用SGD eta=1.0、无动量/权衰，主干仍用上述冻结Adam。然后加载该个性化初始化，正常训练2 epochs上传全部主干；W永不上传。辅助epoch采用原洗牌公式epoch2，不改正常epoch0/1。记录任务梯度及W范围；首轮local=global时W梯度为0是预期现象。额外epoch和W优化时间全额计入，不能声称与其他臂总优化量相同。私有参数26636，上行852352 B/轮。
* **FedBN**：枚举全部BatchNorm/LayerNorm/GroupNorm/InstanceNorm的可训练weight/bias，不上传、不广播，其余样本量加权FedAvg。原STGCN不存在任何归一化层，因此本臂结构上退化为FedAvg：私有参数0，上行852352 B/轮。仍按要求完整重跑50轮，明确不是新增BN架构，不把差异归因于不存在的BN机制。
* **FedAMP**：客户端保留上一轮本地模型，服务端下发个性化参考u_i；本地目标L1+.01/2*sum||theta_i-u_i||²。服务端用上传的8个模型构造a_ij ∝ exp(-||theta_i-theta_j||²/(2*d*.05²))，d=26636，包含自身，行归一化；u_i=sum_j a_ij theta_j。该高斯核带宽.05按每参数RMS单位预先固定，无样本数先验加权、不调核。上传参数均26636；没有额外不上传训练参数（私有计数0），但保有完整个性化模型/参考状态。保存逐轮注意力矩阵。
* **City-Cluster**：ID0–3与4–7分别独立按原TRAIN窗口数加权FedAvg，完全不跨城混合。两城同一初始权重，各端2 epochs；私有0，上行852352 B/轮。

上行/下行为全部8端FP32参数字节，各方法均实际计数；模型/ALA权重/服务器缓存分开说明。每臂50轮结束后关闭BF16/TF32，在既定选中状态上纯FP32复评DEV；不据此重选轮。4个路径、SHA256和DEV结果全部锁定后写stage0_audit及test_unsealed标记，才进入B。

## B：仅冻结推理，逐窗损失

旧final_test只保存汇总指标，没有逐时间窗预测损失。因此按本轮授权，对其清单全部24个历史冻结检查点和4个新检查点各作一次FP32 TEST推理，提取每客户端按时间顺序的Mean12/H3/H6/H12原流量L1序列。TEST各城仅使用[floor(.8T),T)内完整24步窗，标准化沿用本地TRAIN，不借DEV历史。旧checkpoint哈希必须匹配，旧TEST汇总复现误差≤1e-3，否则停止统计并报告。保存losses/*.npz与来源/列名/时间边界，输出全部逐端TEST指标；Persistence同步计算。任何TEST结果不得反馈训练、轮次、参数或比较集合。

新基线训练及统计代码从本协议确定后冻结，不依TEST调整。原TEST已被第三篇研究使用，本轮属于事后补强，不称研究者从未见过的独立确认；新基线本轮未使用TEST择模。历史计算耗时只引用原训练曲线/汇总，不作为同环境精确速度因果比较。

## 统计计划（执行前固定）

估计量为原流量单位的平均MAE改善d=baseline loss-method loss；正值方法更好。先在每城每时刻同步平均客户端损失（All每城4端、Rich/Scarce每城2端）。城市长度/日历不同，严禁拼成一条连续序列；全局估计量等权平均两城均值。三种子汇总先在每城同一时刻平均3个配对种子差，再检验；不把种子、客户端或传感器增加为独立时间样本。汇总CI条件于这3个固定种子，不是随机初始化总体CI。

**DM**：对每城demeaned差值拟合无截距AR(1)，rho限于[-.99,.99]以稳定带宽。Andrews的Bartlett plug-in：A=4*rho²/(1-rho²)²；L=min(n-2,max(h-1,ceil(1.1447*(n*A)^(1/3))))。Mean12按h=12，其他h=3/6/12。Newey-West方差Omega=gamma0+2 sum_{k=1}^L(1-k/(L+1))*gamma_k，gamma_k分母n。两城假定独立，Var(global mean)=1/4 sum_c Omega_c/n_c；z=mean/sqrt(Var)，双侧p=2*Phi(-|z|)。零差/零方差明确记退化，不人为制造显著。报告rho、L、有效n、各城Omega；时间弱平稳/弱依赖和跨城独立为工作假设，不外推到未见城市总体。

**Bootstrap**：固定随机种子20261125，2000次配对循环移动块重采样，块长288个5分钟预测原点（一天长度）。各城独立抽块，拼至原n后截断；同城所有方法、客户端、跨度、种子共用同一组起点，保持配对和依赖。块不宣称午夜对齐。用分位数法给平均改善2.5%/97.5%区间，置信区间为逐比较95%，非同时置信带。保存全部块起点。不得逐窗口IID重采样。

比较集合：核心3对（Dyn-FedAvg、Dyn-Spec、Spec-FedAvg）×3单种子及3种子平均；seed73的Dyn/Spec各对4新臂与Local/Ditto/FedRep/FedProx/Temporal共9条基线；03/07 seed73核心3对。全部均报告All/Rich/Scarce与Mean12/H3/H6/H12，共396项检验。主家族对全部396个原始DM p统一Holm校正，同时保留raw p；CI仍为pointwise。标记“支持改善”须改善>0、CI下界>0且Holm p<.05；反向显著亦完整报告，不显著不等于等效。

输出扩展13方法TEST表（含私有参数、上行字节、训练+DEV耗时）、全部统计CSV和分组汇总、基线超过Spec/Dyn的每个总/富/稀点估计及统计证据。FedBN退化、FedALA额外优化预算及历史/新计时条件差异必须显式说明。结果可正可负，不因新基线胜出补调参。
