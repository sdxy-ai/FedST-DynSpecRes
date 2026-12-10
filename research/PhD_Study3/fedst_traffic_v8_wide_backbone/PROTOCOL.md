# v8：宽主干与真实私有LayerNorm的冻结稳健性检验

2026-11-25，训练与本轮TEST解封前锁定。仅写本目录，所有历史资产只读，无联网、下载、安装。单RTX3060Ti；父进程及工作子进程使用独立GNU timeout/SIGKILL，累计运行硬上限1800秒。逐臂逐轮原子latest_training.pt保存8端模型、持久Adam、服务器、最佳状态、曲线及Python/NumPy/CPU/CUDA RNG；中断即保留，不越过四臂完整50轮闸门。

## 固定数据、预测器与训练

只读复用v0/v1的PeMS04/08原NPZ、distance.csv，v1的两份METIS分区、8端TRAIN统计；按原下载清单及既有指纹核对SHA256，锁定本轮所有读取的历史代码/结果。两城各2富区+2仅最后864步TRAIN的稀缺区。seed73；12→12窗口严格位于各自TRAIN/DEV/TEST片段，TRAIN[0,floor(.6T))、DEV[floor(.6T),floor(.8T))、TEST[floor(.8T),T)。复用v2前缀读取prepare，训练只解码到floor(.8T)，test_values_decoded=0；各端均值/标准差仅使用自身实际TRAIN，原数据和分区不重构、不重拟合。

Wide-STGCN-LN沿用两块时间门控卷积→K=3 Chebyshev空间卷积→时间门控卷积与last-value残差预测头。隐藏通道固定88；每块末尾新增真实nn.LayerNorm(88)，将[B,C,N,T]置换为[B,N,T,C]后只归一化通道，初始化weight=1/bias=0。宽共享主干预计191852参数（24H²+68H+12），落在160000–220000；不开dropout，不引入其他架构搜索。

固定50轮×每端2完整local epochs、持久Adam lr=.003/weight_decay=.0001、L1、BF16训练与DEV评价，沿用原TRAIN洗牌种子seed*1000000+19+round0*100003+client*1009+epoch*5000003。按8端等权DEV MAE最低/平局最早选择本地训练后状态；不因FP32或TEST重选轮。所有臂共享相同主干初值；Spec/Dyn的同端U/V完全配对。无额外适配epoch。

逻辑batch固定1024。宽主干内置LN且保留三阶中间张量，预先采用物理microbatch512，以逐逻辑batch内样本数加权梯度累积；含私有正则的完整损失也按相同比例累积，Adam只在完整逻辑batch后step。启动时用实际最大节点端做一次TRAIN-only内存/数值自检；如512发生CUDA OOM，按唯一预注册退避512→256→128（不改变逻辑batch/损失/学习率），选择首个可运行值并固定所有臂，记录峰值显存与最终microbatch。OOM测试隔离RNG、模型和优化器，不将测试更新带入正式训练。

## 四臂与通信口径

* FedAvg：全部191852主干参数含LN参与样本量（TRAIN窗口数）加权；私有0。
* FedBN：仅两个真实LayerNorm的weight/bias私有（预计352参数），其他191500参数FedAvg；不广播/上传私有LN。此为用户指定LayerNorm私有化适配，不冒充原作者含BatchNorm架构复现。启动断言LN参与前向和任务梯度、私有>0、上传严格少于FedAvg。
* SpecRes：全部宽主干含LN共享；每空间层U∈R^(3H×2)、V∈R^(2×H)，rank2不变，U~N(0,.01)、V=0，R=reshape(UV,[3,H,H])。两块共1408私有参数。正则沿用.001/2 * sum||R||²，永不上传。
* DynSpecRes：同Spec，另每块私有Linear(88,3)零初始化，g=1+tanh(W mean_nodes(h)+b)，仅调制私有阶数残差；534额外参数、合计1942私有。门控参数正则.001/2*sum||gate_parameter||²，永不上传。

启动核验四臂初始输出一致；门控初值1，V首步更新后门控梯度非零；广播保留所有私有参数。FP32每轮8端总上下行分别为shared_count*4*8：FedAvg/Spec/Dyn预计6139264 B，FedBN6128000 B。私有比例=private/(shared+private)，另外列私有相对共享比例；优化器与服务器缓存不算训练参数。计时包括训练与逐轮DEV，原26K结果仅作历史规模摘要，不作同环境精确速度因果比较。

## TEST解封闸门与输出

四臂必须均完成50轮，保存selected.pt并锁定路径/SHA256。每臂选中状态纯FP32 DEV复评分；全部有限、选轮不变，按客户端保存。BF16与FP32的精度差记录但不重选轮；另外在同一固定状态上将FP32结果与独立逐窗损失求均值对照（MAE误差<=1e-3）。只有四臂全部完成、checkpoint指纹一致、FP32逐窗DEV核验通过并写stage0_audit后才写test_unsealed.json、读取TEST。未通过则HOLD，严禁解封。

TEST纯FP32、eval/no_grad、TF32与autocast关闭；只在后20%内构造24步窗，沿用TRAIN统计。四臂各一次推理，同时保存逐端Mean12/H3/H6/H12有序L1损失及聚合MAE/RMSE/H3/H6/H12、富/稀缺区与两城MAE。Dyn在同一次TEST推理记录8端×2层×3阶门控，沿用各端TRAIN输入12步平均流量的q25/q75，绝不用TEST拟合阈值。高低流量样本为空时如实记NA。历史TEST已经研究使用，本轮为事后稳健性补强，不称研究者从未见过的独立确认。

## 与v7完全一致的统计估计

直接复用v7的nw/bootstrap_means/selftest与execute实现，仅将比较集合换成宽主干、城市循环限于本轮0408。改善d=baseline L1-method L1，正值方法好。每城同一时刻先按客户端等权聚合All/Rich/Scarce，各城时间序列分别保留；全局等权平均两城均值，不拼接不同城市，不把传感器/客户端当独立样本。

DM：demeaned差值AR(1)的rho裁剪[-.99,.99]；Andrews/Bartlett带宽A=4rho²/(1-rho²)²，L=min(n-2,max(h-1,ceil(1.1447(nA)^(1/3))))，Mean12按h12。NW的gamma_k分母n、Bartlett权重1-k/(L+1)；两城独立工作假设，方差1/4 sum(Omega_city/n_city)，双侧正态p，零差/零方差明确处理。

日长循环移动块Bootstrap固定seed20261125、2000次、块长288预测原点；两城独立抽样，同城各方法/组/跨度共用块起点并保存，截断到原n，95%分位数CI。不是逐窗IID，也不称午夜对齐。方法-基线4对：Dyn/FedAvg、Dyn/FedBN、Spec/FedAvg、Spec/FedBN；另预先加入Dyn/Spec检验动态独立增益。5对×All/Rich/Scarce×Mean12/H3/H6/H12=60检验，全60项统一Holm；逐项CI不是同时区间。支持改善须d>0、CI下界>0且Holm p<.05；反向显著同样报告，不显著不等于等效，不从单种子外推随机初始化总体。

输出RESULTS.md、四臂FP32 TEST与26K规模摘要CSV、60项DM/Bootstrap/Holm、逐端指标、损失与门控CSV、完整provenance、逐轮可恢复断点和完成状态。FedBN若胜过Spec/Dyn或动态增益消失必须突出报告，不调参补救。
