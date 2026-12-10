# FedST Traffic v0：图结构、联邦协作与时空谱个性化预检

2026-11-24，下载及训练前锁定。仅本新目录写入；历史资产只读，暂停端点盲认证和边去噪分支。单RTX3060Ti，训练进程总墙钟≤900秒；报告另行如实记时。seed73，无DEV超参扫描。

## 来源与时间隔离

仅下载ASTGCN作者公开仓库 https://github.com/wanhuaiyu/ASTGCN 的 data/PEMS08/pems08.npz 与 distance.csv；原始URL及最终URL、字节、SHA256写入download.json。全下载累计≤50,000,000字节、总超时120秒，无其他数据下载。

ZIP中只读取data.npy头信息与前floor(.8*T)条时间记录的字节，拒绝Fortran存储，不np.load完整数组；不解码末20% TEST记录。下载的NPZ本身封存TEST压缩字节是取得标准文件不可避免的，不等于将TEST样本载入/预测。只使用channel0流量。TRAIN=[0,floor(.6T))，DEV=[floor(.6T),floor(.8T))；12步历史→12步未来；每个窗口24步完整位于自身时间段内，不跨切分边界。

distance.csv按现有道路构造无自环对称邻接：sigma为正有限道路距离的标准差，A_uv=max_direction exp[-(distance/sigma)^2]，不另扫阈值；METIS按道路连接、seed73划4个不相交区域，跨区域边一律丢弃。按拓扑分区，不声称已验证行政地理边界。

A：四端拥有全TRAIN；B：0/1全TRAIN，2/3仅最后20% TRAIN。每端仅用自身实际持有TRAIN流量拟合一个均值/标准差，B不借用稀缺端未持有的早期TRAIN。DEV只应用这些统计。零流量保留，非有限数据报错，不做全时段插补；MAE/RMSE统计所有有限流量位置，不以TEST或未来信息择模。还原原始流量单位后评分。

## 模型与公平训练

四条学习轨迹：FedAvg-Temporal、Local-STGCN、FedAvg-STGCN、FedST-SpecPers；另有零参数Last-Value Persistence。统一轻量STGCN：时间GLU Conv(1→8,kernel3)→空间K3 Cheb(8→8)+ReLU→时间GLU Conv(8→8,kernel3)→逐节点线性12步预测头，带最后观测残差。时间长度12→10→8，隐藏8，无节点ID嵌入/日历/额外输入。空间传播用对称归一化邻接下的T0=I,T1=-A_norm,T2=2A_norm²-I。Temporal仅改A=I：三组空间核仍参与同参数量的节点独立映射，参数总数完全相同；该对照参数化有冗余，如实注明。

Adam lr=.003/wd=.0001，持久优化器，batch512，每轮每端完整遍历2 local epochs，最多50联邦轮；4学习臂同初始化、同逐轮逐端逐epoch洗牌随机流，不抽样压缩epoch。TRAIN损失为标准化MAE，DEV逐端还原流量单位计算MAE、RMSE和horizon3/6/12 MAE（分别第3/6/12预测步，不是前缀均值）。所有预测不截负、不按标签选边。Local所有参数私有、无通信；FedAvg所有参数共享；SpecPers仅共享两个时间卷积和预测头，空间三核及偏置保持客户端私有，不在广播时重置。FedAvg按TRAIN窗口数加权，SpecPers同样；每端窗口包含各自区域传感器。

逐轮在同样DEV窗口上、post-local/pre-average评价；统一以4端等权DEV MAE最低选轮，平局最早，所有指标来自同一轮。报告4端等权均值及逐区域整体12步MAE/RMSE与h3/6/12 MAE，同时报告稀缺端2/3子组。整体RMSE先端内平方平均再开根，跨端取等权均值，附按样本汇总结果便于核对。

## 预算、记录与判别

先完成A的50轮；每个完整四臂轮次前检查900秒总训练预算。若A完成且剩余≥max(30,0.9*A耗时+30)秒，则启动B，优先于其他扩展；不论A是否Local饱和，有预算均补B。若预算不足，不启动可能无法完整对比的B；不得据A单独声称所有设定Local均更强。若预算异常耗尽，仅比较共同完成轮数并明确未达50轮。

启动前验证：模型时间输出[B,N,12]、Temporal与ST参数量相同、不同区域数可共享、未来标签不参与输入、所有窗口边界、SpecPers广播不改空间参数。记录逐轮、逐区域指标与TRAIN MAE，选中/末轮参数、50轮上下行FP32参数字节（4份下发/上传，不含协议头）、Local0通信、持久化0参数、训练总墙钟。保存split/partition/stats、各地区训练窗口数、原始输出及简明RESULTS.md。

开发信号：图模型在30/60分钟DEV优于同参数Temporal；A或B存在联邦相对Local收益；SpecPers相对FedAvg在质量或同质量通信有明确增量。单种子仅支持继续开发，不能证明跨种子稳定或正式论文创新。若Temporal追平/超过所有图模型，或实际完成的A/B均Local更强，则如实止损/未决；不降低比较基线，不在DEV上调宽度/邻接/轮数。
