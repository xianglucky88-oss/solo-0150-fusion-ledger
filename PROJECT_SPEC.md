# Fusion Ledger 项目规格

面向采集异步位置与速度观测的训练或机器人数据团队。输入毫秒时间、单轴初始状态、传感器线性投影和噪声。采用常速度状态模型、白加速度过程噪声及标量高斯更新，利用标准化残差门控离群观测。

## 模块职责

模块都位于 `fusionledger/`。

| 职责 | 模块 |
| --- | --- |
| 导出库的公共接口 | `__init__` |
| 维护状态、时间与正定协方差 | `timebase`, `state`, `uncertainty` |
| 固定二维矩阵运算和协方差求解 | `vector2`, `matrix2`, `solvable` |
| 按实际时间传播状态和过程噪声 | `motion`, `transition`, `noise`, `predict` |
| 描述测量模型和观测次序 | `sensor`, `event`, `registry`, `ordering` |
| 计算创新并根据门限更新后验 | `innovation`, `gate`, `correction`, `frame`, `assimilate` |
| 整理修订、重放并发布版本 | `ledger_edit`, `replay`, `journal`, `revision`, `reconciliation` |
| 反向校准与折叠同时间戳轨迹 | `backstep`, `smoother`, `series` |
| 输出可信区间、评分和事件门控统计 | `interval`, `forecast`, `score`, `diagnostics` |

## 运行契约

### 状态传播

从 `predict` 进入。两秒传播给出解析均值与方差。负时间预测拒绝。无新测量时均值和协方差仍要变化。

### 测量更新

从 `Journal.edit` 进入。同刻测量得到预期后验。异常测量参数拒绝。相同残差对应的权重取决于状态与传感器双重不确定性。

### 同刻顺序

从 `Journal.edit + smoothed_bands` 进入。轨迹对同刻测量只输出末态。未注册传感器拒绝。多个同刻测量共用时间但门控观察的后验不同。

### 离群门控

从 `Journal.edit + gate_counts` 进入。拒绝的测量没有改变预测状态。门限非法时创建失败。门控丢弃测量但预测时钟必须前进。

### 迟到重放

从 `Journal.edit` 进入。轨迹与按时到达的全集一致。早于初始状态的输入拒绝。补写可能改变历史后续的门控决策。

### 失败回滚

从 `Journal.edit` 进入。未知传感器的混合修订维持旧版本。删除未知键拒绝。删除和插入在同一次变更中须一起成功或失败。

### 固定区间平滑

从 `smooth` 进入。后续观测调整早期位置和方差。非法数值不可伪装成轨迹。回看估计和实时后验使用的信息不同。

### 区间预测

从 `forecast` 进入。方差扩大且版本未改变。早于版本尖端的预测拒绝。不同时距均应以同一声明后的状态为起点。

### 轨迹评分

从 `score + smoothed_bands` 进入。得到覆盖率和误差。无匹配时间拒绝。单靠点预测的误差无法反映区间校准。

### 版本差异

从 `compare_revisions` 进入。列出移除和后续受影响的键。非法更新不改变版本。事件文本无变化时其滤波证据也可能变化。

## 支持范围

同刻按传感器优先级和事件键排序。编辑操作重放完整历史，验证通过后发布不可变版本。后向平滑用下一帧的预测与平滑状态求取固定区间轨迹，预测和评分以指定历史版本为输入。单进程单写入者，方差必须正定，极端数值可能拒绝，不用于位姿控制或安全决策。

## 反光候选报告（新增）

面向设备经过反光区域时一份报告携带多个候选位置的场景。实现位于 `fusionledger/reflection.py`（`candidates`、`candidate`、`report`、`reports`、`reflect`、`batch`、`batches`、`multi_candidate`、`reflection_report` 为同名再导出模块），并由 `Journal.accept_report` 受理。

### 概率口径

报告由 `ReflectionReport(key, time, sensor, candidates, reflection_range)` 描述；`Candidate(id, position, credibility)` 的可信度是结合候选位置与账本记录之前各身份为真的相对机会，归一化为先验。恰有一个候选是真实读数，对共享账本预测（`state_at(revision, time, motion)`）沿用 `assimilate` 的标量高斯创新、方差与普通平方门限；其余候选是反光区间 `[low, high]` 上的独立均匀抽取，密度为区间内 `1/width`、区间外 `0`。假设 `Z=i` 的证据为 `A_i = c_i · g_i · ∏_{j≠i} u_j`，在对数域做 one-hot 归一化。

### 受理与查询契约

- 多候选报告只作为一次联合推理受理，不拆成多条 `Measurement`；`Journal.accept_report(report, partition=...)` 返回 `ReportJudgment`，并在 `Journal.report_judgment(key)` 保留回执时的不可变判断（`ReportRecord`）。
- `ReportJudgment.status` 为 `"accepted"`/`"rejected"`：仅当所有候选都未通过普通门限时报告拒绝；`verdicts` 按候选身份给出 `accepted`、`energy`、残差、后验位置分布等。
- `identity_distribution()` 是全部候选上真实读数的后验概率；`real_reading_distribution()` 是在门限已采纳候选之间重归一化的分布；`position_distributions()` 给出各候选对应的高斯位置分布（采纳候选即普通卡尔曼后验）。
- `Journal.reassess_report(key)`（别名 `supported_judgment` 等）以当前版本重算判断，体现后来已采纳读数（含迟到补写）的支持；回执快照不变。
- `Journal.future_interval_probability(time, low, high)` 从指定/当前版本尖端按常速度模型传播，并用高斯 CDF 给出未来时刻落入位置区间的概率。
- 只有一个候选的报告走原有 `Journal.edit([Measurement(...)])` 路径，发布同样的不可变版本与门控帧；普通读数受理方式不变。

### 批次与顺序不变性

`split_report(report, partition)` 把候选划分为互不相交的批次（`None` 单批、整数批数、或按候选 id/下标/对象/组的分组）；各批用同一版预测调用 `infer_batch`，只接触本批候选并返回带逐候选因子的 `BatchInference`；`aggregate_batches` 按原始候选下标规范化排序后合并。更换批次划分或回报顺序，`ReportJudgment` 与集中处理（`evaluate_report`/`run_batches`）逐字段相等。

