# Fusion Ledger

接收带时间的测量和噪声模型，按同刻顺序进行状态预测及门控更新，从后向平滑结果取出可追溯的轨迹，并原子重放历史修订。

面向采集异步位置与速度观测的训练或机器人数据团队。输入毫秒时间、单轴初始状态、传感器线性投影和噪声。采用常速度状态模型、白加速度过程噪声及标量高斯更新，利用标准化残差门控离群观测。

## Python API

```python
from fusionledger import Covariance, Journal, Measurement, Motion, Sensor, State

journal = Journal(State(0, 0, 1, Covariance(1, 0, 1)), Motion(0.2),
                  [Sensor("distance", 1, 0, 0.25)])
revision = journal.edit([Measurement("sample", 1000, "distance", 1.2)])
print(revision.latest.position, revision.latest.covariance)
```

## 反光候选报告（多候选联合推理）

经过反光区域时，一份报告携带若干候选位置与各自的**初始可信度**（结合候选位置和账本记录之前，各候选身份为真的相对机会）。恰有一条候选是真实的普通定位读数，沿用同一套标量高斯观测口径与普通门限；其余候选在报告给出的反光区间内独立均匀出现。报告作为**一次**联合推理受理，不会被拆成多条测量。

```python
from fusionledger import Candidate, ReflectionReport

report = ReflectionReport(
    key="reflect-1", time=1000, sensor="distance",
    candidates=[Candidate("true", 1.0, 2.0),
                Candidate("glint-1", 3.4, 1.0),
                Candidate("glint-2", 7.8, 1.0)],
    reflection_range=(0.0, 10.0),          # 反光范围 [low, high]
)
judgment = journal.accept_report(report)   # 保留收到报告时的判断
judgment.status                           # "accepted" | "rejected"（全部候选过门失败时拒绝）
judgment.verdict("true").accepted         # 按候选身份查看普通门限采纳结论
judgment.identity_distribution()          # 全部候选上的真实读数概率
judgment.real_reading_distribution()      # 已采纳候选之间的概率分布
judgment.position_distributions()         # 各候选对应的位置高斯分布
journal.report_judgment("reflect-1")      # 回执时的不可变判断
journal.reassess_report("reflect-1")     # 用后来已采纳读数重算的判断
journal.future_interval_probability(5000, -20.0, 20.0)  # 未来时刻落入区间的概率
```

候选可分多个批次处理，各批使用同一版账本预测、只接触本批候选，汇总端合并各批推理回报；更换批次划分或回报顺序，结果与集中处理逐位一致：

```python
from fusionledger import split_report, infer_batch, aggregate_batches, state_at

prediction = state_at(journal.current, report.time, journal._motion)  # 同一版历史在报告时刻的预测
batches = split_report(report, [["true"], ["glint-1", "glint-2"]])
returns = [infer_batch(b, prediction, journal._sensors["distance"],
                       journal._motion, journal._threshold) for b in batches]
merged = aggregate_batches(returns, revision_number=journal.current.number)
central = journal.accept_report(report, partition=[["true"], ["glint-1", "glint-2"]])
assert merged == central          # 换划分/回报顺序结果不变
```

只有一个候选的报告不进入联合模型，而按原有 `Journal.edit` 普通测量路径受理。运行内置演示：`python3 -B -m examples reflection`。

## Linux 运行方式

需要 Python 3.11.2，依赖均来自标准库。从仓库根目录运行以下命令，编译源码并运行全部示例。

```sh
python3 -m compileall -q fusionledger examples
python3 -B -m examples
```

也可使用 Docker。构建阶段核对 Python 版本并编译包，默认命令运行全部示例。

```sh
docker build -t fusionledger .
docker run --rm --network none fusionledger
```

| 场景 | 独立运行 | 预期结果 |
| --- | --- | --- |
| 状态传播 | `python3 -B -m examples predict` | 两秒传播给出解析均值与方差 |
| 测量更新 | `python3 -B -m examples assimilate` | 同刻测量得到预期后验 |
| 同刻顺序 | `python3 -B -m examples coincident` | 轨迹对同刻测量只输出末态 |
| 离群门控 | `python3 -B -m examples gate` | 拒绝的测量没有改变预测状态 |
| 迟到重放 | `python3 -B -m examples late` | 轨迹与按时到达的全集一致 |
| 失败回滚 | `python3 -B -m examples rollback` | 未知传感器的混合修订维持旧版本 |
| 固定区间平滑 | `python3 -B -m examples smooth` | 后续观测调整早期位置和方差 |
| 区间预测 | `python3 -B -m examples forecast` | 方差扩大且版本未改变 |
| 轨迹评分 | `python3 -B -m examples score` | 得到覆盖率和误差 |
| 版本差异 | `python3 -B -m examples reconcile` | 列出移除和后续受影响的键 |
| 反光候选报告 | `python3 -B -m examples reflection` | 批次划分不变性、采纳分布与拒绝结论 |

[项目规格](PROJECT_SPEC.md)
