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

## 传感器零偏估计

对整趟作业固定存在、可能持续偏高或偏低的待校准传感器，可在会话开始前登记零偏先验
`b ~ N(estimate, variance)`（`variance` 为方差；也可用 `uncertainty=` 传标准差）。
每个登记传感器拥有一个全程不变的标量零偏，先验彼此独立、且独立于初始轨迹；
门限创新方差同时包含轨迹协方差、零偏方差与二者的互协方差。未采纳的读数不更新零偏。

```python
from fusionledger import Bias

sensor = Sensor("track", 1, 0, 0.25, bias=Bias(0.0, 1.0))
journal = Journal(initial, motion, [sensor,
                  Sensor("reference", 1, 0, 0.01)])  # 免校准参考读数无 bias
revision = journal.edit([Measurement("m1", 1000, "track", 2.0)])
frame = revision.frames[0]
print(frame.accepted, frame.bias.estimate, frame.bias.variance)
record = journal.reading("m1")   # 采纳结论 + 当时零偏估计与不确定性
print(record.accepted, record.bias.uncertainty)
```

也可在 `Journal(..., biases={"track": Bias(0.0, 1.0)})` 中按传感器名登记，
或在首次 `edit` 前调用 `journal.register_bias("track", 0.0, 1.0)`。
每个已发布 `Revision` 都是不可变快照：后续加入参考读数触发重放与平滑后，
旧版本中某条读数的采纳结论和当时零偏估计仍可经 `revision.reading(key)` /
`revision.frame(key)` 回查；`journal.revisions` 保留全部版本。
未登记零偏的会话走原有二维滤波路径，数值结果与旧版完全一致。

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
| 零偏校准 | `python3 -B -m examples bias` | 登记先验、门限含零偏不确定性、读数回查与历史保留 |

[项目规格](PROJECT_SPEC.md)
