# Fusion Ledger

接收带时间的测量和噪声模型，按同刻顺序进行状态预测及门控更新，从后向平滑结果取出可追溯的轨迹，并原子重放历史修订。设备交接时可登记速度复位：位置保持连续，复位后速度以登记速度和正标准差描述为独立正态分布；长会话可按连续时段分段回放并由总账端拼接，结果与集中回放一致。

面向采集异步位置与速度观测的训练或机器人数据团队。输入毫秒时间、单轴初始状态、传感器线性投影和噪声。采用常速度状态模型、白加速度过程噪声及标量高斯更新，利用标准化残差门控离群观测。

## Python API

```python
from fusionledger import Covariance, Journal, Measurement, Motion, Reset, Sensor, State
from fusionledger.query import adoption_for, state_at

journal = Journal(State(0, 0, 1, Covariance(1, 0, 1)), Motion(0.2),
                  [Sensor("distance", 1, 0, 0.25)])
# 登记一次交接复位：身份、时刻、新速度和正标准差
revision = journal.edit([
    Measurement("sample", 1000, "distance", 1.2),
    Reset("handover", 2000, 5.0, 0.5),
])
print(revision.latest.position, revision.latest.covariance)
print(adoption_for(revision, "sample"))          # 按读数查采纳结论
print(state_at(revision, Motion(0.2), 2000))     # 按时刻查位置/速度/不确定性
```

晚于末次读数的复位进入已排定计划，预测在跨越复位时刻时自动应用：

```python
planned = journal.edit([Reset("planned", 9000, -2.0, 0.25)])
# 8 秒的预测仍走旧轨迹，10 秒的预测纳入 9 秒的复位
```

分段回放让多个作业各读一段原始记录，总账端只接收推理回报：

```python
from fusionledger import replay_segment
first  = replay_segment(initial, events, sensors, motion, threshold, start=0, end=2000)
second = replay_segment(first.boundary, events, sensors, motion, threshold,
                        start=2000, end=10_000)
revision = journal.ingest([first, second])       # 与一次性 edit(events) 逐帧一致
```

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
| 交接复位 | `python3 -B -m examples handover` | 位置连续且速度替换为独立正态分布 |
| 排定复位 | `python3 -B -m examples scheduled` | 晚于末次读数的复位进入未来预测 |
| 分段回放 | `python3 -B -m examples segmented` | 分段拼接与集中回放逐帧一致 |

[项目规格](PROJECT_SPEC.md)
