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

### 警戒线巡检会话

带巡检的会话在创建 `Journal` 时登记警戒线、越界方向（`ABOVE`/`BELOW`）和巡检时刻。
巡检确认是累计陈述：`Confirmation(key, time, crossed)` 表示到该次巡检为止是否曾经越线。
只有巡检时刻的位置严格落在越界侧才算越线，回到线内不会抹掉此前的越线历史。

```python
from fusionledger import ABOVE, Confirmation, Inspection, admission_review
from fusionledger import inspection_report, still_uncrossed_probability

schedule = Inspection(line=2.0, direction=ABOVE, times=(1000, 2000, 3000))
journal = Journal(initial, motion, sensors, inspection=schedule)
revision = journal.edit(
    [Measurement("m1", 1000, "distance", 0.5)],
    confirmations=[Confirmation("patrol-1", 1000, crossed=False)])

# 每次巡检的“首次越线概率”和截至最后一次仍未越线的概率
for outcome in inspection_report(revision, motion):
    print(outcome.time, outcome.first_crossing_probability, outcome.survival_probability)
print(still_uncrossed_probability(revision, motion))

# 普通读数受理前的预计读数均值、标准差及采纳结论
review = admission_review(revision, sensors, "m1")
```

确认可补录、更正（同 key 重新登记）或撤销（`withdraw=(key,)`）。
修订后的累计确认若相互矛盾（已越线后又登记未越线），整次修订失败并保留已发布版本。
不设巡检的会话继续按原方式使用，登记确认会被拒绝。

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
| 警戒线巡检 | `python3 -B -m examples inspection` | 给出各次巡检首次越线概率、未越线概率和受理前预测 |

[项目规格](PROJECT_SPEC.md)
