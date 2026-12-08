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

[项目规格](PROJECT_SPEC.md)
