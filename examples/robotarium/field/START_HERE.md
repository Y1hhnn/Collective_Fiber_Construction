# A5 · Robotarium 实机实验包

**先跑 F00。** 登录 [Robotarium](https://www.robotarium.gatech.edu/)，选择 Python 和 **4 台机器人**。每次只从 `submit/` 选一个 .py 文件，指定为 Main。脚本已经固定参数，无需修改。完整 ZIP、模拟器源码和分析工具都留在本地。建议先下载短测的全部文件，检查分析结果和视频，再继续同一对正式实验。

## 上传顺序

| 顺序 | 单独提交的 Python 文件 | 建议预留 | 实验设置 | 本地模拟完成段数 | 本地模拟总时长 |
|---|---|---:|---|---:|---:|
| 0 | `F00_Pilot_253003.py` | 120 s | 2 趟，Full History | 192 / 192 | 71.87 s |
| 1 | `F01_Yield_253001.py` | 360 s | 12 趟，Full History | 1,152 / 1,152 | 289.38 s |
| 2 | `F02_MaskOld_253001.py` | 360 s | 12 趟，MaskOld | 1,152 / 1,152 | 281.72 s |
| 3 | `F03_MaskOld_253004.py` | 360 s | 12 趟，MaskOld | 1,152 / 1,152 | 281.46 s |
| 4 | `F04_Yield_253004.py` | 360 s | 12 趟，Full History | 1,152 / 1,152 | 299.84 s |

表中模拟总时长含平台初始化。建议时间是根据模拟时长估算的，若界面要求分钟可填 2 或 6。实机耗时会变，若平台强制按预留时间结束，需要给初始化和存档留足余量。脚本内部计时从获得控制权开始，短测和正式试验的保护上限分别为 120 s 和 480 s，按名义步数和主机用时先到者结束。

只跑三次时优先 0、1、2。F01 与 F02 共用种子 253001，F03 与 F04 共用种子 253004，第二对调换顺序。F00、F01、F04 保留原文件名和内容。旧版 F02、F03 的 Wait 数据请单独保留，按完整文件名和实验 ID 区分。两个种子在前期模拟中用过，只适合探索性验证。请保留所有失败记录，包括平台初始化失败。重复实验可直接用同一文件，单独登记新的实验 ID。

## 可复制到 Dashboard 的英文说明

**Title** 选用下列对应的一行。也可以直接复制 `experiment_register.csv` 的 title 和 description 两列。

- F00 | Virtual fiber construction | Two-pass pilot
- F01 | Virtual fiber construction | Full History | 253001
- F02 | Virtual fiber construction | MaskOld | 253001
- F03 | Virtual fiber construction | MaskOld | 253004
- F04 | Virtual fiber construction | Full History | 253004

**Description**

Four mobile robots follow a planar grid and record virtual fiber segments upon arrival. After a two-pass pilot, two matched pairs compare local material feedback over 12 passes per robot. Full History uses all nearby completed traces. MaskOld excludes traces deposited by other robots on passes earlier than the observing robot’s current pass. Both conditions retain the same edge loads, reservations, temporary yielding rule and collision filter. We log poses, sensor readings, commands, route decisions and timing for comparison with simulation. No physical fiber or custom hardware is required.

## 实验测什么

四台机器人各走 12 趟（6 个往返），每趟 24 段。两组都启用 Yield，受阻时可临时侧移，再回到原节点。每对只改变选路时可见的材料历史。

- **Full History** 使用同一轴向区间、距当前槽位不超过 4 格的所有已完成段。
- **MaskOld** 在相同范围内，屏蔽其他机器人在观察者当前趟次之前的趟次铺下的段。例如，观察者走第 3 趟时仍可看到自己的第 1、2 趟，以及同伴已完成的第 3 趟或更后趟次的段。异步运行时按各机器人趟次编号判断。

掩码只改变选路时的局部材料压力。两组都保留累计边负载、路径预约、避障和完整的材料记录。实际位置到达目标节点 9 mm 以内才写入虚拟材料场，侧移和停车不铺料。图形后端可用时会按机器人颜色显示全部已确认的线段。平台视频是否出现投影以回传为准。

实机版保留 A5 的 36 × 24 网格，横向间距约 56.72 mm，纵向间距从 65 调至 60 mm。底行 y = −0.60 m，顶行 y = 0.84 m，停车行 y = −0.85 m。增加边界屏障函数和轮速限制后，应用包内的同版模拟作为比较基准。种子固定任务扰动，实机起始偏差与调度时序可以不同。脚本通过统一进程读取四台机器人的位姿并安排互斥运动，局部信息限制作用于选路。此实验验证两种材料反馈条件下的二维执行，未测试实体纤维、夹扣、脱模、PR、PJ 或三维密度。不能由这两对试验估计总体成功率。

## 回传与复核

1. 每次从 Dashboard 下载所有 Data Files，保留 log.txt、错误信息、视频和当次提交源码。在 `experiment_register.csv` 填写实验 ID、实际顺序、日期时间和备注。实机和本地试跑各用一个独立目录。
2. 将同一次回传的全部 .npy 和可用的 meta.json 解压到同一目录，如 `returns/F01_实验ID/`。重复试验另建目录。保留下载原件，不要覆盖 `simulation/`。
3. 在解压后的包根目录用安装了 NumPy 的 Python 运行 `python review.py`，或打开 `Robotarium_A5.ipynb` 运行全部单元。没有实机数据时 Notebook 展示本地模拟。命令行程序不会自动将模拟当成回传。
4. 先查看 `analysis/summary.csv` 的 status、audit、segments 和 target，再查看 `passes.csv`。每一行对应一份实验，`comparison_01.csv` 对应汇总表第一行。无法读取的目录会列在 `unreadable.csv`。缺少 JSON 时程序自动从 run_info.npy 读取。若只有部分日志，请保留这些文件及平台原始错误，勿拼接其他实验的数据。
5. F00 重点核对四台各 48 段、末帧指令为零、传感器是否缺失、视频中的运动和停机原因。如发生 guard、invalid_pose、filter_failure、超时、异常延迟或未能返回完整数据，先查日志并核对平台验证信息，再判断是否继续。受阻后正常停机可能显示 blocked，保留其实际完成度。

**判断结果。** complete 表示完成全部虚拟段。blocked 表示约 4 s 无可执行运动，no_progress 表示约 25 s 无新段。timeout 表示达到时限。checkpoint 仅为中途存档。audit 为 ok 只表示记录通过一致性检查，仍可能 blocked。缺少实机来源凭据时，直接运行的脚本将 source 标为 unverified。以 Dashboard ID、平台时间、log 和视频确认实机来源。本包的 simulation 目录均为本地模拟。

**比较方式。** 核对 summary.csv 中的 observation、seed 与 sidestep。分析程序根据到达和预约顺序重算可见段数、材料压力、边负载与方向排序，发现异常会在 audit 中标记。每组请用同名本地模拟作为实机轨迹参照。同一对先比较完成度、各机器人完成趟数、等待请求数、侧移次数、最小间距与终点误差。只有完成时才把时长解释为完工耗时。参考 HW3 的同序号误差为 $E_{sim}(k)=\sum_{i=1}^{4}\|p_i^{run}(k)-p_i^{sim}(k)\|^2$，使用共同帧区间，按原列对应，不平移、旋转或重排。路线决策分叉后它也包括两条路线的差异，跟踪性能请另看端点误差。measured_path_m 累加原始位置增量，会包含定位抖动。

## 日志字典

每次正常结束后生成 **17 个 .npy 文件和一份可选的 meta.json**。每帧先读状态，执行决策，再下发该帧指令。控制时钟从平台初始化返回后的第一帧开始。首帧及之后每 1,800 帧写一次检查点，约每 59.4 个名义秒。若平台在初始化中止或写盘时强制结束，回传可能不完整。

| 文件 | 内容 |
|---|---|
| vicon_pose_array.npy | 3 × 4 × T，x、y（m）和朝向（rad） |
| imu_orientation_array.npy、encoder_array.npy | 1 × 4 × T 的航向与 2 × 4 × T 的编码器原始读数 |
| gyro_array.npy、acc_array.npy、mag_array.npy | 三轴原始传感器值，各 3 × 4 × T。接口缺失时填 NaN 并计数 |
| nominal_command_array.npy、command_array.npy | 2 × 4 × T，控制器请求与送入 set_velocities 的 v（m/s）、ω（rad/s）。实际位移另由位姿计算 |
| goal_array.npy、state_array.npy | 当前二维目标，以及运动模式、已完成段和趟、槽位、方向、重试、累计等待和目标误差 |
| clock.npy | 5 × T，帧号、名义时间、主机单调时钟相对时间、计算用时、step 返回时刻，单位秒。主机采样时刻不等同于相机曝光时刻 |
| safety.npy | 6 × T，最近中心距离、前移 25 mm 的模拟碰撞中心间距、最近墙面距离、峰值轮缘指令、缩放系数、指令变化标记 |
| events.npy | 每个确认段一行，含到达帧、机器人、段序号、起点、方向、开始帧、到达误差 |
| attempts.npy | 每次选路及失败重试。含可见段数、左右负载和局部材料压力、遮挡者位掩码、原始首选及实际方向。chosen = 0 表示未预约成功，blockers = −1 表示超出网格 |
| detours.npy、retreat.npy | 侧移开始、到达、返回开始和返回结束的事件码为 1、2、3、0。停车记录另存 |
| run_info.npy、meta.json | 同一份元数据。前者为 UTF-8 JSON 字节数组，含 build、种子、起点、字段名、状态字典、缺失计数和停机原因 |

机器人和段序号从 0 开始。读取数组时使用 `np.load(..., allow_pickle=False)`。状态码见 `meta["modes"]`，列顺序见 `meta["columns"]`。若需自行恢复 JSON，可用 `json.loads(np.load("run_info.npy", allow_pickle=False).tobytes().decode("utf-8"))`。

## 本地运行

以下命令在解压包的根目录运行。沿用 MAE6870 中的 Robotarium 环境。默认命令会另建有时间戳的模拟目录，不会触碰回传文件。去掉 `--show` 可快速运行。提交脚本本身默认实时显示，模拟器提供标准初始驶入过程。

```bash
RPS="$HOME/Desktop/MAE6870/robotarium_python_simulator"
PYTHONPATH="$RPS" "$RPS/.venv-rps/bin/python" simulate.py submit/F00_Pilot_253003.py --show
PYTHONPATH="$RPS" "$RPS/.venv-rps/bin/python" simulate.py submit/F0[23]_MaskOld_*.py --show
PYTHONPATH="$RPS" "$RPS/.venv-rps/bin/python" simulate.py submit/*.py
"$RPS/.venv-rps/bin/python" review.py
```

本地验证使用 Robotarium Python simulator 3f18f32、Python 3.12.11、NumPy 2.5.4、CVXOPT 1.3.3。模拟含标准初始化。代码对输入位姿、最小间距、时延、停滞和非有限控制量作保护，不能保证真实环境零碰撞或平台审核通过。参见 [Robotarium Python Guide](https://github.com/robotarium/robotarium_python_simulator/blob/master/Robotarium_Python_Guide.pdf) 的第 1.3、2.7、3.6 节。所有表格为本地验证结果，尚未向平台提交。
