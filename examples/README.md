# 执行示例

[返回集体纤维建造研究](../README.md)

当前 12 趟实验见 [A5 验证报告](../surface_study/A5-Geometry-Validation.md)。它使用下方工作空间生成器和新版[本地平面控制器](../surface_study/a5/planar.py)。旧脚本提供差速驱动、停车和侧移逻辑。正式圆柱评分仍由研究模块负责。

以下为早期执行验证工具，独立于 A1 的点机器人基线。它们使用单独的依赖和几何设置。

## UR5 工作空间

[工作空间生成器](ur5/atlas.py)用 COMPAS FAB 计算运动学，并在 PyBullet 中检测采样姿态的碰撞。以下命令从仓库根目录运行，建议使用独立的 Python 3.9 环境。

```sh
cd examples
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ur5/requirements-geometry.txt
python3 -m ur5.atlas --out rerun/ur5
```

## Robotarium 平面演示

[四机四趟脚本](robotarium/Fiber7_planar_free.py)需要本地 Robotarium Python 模拟器提供的 `rps`。它在展开平面上模拟机器人运动，纤维和夹扣均为虚拟记录。脚本保留早期的对角覆盖目标，不能用于复现圆柱密度结果。在已安装 `rps` 的环境中从仓库根目录运行。

```sh
python3 examples/robotarium/Fiber7_planar_free.py
```

## A5 Robotarium 实机提交准备

[运行与回传说明](robotarium/field/START_HERE.md)涵盖四机短测、两对 Full History 与 MaskOld 试验（均启用 Yield）、HW3 格式的传感器日志和离线分析。实机版增加边界避障，纵向间距为 60 mm。请用同版脚本重跑本地参照。原 A5 仍使用 65 mm。

从仓库根目录执行下列命令即可生成五个独立的 Python 文件。生成器从 A5 抽取选路和差速控制代码。只将单次实验的脚本提交给平台。下列命令只做本地验证，并在 `rerun/Robotarium_A5.zip` 生成提交包。已有实验记录时，请给模拟数据选择新目录。

```bash
RPS="$PWD/../robotarium_python_simulator"
F=examples/robotarium/field
python3 "$F/build.py" rerun/robotarium/submit
PYTHONPATH="$RPS" "$RPS/.venv-rps/bin/python" "$F/test_field.py"
PYTHONPATH="$RPS" "$RPS/.venv-rps/bin/python" "$F/simulate.py" rerun/robotarium/submit/*.py --out rerun/robotarium/simulation
python3 "$F/package.py"
```

[分析 Notebook](robotarium/field/Robotarium_A5.ipynb) 从 `rerun/robotarium/simulation` 获取模拟参照。下载结果按次放在 `rerun/robotarium/returns`，保留官方原件。生成的单文件、模拟数据和实验回传不进入 Git。
