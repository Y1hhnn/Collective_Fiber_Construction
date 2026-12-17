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
