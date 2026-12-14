# 薄板超声导波损伤反演

[项目主页](../README.md) · [安装与数据约定](quickstart.md) · [物理模型](method.md) · [Python API](api.md)

这个项目要回答的问题是，哪些局部附加质量可以解释薄板导波观测的变化。第一阶段拟合健康板位移场，第二阶段针对一组待检测波形反演候选位置、等效半径和激活门值。模型保持弯曲刚度不变，暂不能直接把结果解释为裂纹尺寸或刚度退化程度。

![模型架构。网络拟合位移，自动微分提供时间和空间导数，圆形掩膜改变惯性项。](figures/architecture.svg)

## 从仓库根目录开始

建议在独立的 Python 3.10 或以上环境中安装。下面的例子使用 CPU，每个输出目录都应是新目录或空目录。

```bash
python -m pip install -e .
python scripts/generate_demo.py --output data/demo
plate-train --healthy data/demo/healthy --damaged data/demo/damaged --output results/demo --device cpu --smoke --plots
plate-predict --checkpoint results/demo/stage3_final_model.pth --input data/demo/damaged/mode.csv --output results/query --device cpu --plots
```

两个目录中的解析振型完全相同，都没有损伤。`--smoke` 用很少的优化步检查程序能否执行。主页的[振型拟合示例](examples/mode/README.md)另有配置和原始指标记录。论文的[四幅图](figure_sources.md)和[实验数字](paper_alignment.md#reported-results)来自仓库存档稿，不能用于评价这次示例训练的性能。

## 换成自己的数据

1. 按同一试件、同一坐标原点和同一采集时间窗准备健康与待检测 CSV。每行使用 `t,x,y,u`，前三列归一化到 [0,1]。用健康参考幅值统一缩放两组响应，逐条波形独立归一化会抹去幅值差异。
2. 复制 [example.json](../configs/example.json) 为 `configs/plate.local.json`。核对材料参数、板厚、两个方向的物理尺寸、时间跨度和面密度增量。长度和时间分别用米、秒，初始半径用毫米。仿真与实测归一化跨度不同时可显式填写 `PRETRAIN_X_PHYSICAL`、`PRETRAIN_Y_PHYSICAL` 和 `PRETRAIN_T_PHYSICAL`。
3. 用 `--pretrain` 指定健康仿真文件夹，先训练完整网络，再用健康实测数据微调最后一层隐藏层与输出层。省略此参数时，直接从健康观测拟合完整网络。
4. 新损伤工况可通过 `--baseline` 复用同一试件的健康权重，再进行第二阶段优化。`plate-predict` 只查询已拟合工况在给定坐标的位移与面密度。

```bash
plate-train --config configs/plate.local.json --pretrain data/simulation --healthy data/healthy --damaged data/case-a --output results/case-a --plots
plate-train --config configs/plate.local.json --baseline results/case-a/stage1_model.pth --damaged data/case-b --output results/case-b --plots
```

![三种健康基线来源及反演的三个子阶段。实心圆表示参与优化，空心圆表示冻结。](figures/workflow.svg)

## 如何解读反演结果

- `metrics.json` 记录全部候选及归一化位移训练误差。中心坐标以归一化区域的物理原点为基准，`x_mm`、`y_mm` 和 `radius_mm` 以毫米为单位。
- `candidate_history.png` 展示位置、半径与门值的变化。门值衡量模型中的激活程度，不代表缺陷概率。最终冻结网络后，位移拟合误差无法单独反映损伤参数的更新。
- 做定量评估前，请先规定激活阈值、参考目标匹配方式和漏检误检的处理规则，按独立采集批次或工况划分验证集。保留各次随机种子的输出，报告波动范围。
- 仓库未提供原始实验波形、仿真文件或论文训练权重。请将未公开稿件、原始记录、本地配置和模型保存在受控目录，发布前单独核查授权。
