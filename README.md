# CryoDyna-10177

EMPIAR-10177 reproduction code, local explicit-solvent relaxation workflow, and structural/scoring quality assessment.

This repository has **three layers**:

1. **Statistical verification (`reproduce.py`)** — runs with Python 3.10 stdlib only from 17 derived CSV tables (`PASS | 17 input tables | 106 reference checks`).
2. **Local explicit-solvent relaxation ([`relax/`](./relax/README.md))** — standalone 6-segment `ACE/NME` capping + 150 ps GROMACS workflow for the 10 dynamic frames and `frame_09_preNVT` control (plus historical endpoint PDBs).
3. **Full pipeline scripts, configs & environments ([`PIPELINE.md`](./PIPELINE.md))** — `projects/`, `scripts/`, `slurm/`, and `env/` (`*.yml` Conda exports) covering upstream CryoDyna training configs, interface/energy analysis, 27-chain boundary & Chain S selection audit, Track B docking, and Phase 3 scoring/chirality/cap-overlay audits. External large datasets, compound libraries, force fields, and model weights are documented with official download sources in [`EXTERNAL_RESOURCES.md`](./EXTERNAL_RESOURCES.md).

## 10177 的局部 relax

[运行说明与数据](./relax/README.md)提供 K、P、R 三链的 **10 个动态帧和 1 个 F09 起始态对照**。可以从去粗粒化后的坐标重建六段封端结构，在 GROMACS 中执行有主链位置约束的 150 ps 显式水松弛。另附历史末态坐标，便于直接复核立体化学。6CM9 参考只提供统计。

![历史松弛前后对比](./relax/relax.png)

处理后，10 帧的 Clashscore 中位数从 30.7 降到 4.4，但每帧仍有 14–21 处非 Pro 顺式肽键。按本项目回顾性标准，10 个动态帧均未通过。前后变化包含拓扑修正、封端、最小化和短时 MD 的共同影响。

## 完整流程代码与外部依赖

- **全流程脚本与运行顺序**：见 [`PIPELINE.md`](./PIPELINE.md)（包含 `projects/` 训练配置、`scripts/` 全部上游/界面/能量/选链/对接/审计脚本、`scripts/repro/` 修订版审计脚本及去硬编码后的 `slurm/` 模板）。
- **外部数据、小分子库、工具与权重下载清单**：见 [`EXTERNAL_RESOURCES.md`](./EXTERNAL_RESOURCES.md)（`EMPIAR-10177`、`EMD-7458`、`PDB 6CM9`、`iPPI-DB`、`e-Drug3D`、`DrugCentral`、5 个 PubChem 探针 CID、`Qmi3/CryoDyna`、`CG2AT2-Backward`/`CHARMM36`、`GROMACS 2026.0`、`Uni-Dock v1.2.0`、`DSDP`/`DSDPFlex`、`AvgFlow 52M Reflow`）。
- **Conda 环境与二进制校验和**：见 [`env/TOOLCHAIN_VERSIONS.md`](./env/TOOLCHAIN_VERSIONS.md) 与 `env/*.yml`（共 9 份导出清单，已去除本机 `prefix:`）。
- **路径与安全边界**：公共版 `scripts/repro/paths.py` 不含任何私有集群路径；运行 `scripts/*.py` 时须显式传入 `--out-dir` 等输出参数，默认拒绝覆盖仓库只读数据。

## 统计复算

根目录的 `reproduce.py` 从项目中间测量值重算主线 A、主线 B 和 Phase 3 的关键统计。下列命令只用 Python 标准库，独立于可选的 relax 模块和完整流水线脚本。

```bash
python3.10 reproduce.py --out results
```

如果本机 Python 3.10 的命令是 `python`，改用 `python reproduce.py --out results`。运行结束应看到：

```text
PASS | 17 input tables | 106 reference checks
```

先看生成的 `results/report.md`，其中列出曲线交点、相关性、逐帧未通过原因和排名交集。完整数值见 `results/results.json`。为避免覆盖已有结果，`--out` 必须使用新目录名。只想在终端核对时，运行 `python3.10 reproduce.py` 即可。

## 能复现什么

| 部分 | 计算起点 | 重算内容 |
| --- | --- | --- |
| A · 构象分析 | FSC 曲线、位移与链级测量、去粗粒化记录 | 分辨率交点、核心残基占比、链运动相关性、起始结构阶段和拓扑异常 |
| B · 评分对照 | 立体约束匹配记录、成对评分 | 各方法样本数、同一引擎换输入与不同引擎间的相关性 |
| Phase 3 · 界面与选链 | 密度、松弛前后几何量、界面能、边界距离分量 | 密度比例、几何变化、各结构的局部质量判定、邻链与端点距离统计 |
| Phase 3 · 评分核查 | 匿名逐项分数、距离与姿态记录 | 固定候选池排名交集、旧榜留存、报告分残差、封端叠加和近距离计数 |

程序先根据 [17 张数据表](./DATA.md) 计算，再读取 [参考结果](./expected.json) 比对 106 个字段，并按 [输入校验值](./inputs.json) 检查数据完整性。分析代码集中在 [reproduce.py](./reproduce.py)。

## 怎样解读结果与当前验证边界

- **程序通过和结构通过是两个不同的判断。** 参考结构通过局部检查，10 个动态结构均未通过。可从 [frames.csv](./data/frames.csv) 的 `frame_02` 入手查看最大力达标但仍存在 Cα 手性与非 Pro 顺式肽键异常的原因。
- 排名表仅复算历史比较；榜单变化不能证明活性提高，未重合比例不能解释为实验漏检率。旧姿态叠加松弛后的封端原子仅用于检查空间邻近，旧对接中不含封端原子。
- **验证边界**：已在独立副本验证统计复算（106 项）、`relax/check.py`（11 份准备输入、F02 拓扑与 11 份末态三项几何计数）以及本补充包的语法和零私有路径检查；**尚未**在公开仓库外从零端到端重跑 CryoDyna 训练、新版 `relax/run.py` 完整 150 ps MD 或全量 GPU 对接。
