# EMPIAR-10177 · 显式水局部松弛

从 [CryoDyna](https://github.com/Qmi3/CryoDyna) PC2 的 K、P、R 局部去粗粒化坐标开始。先看历史结果可以只跑第一节。所有命令在本目录中执行，使用 Linux 和新的输出目录。

## 1. 不跑 MD，复查原始结果

使用 Python 3.9 或 3.10，测试环境为 Python 3.9.25 和 NumPy 1.26.3。

```bash
python -m pip install numpy==1.26.3
python check.py
```

末行应为 `PASS | 11 prepared structures | 33 endpoint counts | no MD run`。程序逐个检查 [起始坐标](inputs/)、[MD 参数](mdp/)及[历史末态](endpoints/)文件的 SHA256，重新生成封端结构并比对历史作业的坐标校验值，再从历史末态重算下列三项。PASS 只说明文件和计数吻合。

- Cα 反号按 det[N−CA, C−CA, CB−CA] < 0 统计，原参考中 527 个非 Gly 位点均为正。
- 非 Pro 顺式取相邻残基的 |ω| < 30° 且后一位非 Pro。扭曲肽键单列 30° ≤ |ω| < 150°。只统计六段内部，不跨缺口。

![松弛前后](relax.png)

用 `python -m pip install matplotlib==3.8.2` 和 `python plot.py comparison.png` 从 [measurements.csv](measurements.csv) 重画上图，输出文件必须尚不存在。图中只含 10 个动态帧，星号表示上游已做过 NVT 的 F09，其他 9 帧来自上游 NVT 前。额外的 `frame_09_preNVT` 是同帧起始态对照。各帧来自构象插值，不能按独立热平衡样本解读。

## 2. 以 F02 为例重建输入和拓扑

```bash
python run.py prepare --target frame_02 --out prepared-F02
```

准备步骤仅需 NumPy。去掉跨缺口的错误连接，按真实连续片段重建，给截断端加 ACE/NME，调整封端取向。输出 `clean6_acemne.pdb`，其校验值须与[历史记录](manifest.json)一致。结果确认了输入准备过程，不能保证末态几何合格。

后续使用 GROMACS 2026.0 的 thread-MPI 版 `gmx`，需有配套拓扑库与 spc216.gro。默认 MD 使用 CUDA。将 `gmx` 放到 PATH，或将环境变量 GMX 设为其绝对路径。另需 [CG2AT2-Backward 的 CHARMM36 July 2021 力场](https://github.com/PepperLee-sm/CG2AT2-Backward/tree/86679fe303a1394d4a9b71210f0ba1479e2bf9b1/database/forcefields/charmm36-jul2021.ff)。只需在联网机器上获取一次，计算节点可离线使用。以下命令在本目录外新建依赖目录。

```bash
git clone --filter=blob:none --no-checkout https://github.com/PepperLee-sm/CG2AT2-Backward.git ../CG2AT2-Backward
git -C ../CG2AT2-Backward restore --source=86679fe303a1394d4a9b71210f0ba1479e2bf9b1 --worktree -- database/forcefields/charmm36-jul2021.ff
export FF="$(pwd)/../CG2AT2-Backward/database/forcefields/charmm36-jul2021.ff"
python run.py topology --ff "$FF" --target frame_02 --out topology-F02
```

已有同版力场可直接设置 FF。程序核对 62 份参数文件，终端选择编号依赖这个版本。预期得到 9,151 个蛋白原子、6 段、9 个封端和 12 份位置约束文件。检查 `commands.log` 中的 GROMACS 提示。

## 3. 执行松弛

在有 GPU 配额的计算节点运行下列命令，或者从本目录用 Slurm 提交，二选一。Slurm 会继承 FF、GMX 与当前环境。按集群配置指定分区。

```bash
python run.py run --ff "$FF" --target frame_02 --out run-F02
```

```bash
sbatch run.slurm frame_02
```

默认使用 4 个线程。无 CUDA 时可在计算节点加 `--cpu`，该路径未经实跑。Slurm 输出目录为 `results/目标名-作业号`。其他目标沿用 [inputs](inputs/) 文件名去掉 .pdb。每次只运行一个目标，使用独立新目录。目录包含原始 GROMACS 文件，请预留磁盘空间。

- 预修复最小化、显式水和 0.15 M NaCl、溶剂化最小化、50 ps NVT、100 ps NPT、末态最小化。150 ps 仅指两个 MD 阶段。主链核心 Cα 和 N/C/O 的位置约束力常数为 1000 和 200 kJ·mol⁻¹·nm⁻²，缺口邻近只约束 Cα 至 100，侧链与封端自由。
- 查看 `*_relaxed_acemne.pdb`（带封端）、`*_relaxed_kpr559.pdb`（去封端）和 `qc.json`。后者记录终态最大力、收敛标记、相对输入的 Cα RMSD、三项立体化学计数与位点。对比同目标的历史测量值。仅初速度种子显式固定，离子放置、温压耦合和数值环境可能导致差异。
- 历史 F02 最大力约 183.53 kJ·mol⁻¹·nm⁻¹，仍有 2 处 Cα 反号和 16 处非 Pro 顺式。任务完成或最大力达标均不保证结构适合对接。

## 数据范围与验证

起点为本项目生成的 11 份结构，保留 ATOM 记录和坐标顺序。历史末态同样来自本项目。参考结构使用单独处理的 [6CM9](https://www.rcsb.org/structure/6CM9)，这里只提供参考行。普通下载的 6CM9 不能替换历史输入。持有匹配的 KPR 参考输入时可用 `--target 6CM9_ref --reference 文件路径`，需要与清单相符的 ATOM 记录及 END 行。原参考用 F02 作 R:Glu64 补原子模板，封端沿用未加旋转的初始取向。动态帧无需该参考文件。

本版验证了 11 个公开输入的封端重建、F02 的 GROMACS 建拓扑及约束文件、11 个历史末态的三项几何计数。尚未用此独立版本重跑完整 150 ps。表中碰撞评分、侧链异常率、约束能和完整质检状态等来自历史测量。程序不重算全部指标、单点界面能或上游重建。[仓库根目录的统计入口](../README.md)可复算历史质检判定。
