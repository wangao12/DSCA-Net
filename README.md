# DSCA-Net 沟壑导航实验代码

本版已集成原始 CfC 循环单元和 X2 机身网格、纹理。解压至独立目录即可使用，无需另外复制补充包。

本包按《Manuscript_1221-EAAI(2).docx》定稿整理。所有模型共用一个 PyCharm 入口 `run.py`，网络定义按文件拆分，训练与评估使用同一套输入处理。仅适用于包内 MuJoCo 仿真。输出训练日志和原始推理记录，不含论文统计、显著性检验或绘图程序。

## 1　快速开始

将整个 `DSCA_EAAI_v2` 目录解压至原项目根目录，例如 `/home/wangao/Desktop/Spike_Drone1204/DSCA_EAAI_v2`，使该目录与 `v6_expert_data_trench_low_freq` 同级。也可直接在入口顶部修改 `DATA` 和 `OUT`。请保留 `models`、`drone` 和两个 JSON 的相对位置。

推荐 Python 3.10–3.12。使用 PyCharm 中的目标解释器，在解压目录内运行以下命令。GPU 用户请先安装与本机 CUDA 对应且版本配套的 torch 和 torchvision。无桌面的 Linux 环境默认使用 EGL，需要可用的 OpenGL 驱动。使用桌面时可沿用 MuJoCo 默认后端。

```bash
python -m pip install -r requirements.txt
python run.py --mode check
python run.py --mode smoke
```

| 入口模式 | 用途 |
|---|---|
| check | 默认。检查网络构造、参数量、输入输出、清单及 12 个地形的首个场景。若 DATA 存在，还会检查 HDF5 文件结构。 |
| smoke | 用临时合成数据短训 CfC、Full 与 DirectMotor，检查缓存、回放、特征扰动和短程仿真。自动清理临时目录。 |
| data | 检查数据并生成选定模型共用的预处理缓存。train 和 replay 也会自动准备缓存。 |
| train | 从头训练所选网络并按验证集保存权重。已有相同配置且训练完成的项目会跳过。 |
| replay | 用指定权重对留出的专家轨迹离线推理，输出原始预测和标签。 |
| fly | 加载本包训练的权重进行 MuJoCo 飞行，无需现场读取专家数据。 |
| all | 按种子、模型依次训练、回放和飞行。完整范围含 51 次独立训练、15,450 次飞行。 |

在 PyCharm 中，直接编辑 `run.py` 顶部变量后点击运行。初次正式训练可以设置 `MODE = "train"`、`MODELS = ("Full",)`、`SEEDS = (42,)`。单个名称后需保留逗号。论文全量设置为 `MODE = "all"`、`MODELS = ("all",)`、`SEEDS = (42, 77, 100)`、`COURSES = ()`、`TRIALS = 50`、`CHECKPOINT = "best"`。

常用命令如下，各行可独立运行。后四条推理命令需要事先训练相应模型。

```bash
python run.py --mode train --models all
python run.py --mode replay --models Full NoCross --spatial
python run.py --mode fly --models main
python run.py --mode fly --models ablation
python run.py --mode fly --models control
```

若已完成 main，补跑时可直接选择其余模型，例如 `python run.py --mode fly --models DirectMotor`。只跑一次 Basic 以检查一个权重可使用 `python run.py --mode fly --models Full --seeds 42 --courses Basic --trials 1`。命令行参数优先于入口默认值。重新执行同名推理会重写对应试次文件。切换实验设置时请使用新的 OUT，避免与既有训练记录混用。中断的训练会从第 1 轮重跑，权重文件用于推理，不含优化器断点。

## 2　模型与论文位置

| 入口名称 | 论文中的模型或实验 | 结构文件和差异 |
|---|---|---|
| Full | DSCA-Net，原脚本中的 texture | models/dual_stream.py 和 models/variants.py。纹理加权、双向跨模态注意力、独立 LSTM、运动增强与门控融合。 |
| RGB-LSTM | RGB-LSTM | models/rgb_lstm.py。RGB 卷积编码，双层 256 维 LSTM。 |
| Flow-LSTM | Flow-LSTM | models/flow_lstm.py。仅输入两个归一化光流分量，双层 128 维 LSTM。 |
| 3D-CNN | 3D-CNN | models/cnn3d.py。时空卷积与全连接回归。 |
| CfC | CfC | models/cfc.py。CNN 输出 1024 维，CfC 隐状态 256 维，单层 64 单元 SiLU 骨干，单位时间间隔。见第 6 节。 |
| ViT-LSTM | ViT-LSTM | models/vit_lstm.py。ViT-B/32、三层双向 LSTM 与回归头。编码器内部缩放至 224 × 224。 |
| NoMask | 表 13、14 的无纹理加权 | 有效帧对权重置 1，末帧仍为 0。 |
| NoCross | 无跨模态注意力 | 移除两个方向的 Q/K/V 和信息交换，保留输出投影与归一化。 |
| JointLSTM | 共享时序分支 | 两路 2048 维特征拼接后输入双层 192 维 LSTM，再分成 128 与 64 维。 |
| NoGate | 无通道门控 | 跳过门控，保留运动增强和融合层。 |
| UV | 笛卡尔光流分量 | 用 u/320、v/320、0 替代幅值和方向，维持三通道及参数量。 |
| Window3、Window5、Window7 | 图 15(a) | 窗长 3、5、7。训练、验证、回放与线上推理均从各轨迹第 7 帧开始预测。 |
| Full、Heads2、Heads4 | 图 15(b) | 每个方向分别 1、2、4 个头，总投影宽度固定，五帧窗从第 5 帧开始。 |
| DirectMotor | 第 3.5 节直接电机控制 | models/__init__.py 的 DirectMotor 使用与 Full 相同的视觉网络，独立训练四路电机标签。推理时反标准化后直接限幅，不经过反馈控制器。 |

全量共 **17 个独立训练配置**。Full 兼作单头和分层控制基准，只训练一次。Window5 与 Full 的目标帧集合不同，分目录保存。旧七模型脚本中的 LSTMOFA 未列入定稿六模型对比。图 16 的几种权重图是输入处理对照，`mask_comparison.py` 提供计算函数。正式 DSCA-Net 只使用纹理掩码。

`main` 选择六个主模型和 12 个条件。`ablation` 选择 Full 加五项结构消融、五项敏感性配置，默认测试三种原始地形。`control` 选择 Full 和 DirectMotor，默认只测 Basic。显式指定 `--courses` 时优先采用所列地形。

## 3　训练协议与数据格式

| 项目 | 统一设置 |
|---|---|
| 数据划分 | 采用原项目固定划分文件 split_reference.json，分割种子 123。60 条轨迹共 14,400 帧，训练、验证、测试为 42、9、9 条。 |
| 样本 | 240 × 320 RGB，轨迹内滑窗，步幅 1，使用窗口末帧标签。标准五帧窗分别有 9,927、2,096、2,137 个样本。 |
| 训练 | 种子 42、77、100，各自从头初始化，更新全部参数，无按地形微调。批量 16，保留不足一批的末批，标准五帧配置每轮 621 次更新。 |
| 优化 | 50 轮 AdamW，初始学习率 0.0003，权重衰减 0.0001，全局梯度范数上限 1.0。 |
| 损失和调度 | 每个标签分量仅使用训练轨迹的均值与总体标准差进行标准化。以 MSE 训练，验证 MSE 驱动 ReduceLROnPlateau，factor 0.5，patience 5，最低学习率 0.000001。 |
| 权重 | 保存 epoch10.pt、best.pt、last.pt。默认使用验证 MSE 最小的 best.pt，若并列则保留最早轮次。训练跑完 50 轮，不提前终止。 |

将每条轨迹放在单独的 HDF5 文件中，名称如 `mission_complete_episode_1.h5` 或 `expert_data_episode_1_日期.h5`。ID 与帧数必须对应清单，不能将一条轨迹的窗口拆到不同子集中。数据集未包含在压缩包内。

- `images` 为 RGB，形状为 (N,240,320,3) 或 (N,3,240,320)，支持 uint8 或 [0,1] 浮点数。
- `joystick_commands_local` 为 (N,4)，依次为局部纵向、横向、垂向和偏航率的原始摇杆值。
- `motor_commands` 为 (N,4)，顺序与 XML 中的 thrust1 至 thrust4 一致。只有选择 DirectMotor 时需要，不能用摇杆标签顶替。
- `timestamps` 若存在，检查长度、有限性及严格递增。按行对应同一时刻的观测和标签。行数相同不能证明采集端没有延迟。
- 只训练视觉导航模型时可选 `--models main ablation`。全模型缓存约 19 GiB，三组种子、三种权重合计约 6 GiB。建议除原数据外另留至少 35 GiB，包含临时文件及轨迹空间。

`inputs.py` 对相邻帧使用 Farnebäck 光流。Full 的运动输入为幅值除以 320、方向正弦、方向余弦。源帧灰度归一化后经 3 × 3 Sobel、尺度 1/8 和标准差 1 像素的高斯平滑，计算结构张量的最小特征值 λ。纹理权重为 λ/(λ+0.0001)。窗口末位的光流和纹理图同时补零。Flow-LSTM 沿用单流模型输入约定，以前一帧至当前帧的 u/320、v/240 为输入，每条轨迹的首帧补零。离线缓存与线上相机共用预处理函数。

## 4　场景与推理

`heightfields.py` 生成原始高度场，`courses.py` 设置中心线、地形变形、初始偏移和图像变化。所有条件使用 `scenes.json` 中相同的 50 个场景种子。每种训练种子单独测试，场景种子与训练种子相互独立。

| 条件名 | 设置 |
|---|---|
| Basic、Longer | 正弦入口 x=6，出口分别为 −6、−11 m。振幅 1.5–2.2 m，波长 8–10 m，宽度 W 为 9–12 m，深度输入 0.8–1.0。 |
| Parabolic | x 从 10 至 −10 m，中心线为 −0.05(x−2)²+2，宽 10 m，深度输入 0.9–1.1。 |
| chicane、double_bend、asymmetric_bend | 三条参考路线，入口和出口与 Longer 相同。使用表 4 的双曲正切或高斯曲线、随机镜像及 [0.85,1.15] 幅度系数。地形与用于通行判断的中心线同步变形。 |
| chicane_narrow、double_bend_narrow | 各自宽度变为 0.72W。 |
| chicane_sharper | 横向幅度系数乘 1.25。 |
| chicane_left、chicane_right | 起点横向偏移依次为 −0.15W、+0.15W。 |
| chicane_dim | 先将 RGB 亮度乘 0.55 并四舍五入，再计算光流和纹理。 |

仿真步长为 0.030 s，按最接近标称 30 Hz 的仿真步边界更新图像，其余时刻沿用最近指令。普通起点为 x=7 m，抛物线起点为 x=10 m，高度为 1.5 m。窗口未满时分层控制使用零高层指令，直接电机使用固定悬停推力。以仿真起点计时，20 s 内穿过出口且未发生碰撞、越过沟缘或离开沟道才判定成功。过门位置和时刻线性插值，不使用到终点球心距离作为替代。

`control.py` 按第 2.6 节实现航向和位置积分、位置速度反馈、期望姿态与总推力、姿态角速度反馈、混控分配。实际状态来自 MuJoCo 自由关节。水平、垂直、偏航缩放为 2.5、0.5、1.5，增益为 4.0、3.0、4.2、1.8。目标高度限制 0.2–2.5 m，位置参考距离上限 2 m。电机上下限由 XML 获取。直接电机分支不调用该控制器。

## 5　输出与权重切换

训练记录位于 `runs/模型名/seed_种子/`。其中 plan.json 保存训练设置、划分和标签类型，history.json 保存训练及验证损失，done.json 记录最佳轮次。每个权重自带训练标签的均值与标准差。旧项目的独立权重格式未作兼容保证。

- `best/expert.npz` 保存轨迹 ID、从 0 起计的末帧索引、反标准化预测与标签。双流模型还保存融合特征。Full 和 NoCross 中按各轨迹选择 frame 为 4、9、14 等记录，即得到 431 个非重叠窗口。
- `best/spatial.npz` 仅在 Full 回放时开启 `--spatial` 生成。对最后一个有效帧对，在注意力之前逐位置替换特征。attention 保留 RGB 和光流两路的 12 × 12 注意力，altered 的各轴依次为样本、替换方式（空间均值或零）、分支（RGB 或光流）、按行排列的 12 个位置、4 个输出。未计算误差或互信息。
- `best/flight/original/地形/试次_场景种子.npz` 保存时间、位置与四元数、速度、实际电机输入、带时间戳的网络输出、终止事件和场景信息。event 为 success 表示完成。gate_time 为插值过门时间，end_time 为终止检查时间。

切换 `--checkpoint epoch10` 或 `--checkpoint last` 可独立回放和飞行，输出分别位于同级的 epoch10 和 last 目录，不覆盖 best 的结果。

## 6　来源、差异及验证范围

- 模型与训练整理自 s34_base、s34_model、s34_common、s34_data、run_section34、multiseed_models、run_multiseed_trench 和 train_direct_motor_model。五个基线的网络定义来自原项目对应的 inference_sine 脚本。原有分模型学习率、Adam、25 轮、末轮推理及 ViT 预训练初始化已按本次统一训练要求调整。ViT 不会下载 ImageNet 权重。
- 场景和推理整合自 multiseed_courses、s34_scene、s34_flight、parabola_control、low_freq_control 及 run_paired_tests。保留原始 XML、固定划分及第 3.4 节的场景清单。为对齐原版随机数顺序，抛物线保留构造阶段首次采样并安装第二次生成的地形。移除了手柄、交互窗口和统计报表依赖。
- CfC 使用原项目训练与推理脚本引用的 `torch_cfc.py`。原文件按字节保留在 `models/torch_cfc.py`，`models/cfc.py` 是图像编码与回归网络的封装。补充包里另一份同名 cfc.py 的 Cfc 和 CfcCell 与所用实现一致，差异涉及未启用的 LTCCell。正式配置关闭 mixed 和 LTC。无需安装 ncps。若上版已用 ncps 训练 CfC，请使用新的 OUT 重训 CfC，避免混用不同实现的权重。
- `drone/assets/` 已包含原始 X2_lowpoly.obj 和 X2_lowpoly_texture_SpinningProps_1024.png。场景固定使用 low_freq_scene_x2.xml 及其引用的 low_freq_x2.xml，时间步长为 0.030 s。补充包中的另一套场景使用 0.010 s，未纳入定稿实验入口。如资源损坏或丢失，程序会报错，避免在不同外观下混合测试。
- 在 CPU 上确认 17 个配置的模型结构和输出。用相同种子和相同输入，对照原项目 train_CfC_v6.py 中的网络类，CfC 的初始参数和批量为 1、2、16 的预测逐项一致。使用原始网格和贴图检查 12 × 50 个场景初始化，使用合成数据进行 CfC、Full 和 DirectMotor 的短训练、权重重载及回放。短程仿真覆盖 Full 的 12 种条件和 CfC、DirectMotor 的 Basic。场景初始化检查不代表已完成 600 次飞行。包内不含真实专家 HDF5 和论文权重，尚未执行全量训练或复核论文数值。
