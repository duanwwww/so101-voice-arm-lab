# SO-101 语音与远程视觉控制

## 项目简介

本项目把语音识别、视觉定位、大模型规划和 SO-101 真机控制连接成一条桌面操作流水线。最终目标是让用户通过语音指定木块任务，系统从固定相机画面定位目标，生成结构化动作，计算机器人目标位置并执行抓放。

截至 2026-11-30，项目已有三类互补的真机证据：1 次人工监督连续抓放、1 次文字→`deepseek-reasoner`→固定执行器的 50 mm 搬运，以及 1 次 SenseVoice→Reasoner→固定执行器的语音回合。最新口令“把蓝色木块向左移动十毫米，然后放下”被本地 SenseVoice 正确转写，Reasoner 输出单段 `+Y 10 mm` JSON；固定代码完成夹持、抬升、搬运、下降、释放和退离，最终为健康的 `OPEN_HOLD`。

最新回合仍是开发结果：边长约 25 mm、顶面距桌面约 25 mm 的蓝块先借助历史成功画面完成局部对位，抬升前又遇到 1 次已自行清零的 `wrist_roll Status=1`，程序从已验证闭爪保持续跑。这里的 25 mm 是物体尺寸与桌面相对高度，不是机械臂 FK 的 Z 坐标；抓取工具高度仍由本工位成功轨迹和双相机几何确定。编码器 FK 估计水平实际移动约 7.67 mm，距 10 mm 目标还差 2.34 mm；固定相机按 50 mm 网格估计约 6.81 mm，二者都说明执行量不足。它证明语音、规划和真机执行已经贯通，但不证明任意摆位自动定位，也不能由单次结果推导成功率。

此外已补充有序多段任务、每轮新观测和有界恢复，并采集 **11 条空爪真机运动回执**。实测暴露了 X/Z 耦合、部分关节不跟随，以及暂停时重置保持目标造成下沉的问题；详细证据见[真实运动开发结果](docs/experiments.md#12-回合控制改造与真实运动数据2026-11-30)和[语音真机回合](docs/experiments.md#13-sensevoicereasoner真机回合2026-11-30)。

```mermaid
flowchart LR
    A[语音或文字] --> B[SenseVoiceSmall<br/>音频时本地转写]
    B --> C[DeepSeek Reasoner<br/>只生成任务 JSON]
    C --> D[方向、单位、有序分段与总路程校验]
    E[固定/腕部相机] --> F[OpenCV<br/>目标与夹持证据]
    D --> G[每轮新定位与锁定目标<br/>有界恢复状态机]
    F --> G
    G --> H[课程 ArmModel/IK<br/>SO-101 执行桥]
    H --> I[编码器 FK 与双相机验收]
    I -->|明确残差| G
    I -->|成功或保持停止| J[持久化回执]
```

## 当前真实状态

截至 2026-11-30，本机实验状态如下。

| 项目 | 当前结果 |
| --- | --- |
| 机械臂 | 固定底座 SO-101 从臂，端口 `COM11`，标定 ID `voice_arm_so101_20261129_b` |
| 固定相机 | DirectShow 2，640×480，可稳定看到机械臂、网格纸和蓝色木块 |
| 腕部相机 | DirectShow 1，640×480，已恢复；用于判断木块是否位于夹口内 |
| 目标视觉 | 蓝块 20 帧中心标准差为 `(0.110, 0.090)` px；峰峰值换算上界约 0.85 mm |
| 网格定位 | 独立检查最大约 0.053 格；按 50 mm 格距估计约 2.67 mm |
| 历史粗悬停 | FK 终点 `(262.976, -16.988, 34.954)` mm；相对该次示教 TOP 的 XY 残差 3.13 mm、高度差 28.03 mm；不是全工作区误差保证 |
| 受监督抓放 | 1/1 回合完成；抬升指令 `+8 mm` 的编码器 FK 实测约 `+4.40 mm`；回收 X 实测 `-48.53 mm`；最终释放成功 |
| DeepSeek+固定代码抓放 | 1 个任务完成；模型 1 次高层规划；固定代码闭爪、抬升、沿 `+X` 搬运并落桌；水平目标接受时残差 `2.58 mm`，释放退离后 X 相对计划目标差约 `-0.97 mm` |
| 语音真机回合 | 1 个当前夹口任务完成；SenseVoice 转写正确，Reasoner 生成 `+Y 10 mm`；FK 水平实际约 `7.67 mm`，平面残差 `2.34 mm`，最终视觉确认落桌 |
| 新回合组件 | 有序多段协议、回合式文本/音频编排、新帧检查和有界恢复已实现；任意摆位自动抓取尚未验收 |
| 最新局部实测 | 11 条运动回执；X +8 mm 曾得到 FK X −4.59/Z −9.48 mm；新检查已在真机返回未到位暂停 |
| 尚未完成 | 有效像素到基座映射、可靠等高 XY 跟随、独立离桌测量、任意起点自动接近和重复成功率 |

历史实验保留了夹爪和 `wrist_roll` 的瞬时状态与低压记录。最新语音回合的抬升请求尚未产生机身目标写入时，`wrist_roll` 短暂返回 `Status=1`；后续新进程读数已经清零、六轴电压均为 4.8 V，才从原闭爪目标继续。持续异常和未知回执仍必须停止。

依据这条反例，后续正常入口只对“单个电机、仅 `Status=1`”做受限恢复：恢复窗口不写寄存器，必须连续两次六轴状态全零且六轴电压都不低于 4.5 V；持续、多位、多电机或低压读数仍锁存停止。闭爪前也新增历史成功工位的双相机几何门槛，避免把稳定的高悬停画面当成已到 25 mm 木块抓取高度；两项改动已通过离线回归，尚未再次真机复测。

## 各部分采用的技术

| Part | 技术 | 当前用途 |
| --- | --- | --- |
| 语音转文本 | 本地 SenseVoiceSmall INT8，sherpa-onnx | 将短中文口令转成文本。Whisper Small 仅保留作历史对照。 |
| 文本转指令 | 上海交大“致远一号” `deepseek-reasoner` | 输出动作 JSON 或追问。模型只负责语义与步骤规划。 |
| 视觉定位 | OpenCV、HSV 颜色分割、固定网格单应映射 | 识别红、蓝、黄三种候选颜色；当前真机使用蓝块。 |
| 坐标与运动 | 网格平面定位、触点测量、课程 MuJoCo 运动学与 IK | 已支持局部试验和分段移动；通用基座映射尚未通过验证，缺失时不生成物体基座坐标。 |
| 真机执行 | 相邻目录 `so101_lab_new/control.py`、LeRobot 0.6.1 | 从当前姿态接管，限制速度并监督编码器、状态和供电。 |
| 结果确认 | 固定相机、腕部相机与编码器 FK | 腕部画面确认木块—夹口关系，固定画面确认路径与落桌，编码器区分命令值和实际运动。 |
| 回合任务策略 | `arm_lab.turn_session`、`turn_task`、`turn_flow`、`turn_vision`、`turn_hardware` | 音频/文本提交、澄清补单位、多段一次抓放、新帧定位和残差恢复；旧 `run_real_transfer_once.py` 仅保留固定任务复现。 |
| 真机执行桥 | `scripts/real_task_bridge.py`、课程 `ArmModel/RealController` | 只读接管、幂等请求、最多 50 mm 相对运动、约 5 mm IK 路点、按路点数分配超时、限速写入、静差补偿、渐进闭爪与有支撑释放。 |

颜色检测代码已经支持 `red`、`blue` 和 `yellow`。颜色可扩展，但新增颜色仍需重新测 HSV 阈值、尺寸过滤和误检率。现有几何数据是固定布局下的局部参考，不是有效的全工作区基座标定。

## 环境配置

项目使用两个 uv 环境。

1. `voice_arm_lab/.venv` 运行语音、视觉、网页、仿真与数据分析。
2. `so101_lab_new/.venv` 运行课程 LeRobot 真机驱动与控制器。

课程 `control.py` 与 `so101_core.py` 不在本仓库内。组员需要从课程资料准备相邻的 `so101_lab_new` 目录；本仓只提交适配代码和 fake 设备测试，不能把 README 中的本机参数当作通用默认值。

在 Windows PowerShell 中配置主环境。

```powershell
cd D:\Learning\HW\Myron\LeRobot\voice_arm_lab
uv python install 3.12
uv sync --frozen --extra voice --extra data --extra hardware
```

离线仿真和网页入口如下。

```powershell
$env:VOICE_ARM_KINEMATICS = 'standalone'
uv run --frozen --extra voice --extra data python -m arm_lab run --layout A "把 A 区的木块搬到 B 区"
uv run --frozen --extra voice --extra data --env-file .env python -m arm_lab serve
```

SenseVoice 权重首次下载需要明确执行。

```powershell
uv run --frozen --extra voice --extra data python -m arm_lab.sensevoice --approve-download
```

交大 DeepSeek 密钥保留在本机 `.env`。音频在本机转写，只把测试文字、必要的场景摘要和提示词发送给校方接口。

## 真机运行入口

真机参数必须按当次设备重新核对。当前机器使用以下入口。

```powershell
cd D:\Learning\HW\Myron\LeRobot\so101_lab_new
.\.venv\Scripts\python.exe control.py `
  --backend real --mode ik --port COM11 `
  --id voice_arm_so101_20261129_b `
  --start-pose current --adopt-held `
  --arm-only-ignore-gripper-status `
  --model-alignment-confirmed
```

本地控制器已补充三个当前姿态入口能力。

- `--adopt-held` 在六轴已保持、目标与实测位置一致时接管现有目标。
- `--arm-only-ignore-gripper-status` 只发送五个臂关节目标，夹爪状态不阻断臂部轨迹。
- 接管时允许最多 2° 的现有目标与实测偏差，随后仍由跟随误差与电机状态监督。

该命令是课程交互式控制入口。当前布局下的 DeepSeek+固定状态机实验入口如下；必须先确认端口、标定、双相机、单个蓝块和参考布局仍有效。

```powershell
cd D:\Learning\HW\Myron\LeRobot\voice_arm_lab
uv run --frozen --env-file .env python -m scripts.run_real_transfer_once prepare `
  --out outputs\hardware\<date>\<run-id>
uv run --frozen python -m scripts.run_real_transfer_once execute `
  --prepared outputs\hardware\<date>\<run-id>\prepared-plan.json
```

`prepare` 才调用一次交大模型；`execute` 不访问模型。`resume` 只接受日志中明确的 `PAUSED_HOLD`，从实时编码器重新计算剩余量，不能用于未知通信结果。真机布局、异常记录和验收见[真机记录](docs/hardware.md)。

## 已完成实验

- 24 段公开真人语音比较 Whisper 与 SenseVoice。SenseVoice 的同批 CER 为 10.67%。
- 100 条规划输入和多轮提示词迭代，验证动作 JSON、追问和控制校验。
- 10 条 SenseVoice→Reasoner→MuJoCo 完整语音链路复测，规范口令版本 10/10 完成预期路由。
- 红、蓝、黄 HSV 检测及公开图像失败分析。
- 新 SO-101 的端口、标定、固定相机、网格定位和当前姿态接管。
- 蓝块上方真机粗悬停。XY 残差 3.13 mm，高度差 28.03 mm。
- 1 次受监督真机抓放：夹持后编码器 FK 实际抬升约 4.40 mm，向后回收实际 X `-48.53 mm`，分两次下降后开爪，双相机和操作者确认蓝块落桌。
- 1 个 DeepSeek+固定代码真机任务：模型只输出一次高层 JSON；状态机从双相机与六轴保持开始，完成闭爪、抬升、`+X 50 mm` 目标搬运、落桌、开爪和退离。两次软件门槛停止均保持负载，修复后从实测状态继续；最终视觉和六轴状态通过。
- 1 个语音真机开发回合：SenseVoice→Reasoner 得到“蓝块向左 10 mm”计划；校正约 25 mm 木块高度后夹持成功，实际抬升约 4.84 mm、水平移动约 7.67 mm 并落桌。该结果从预对准夹口启动且中途恢复过 1 次瞬时状态，不计为零干预成功率。
- 闭环抓取策略离线测试：成功流程、软跟随错误后重规划、第一次抓取失败后降回重抓、通信结果未知不重发、缺少高度证据不报成功，以及从已验证悬停点启动不重发粗移动，共 7/7 通过。
- 本轮新增的真机状态机与执行桥测试 26/26 通过，覆盖任务 JSON 白名单、视觉稳定门、垂直残差边界、真实回执超时、请求幂等、只读接管、动态轨迹超时、静差补偿、渐进闭爪、故障锁存、移动和释放。
- 新增回合组件与实机反例回归；本机完整离线回归已通过，课程控制器相关测试在缺少相邻课程文件的公开克隆中会跳过。最新数量见实验记录。

只运行新增的离线控制流测试：

```powershell
cd D:\Learning\HW\Myron\LeRobot\voice_arm_lab
uv run --frozen python -m unittest tests.test_closed_loop_pick -v
```

各实验的样本、判据和失败原因见[实验与复现](docs/experiments.md)。不同实验的百分比不能相乘为“系统总体准确率”。

最新语音真机回合的可分享结构化摘要见[summary.json](results/real_voice_e2e_20261130/summary.json)。

已定义[10 个回合制语音抓放任务及补充测例](configs/real_voice_e2e.json)，覆盖 10/25/50 mm、前后左右、厘米换算和一次抓取内的“先后移 25 mm、再左移 25 mm”。每句完整执行后再接收下一句；每回合重新找块，场地保持现状。其中 V05 已产生 1 条预对准开发记录，十条锁版正式批次仍未运行，不能把该单例混计为正式成功率。判据见[实验计划](docs/experiments.md#11-回合制语音端到端测试设计)。

## 当前瓶颈与本阶段边界

1. 网格格距 50 mm 为现场可信估计，尚缺量具复测；相机、纸或底座移动后坐标关系需要重做。
2. 课程末端 site 不能完整代表两片指尖，当前像素到基座坐标仍不足以支持任意摆位自动抓取。
3. 静摩擦与关节耦合造成明显命令—实测差异：超时后的恢复阶段有一次 `+8 mm` 请求只增加约 `1.90 mm` 高度并产生约 `-3.19 mm` 的 X 偏移，必须使用稳定后的有限残差修正。
4. 没有力/碰撞传感器；夹持只由编码器滞后、双相机与操作者共同确认。
5. 夹爪与腕转存在瞬时状态和低压历史，真机轨迹必须保留原始故障证据。
6. 当前只有 1 次受监督成功、1 个文字固定任务和 1 个语音预对准开发回合，尚无重复成功率或位置泛化统计。
7. SenseVoice 已接到真机状态机，但最新回合的目标仍预先位于张开的夹口中；从固定相机任意像素自动换算到基座并完成接近仍未验收。

本阶段保留的简化是固定底座、固定相机、单个蓝色 25 mm 木块和已铺设网格纸。任意相机移动、多目标选择、动态障碍和通用物体抓取留待后续。

## 核心文档

- [系统工作流](docs/workflow.md)
- [实验与复现](docs/experiments.md)
- [真机配置与现场记录](docs/hardware.md)

[公开 GitHub 仓库](https://github.com/duanwwww/so101-voice-arm-lab)
