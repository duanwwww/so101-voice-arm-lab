# SO-101 语音与远程视觉控制

## 项目简介

本项目把语音识别、视觉定位、大模型规划和 SO-101 真机控制连接成一条桌面操作流水线。最终目标是让用户通过语音指定木块任务，系统从固定相机画面定位目标，生成结构化动作，计算机器人目标位置并执行抓放。

截至 2026-11-30，项目已完成 **1 次受监督真机“抓住蓝块—抬升—向后回收—下降—释放”回合**。50 mm 回收请求的编码器 FK 实测为 X `-48.53 mm`，最终双相机确认蓝块留在网格纸上，控制器为 `OPEN_HOLD` 且无锁存故障。这证明执行桥在当前固定布局下能完成一次连续搬运，但这次仍包含人工路径确认与画面判断，不能写成无人干预的语音自动抓放，也不能由单次结果推导成功率。

```mermaid
flowchart LR
    A[语音] --> B[SenseVoiceSmall]
    B --> C[中文文本]
    C --> D[DeepSeek Reasoner]
    D --> E[动作 JSON]
    F[固定相机] --> G[OpenCV 颜色与网格定位]
    G --> H[目标坐标]
    E --> I[本地校验与运动学]
    H --> I
    I --> J[课程 SO-101 控制器]
    J --> K[高悬停与图像纠偏]
    K --> L[分步下降/单次闭爪/试抬]
    L --> M[编码器与相机验收]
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
| 真机悬停 | 编码器 FK 终点 `(262.976, -16.988, 34.954)` mm |
| 参考目标 | 示教 TOP 为 `(263.833, -20.003, 6.921)` mm |
| 终点误差 | XY 平面残差 3.13 mm，末端高于 TOP 28.03 mm |
| 保守定位预算 | 约 6.7 mm，小于 25 mm 木块半边 12.5 mm，支持粗悬停 |
| 受监督抓放 | 1/1 回合完成；抬升指令 `+8 mm` 的编码器 FK 实测约 `+4.40 mm`；回收 X 实测 `-48.53 mm`；最终释放成功 |
| 尚未完成 | 通用像素到基座坐标、自动高度闭环、无人监督失败恢复、语音到真机的一键完整回合和重复成功率测试 |

历史实验保留了夹爪和 `wrist_roll` 的瞬时状态与低压记录。本次成功回合又恢复了 1 次夹爪瞬时状态：只有连续两次新采样均清零且夹爪电压恢复到至少 4.5 V 后才继续。最终六轴 `Status=0`、电压 4.8–4.9 V、`Torque_Enable=1`；持续异常仍必须停止。

## 各部分采用的技术

| Part | 技术 | 当前用途 |
| --- | --- | --- |
| 语音转文本 | 本地 SenseVoiceSmall INT8，sherpa-onnx | 将短中文口令转成文本。Whisper Small 仅保留作历史对照。 |
| 文本转指令 | 上海交大“致远一号” `deepseek-reasoner` | 输出动作 JSON 或追问。模型只负责语义与步骤规划。 |
| 视觉定位 | OpenCV、HSV 颜色分割、固定网格单应映射 | 识别红、蓝、黄三种候选颜色；当前真机使用蓝块。 |
| 坐标与运动 | 网格平面定位、一次触点测量、课程 MuJoCo 运动学与 IK | 把蓝块位置转换为机器人目标，并生成分段移动。 |
| 真机执行 | 相邻目录 `so101_lab_new/control.py`、LeRobot 0.6.1 | 从当前姿态接管，限制速度并监督编码器、状态和供电。 |
| 结果确认 | 固定相机、腕部相机与编码器 FK | 腕部画面确认木块—夹口关系，固定画面确认路径与落桌，编码器区分命令值和实际运动。 |
| 连续任务策略 | `arm_lab.closed_loop_pick` 有限状态机 | 有界重观测、视觉小步纠偏、失败重抓和动作结果未知时禁止重发；已通过 fake 设备离线测试。 |
| 真机执行桥 | `scripts/real_task_bridge.py`、课程 `ArmModel/RealController` | 只读接管、幂等请求、最多 50 mm 相对运动、约 5 mm IK 路点、限速关节写入、静差补偿、渐进闭爪与有支撑释放；尚未由高层状态机自动调度。 |

颜色检测代码已经支持 `red`、`blue` 和 `yellow`。颜色可扩展，但新增颜色仍需重新测 HSV 阈值、尺寸过滤和误检率。当前真机坐标标定只对相机、网格纸和底座未移动的布局有效。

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

该命令不是“一键抓取”。它用于受控真机移动与数据采集。真机布局、异常记录和悬停结果见[真机记录](docs/hardware.md)。

## 已完成实验

- 24 段公开真人语音比较 Whisper 与 SenseVoice。SenseVoice 的同批 CER 为 10.67%。
- 100 条规划输入和多轮提示词迭代，验证动作 JSON、追问和控制校验。
- 10 条 SenseVoice→Reasoner→MuJoCo 完整语音链路复测，规范口令版本 10/10 完成预期路由。
- 红、蓝、黄 HSV 检测及公开图像失败分析。
- 新 SO-101 的端口、标定、固定相机、网格定位和当前姿态接管。
- 蓝块上方真机粗悬停。XY 残差 3.13 mm，高度差 28.03 mm。
- 1 次受监督真机抓放：夹持后编码器 FK 实际抬升约 4.40 mm，向后回收实际 X `-48.53 mm`，分两次下降后开爪，双相机和操作者确认蓝块落桌。
- 闭环抓取策略离线测试：成功流程、软跟随错误后重规划、第一次抓取失败后降回重抓、通信结果未知不重发、缺少高度证据不报成功，以及从已验证悬停点启动不重发粗移动，共 7/7 通过。
- 正式真机执行桥相关 fake 总线测试 19/19 通过，覆盖请求幂等、只读接管、静差补偿、渐进闭爪、瞬时状态恢复、故障锁存、移动和释放。
- 当前本机完整离线回归 420/420 通过；其中课程控制器相关测试在缺少相邻课程文件的公开克隆中会跳过。

只运行新增的离线控制流测试：

```powershell
cd D:\Learning\HW\Myron\LeRobot\voice_arm_lab
uv run --frozen python -m unittest tests.test_closed_loop_pick -v
```

各实验的样本、判据和失败原因见[实验与复现](docs/experiments.md)。不同实验的百分比不能相乘为“系统总体准确率”。

## 当前瓶颈与本阶段边界

1. 网格格距 50 mm 为现场可信估计，尚缺量具复测；相机、纸或底座移动后坐标关系需要重做。
2. 课程末端 site 不能完整代表两片指尖，当前像素到基座坐标仍不足以支持任意摆位自动抓取。
3. 静摩擦造成明显命令—实测差异：本次 `+8 mm` 抬升实测约 `+4.40 mm`，下降命令合计 `8 mm` 而 FK 实测约 `2.94 mm`。
4. 没有力/碰撞传感器；夹持只由编码器滞后、双相机与操作者共同确认。
5. 夹爪与腕转存在瞬时状态和低压历史，真机轨迹必须保留原始故障证据。
6. 当前只有 1 次受监督成功，尚无重复成功率、位置泛化或失败自动恢复统计。
7. 语音、规划和仿真链路尚未与真机执行桥整合成一次无人干预的完整回合。

本阶段保留的简化是固定底座、固定相机、单个蓝色 25 mm 木块和已铺设网格纸。任意相机移动、多目标选择、动态障碍和通用物体抓取留待后续。

## 核心文档

- [系统工作流](docs/workflow.md)
- [实验与复现](docs/experiments.md)
- [真机配置与现场记录](docs/hardware.md)

[公开 GitHub 仓库](https://github.com/duanwwww/so101-voice-arm-lab)
