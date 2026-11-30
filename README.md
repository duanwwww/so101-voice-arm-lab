# SO-101 语音与视觉抓放

目标：语音指定蓝色木块的移动方向和距离，程序重新找块、抓取、搬运、放置并归位。采用 SenseVoice → DeepSeek 任务 JSON → OpenCV 定位 → 课程 IK/控制器；模型不直接控制关节。

## 当前状态（2026-11-30）

历史已完成预对准抓放；**任意位置自动抓取尚未通过真机验收**。目前无硬件，最近一轮为离线修复：

- XY 使用 `新目标=旧目标+(IK物理目标−起点实测)`，保留持力偏差；修掉微调时错误撤掉支撑量的问题。
- 撤掉下降/复位必须看见蓝块及逐小步匹配照片的误加限制；腕角先转正，网格检测独立于蓝块。
- 搬运终点锁定为 `物块初始位置+累计位移+工具偏移`，不随试抬漂移；执行结束和物体成功分别报告。

本机 127 项离线回归通过，含真实图像、日志和虚拟硬件完整流程；不能据此声称真机已修好。历史基线：`e411254` 为预对准语音抓放，`f4e5c51` 为自动接近开发流程。

## Clone 后开始工作

需要 Git、uv；以下在 PowerShell 执行。离线开发不需要机械臂、密钥或语音权重。

```powershell
git clone https://github.com/duanwwww/so101-voice-arm-lab.git voice_arm_lab
cd voice_arm_lab
uv python install 3.12
uv sync --frozen
uv run --frozen --no-sync python -m unittest tests.test_tabletop_turn_runtime tests.test_tabletop_evidence tests.test_tabletop_outcome tests.test_tabletop_offline_flow tests.test_tabletop_turn_web tests.test_tabletop_motion_replay -q
uv run --frozen --no-sync python -m scripts.replay_tabletop_evidence --out outputs/replay.json
```

回放所需图片和日志已随仓库提交；报告路径须尚不存在。干净副本完整回归：91 项执行通过，36 项因缺少相邻 `../so101_lab_new/control.py` 与 `so101_core.py` 跳过；回放和仿真通过。课程控制器从课程资料获取，离线视觉与流程开发不依赖它。完整回归命令见 [Astra 接管卡](ASTRA_HANDOFF.md)。

可选离线仿真：

```powershell
$env:VOICE_ARM_KINEMATICS = 'standalone'
uv run --frozen --no-sync python -m arm_lab run --layout A "把 A 区的木块搬到 B 区"
```

## 接下来按此顺序做

1. **视觉与标定（离线）**：从 `tabletop_mapping.py` 和现有回放入手，补不同角度、光照、遮挡的顶面中心标注；比较几何角点定位与当前亮度取点。产出留出样本的毫米误差，不靠放宽阈值通过。retry05 是手遮挡，不能从残片恢复真实顶面。
2. **配置接入（离线）**：把本轮相机、桌面/顶面、工具偏移及抓取参考接入运行配置；目前仍有历史高度、raw 和参考图常量。补独立离桌证据来源；当前 `independent_lift_verified` 未接入，最终可能为 `unverified`。
3. **空爪控制（现场）**：按[校准清单](docs/hardware.md#17-下次到教室重新配置校准与验收清单)重新核对工位，再测 ±X/±Y/±Z，重点复测 XY 掉高及第二段肘/腕不响应。记录请求、目标、实测和外部测量；不以新增停止条件代替修控制。
4. **抓放验收（现场）**：先文字 10 mm，再语音 V01，最后非示教位置和不同朝向。一次示教只确定工具/抓取关系，不为每个位置教轨迹；记录实际位移、离桌、释放和重复成功率。

更换大模型不是当前首要工作：语义规划已有正确记录，先解决几何和执行。需要时再将多模态模型用于疑难画面辅助判断，运动坐标仍由标定和确定性代码计算。

## 代码入口

| 工作 | 入口 |
| --- | --- |
| 本轮状态、复测命令 | [ASTRA_HANDOFF.md](ASTRA_HANDOFF.md) |
| 任务方向、单位、多段目标 | `arm_lab/turn_task.py` |
| 固定相机定位、腕部观察、目标验收 | `arm_lab/tabletop_mapping.py`、`tabletop_evidence.py`、`tabletop_outcome.py` |
| 抓放流程、运动桥 | `arm_lab/tabletop_turn_runtime.py`、`scripts/real_task_bridge.py` |
| 网页与回执 | `scripts/run_tabletop_pipeline.py`、`arm_lab/tabletop_turn_web.py` |
| 原始样本与回放 | `results/offline_tabletop_repair_20261130/`、`scripts/replay_tabletop_evidence.py` |

## 接硬件前

另行准备课程 `so101_lab_new` 目录及其驱动环境；主环境按需 `uv sync --frozen --extra hardware --extra voice`。复制 `.env.example` 为本机 `.env` 后填写交大密钥，首次语音权重下载用 `uv run --frozen --no-sync python -m arm_lab.sensevoice --approve-download`。

真机入口是 `python -m scripts.run_tabletop_pipeline serve`，需显式设置 `--mapping`、`--port`、`--robot-id`、`--course-root`、`--course-python`、双相机 URL 和新 `--out`。默认 `COM11`、旧标定文件、`Z=35/-9/-17.5 mm` 及参考图只属于历史工位，不能直接当新设备配置。当前映射默认指向未提交的现场文件；完成配置前不要启动真机流水线。

详细记录：[校准与现场记录](docs/hardware.md) · [实验结果](docs/experiments.md) · [系统工作流](docs/workflow.md)。
