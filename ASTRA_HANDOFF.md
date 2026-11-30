# Astra 接管卡（2026-11-30）

目标：修好任意新位置蓝块的自动抓放，先离线、再现场复测。当前没有硬件可用，8783 本轮服务已停止；历史电机状态不能视为现在仍有效。

## 已修与证据

- XY 目标保留持力偏差：`goal_new=goal_old+(q_IK−q_actual)`。retry04 肘关节原应 +2 raw，旧程序却写 +53 raw；原始读数已内嵌在 `tests/test_tabletop_motion_replay.py`。
- 撤回过度视觉阻断；下降/复位不要求蓝块可见，网格角度独立提取，腕部先转正。新图保存 PNG。
- 搬运基准锁定原物块目标；缺图不能冒充夹持证据，`execution_completed` 与 `task_success_verified` 分开。
- 本机 127 项离线回归通过。常量偏差假总线的两段 FK 误差为 0.189/0.416 mm，仅证明软件换算；第二段实机肘/腕不响应仍待查。retry05 初始定位失败来自人手遮挡，未抓放。

## 立即开始

先执行 [README 的 clone/安装/回放命令](README.md#clone-后开始工作)。完整回归：

```powershell
uv run --frozen --no-sync python -m unittest tests.test_hold_session_v2_local tests.test_tabletop_turn_runtime tests.test_tabletop_motion_replay tests.test_tabletop_offline_flow tests.test_tabletop_evidence tests.test_tabletop_outcome tests.test_real_transfer_once tests.test_tabletop_mapping tests.test_tabletop_turn_web tests.test_locked_case_runner tests.test_real_voice_turn_once -q
```

干净副本执行此命令：91 项通过、36 项因缺少相邻课程 `control.py/so101_core.py` 跳过，不算通过真机控制。公开回放样本在 `results/offline_tabletop_repair_20261130/` 和 `results/real_voice_e2e_20261130/`；`outputs/`、密钥、权重、现场标定不随 clone 提供。

## 下一步

1. **离线视觉**：标注现有及新增角度/光照样本，改进顶面几何定位；分别报告取点误差、映射误差，遮挡不强行取点。
2. **离线配置**：接入本轮相机/桌面/工具标定与抓取参考，替换历史常量；补独立离桌证据。现有旧映射不确定度 6 mm，不能通过 5 mm 总误差验收。
3. **现场控制**：按 [hardware.md 第 17 节](docs/hardware.md#17-下次到教室重新配置校准与验收清单)校准，先空爪验证差量补偿、XY 保高和肘/腕响应，再测抓放。
4. **完整验收**：文字 → 语音 V01（前移 10 mm）→ 非示教位置/朝向。逐阶段记录接近、下降、对齐、夹持离桌、搬运、放置、归位及实际位移。

继续使用课程 `ArmModel/RealController`；修定位和执行根因，不再堆停止/重试。尚无独立离桌证据提供者，因此流程走完可能是 `unverified`。历史预对准入口 `scripts.run_real_voice_turn_once` 保留，不能冒充任意摆位流程。
