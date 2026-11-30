# Astra 接管提示卡（2026-11-30 12:31）

## 当前目标

继续调试并真机完成 V01：复用已有语音“把蓝色木块向前移动 1 厘米”，走完整链路
`SenseVoice → SJTU DeepSeek → 固定/腕部视觉 → SO-101 抓取 → +X 10 mm → 放置 → 复位`。

不要把“程序 completed”当成功。必须按文末递进清单，以编码器、夹爪接触/抬升证据和最终固定相机木块位移共同判定。

## 现场与进程状态

- 项目：`D:\Learning\HW\Myron\LeRobot\voice_arm_lab`
- 机械臂：SO-101 follower，`COM11`，ID `voice_arm_so101_20261129_b`
- 流水线网页 `8783` 已停止；不要接着写旧进程，修改后重新启动。
- 固定相机预期为 `http://127.0.0.1:8782/stream.mjpg`。
- 腕部相机预期为 `http://127.0.0.1:8780/stream.mjpg`。
- 机械臂最后为开爪、空载、六轴保持；最后可靠 FK 约 `[224.55, -4.65, 33.47] mm`。
- 上一轮没有闭爪，蓝色木块没有被搬动。
- SJTU Key 只在被 Git 忽略的 `.env`，不得打印或写入文档/日志。

## 本轮已经修复

1. `move_z` 的 IK 回退序列改为 `6.25 → 5 → 3 mm`，适配当前姿态的种子敏感问题。
2. `recover_known_body_hold` 从新鲜编码器反馈开始插值，不再从越界的旧 goal 开始。
3. 所有笛卡尔动作要求编码器 FK 终点误差 `≤5 mm`；水平动作另要求 Z 漂移 `≤3 mm`。
4. 低位 `refined-hover` 恢复 1 倍速；高位空爪粗下降、粗定位和复位保留 2 倍速。
5. 85 项针对性回归测试已通过。

## 上一次真机结果与根因

运行目录：
`outputs/hardware/20261130/original-pipeline-retry-04/1b7826df-6a2b-4a34-a77b-dc3937cd3a56`

- 语音转写和 DeepSeek JSON 正确：`+X 10 mm`。
- 成功接管、下降到工作高度，固定相机粗定位误差约 `3.8 mm`。
- 旧执行回执只等“关节目标斜坡写完”，未等真实编码器到位：
  - 请求 `[-0.28, -4.24, 0] mm`，实际 `[-4.20, -1.75, -5.34] mm`，终点误差 `7.05 mm`。
  - 请求 `[+3.91, -2.49, 0] mm`，实际 `[-7.02, +0.10, -11.70] mm`，终点误差 `16.22 mm`。
- 因此低位 XY 精调越调越低，未进入闭爪。上面的严格终点回执就是针对该根因的修复。

## 接管后先执行

```powershell
cd D:\Learning\HW\Myron\LeRobot\voice_arm_lab
uv run --frozen python -m unittest tests.test_hold_session_v2_local tests.test_tabletop_turn_runtime tests.test_real_transfer_once tests.test_tabletop_mapping tests.test_tabletop_turn_web tests.test_locked_case_runner -q
uv run --frozen --env-file .env python -m scripts.run_tabletop_pipeline serve --out outputs/hardware/20261130/original-pipeline-retry-05
```

在另一个终端复用同一段真实语音：

```powershell
curl.exe -sS -X POST -F "case_id=V01" -F "audio=@outputs/hardware/20261130/original-pipeline-manual/76200122-e315-4be4-9081-ec76e04e2243/input.audio;type=audio/webm" http://127.0.0.1:8783/api/turn
```

监控：

```powershell
curl.exe -sS http://127.0.0.1:8783/api/state
```

不要并发发送第二条运动。若仍失败，先读新回合的 `pipeline/turn.json` 和对应 `bridge-*.json`；不要放宽 IK/标定关节范围，也不要重新引入低位二倍速。

## 每次实验结束必须这样汇报

- [ ] 接管机械臂
- [ ] 成功移动到目标木块上方
- [ ] 成功下降高度
- [ ] 成功对齐
- [ ] 成功夹住并抬升
- [ ] 成功携带木块移动
- [ ] 成功放置木块
- [ ] 成功完成任务

这些项目是递进关系：前一项失败，后续项全部不勾选。每个勾选项附一条关键数值或视觉证据。
