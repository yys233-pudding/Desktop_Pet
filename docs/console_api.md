# PC 控制台 — 架构与 API 契约（v1.0）

> 本文件是控制台开发的**唯一契约基准**。后端路由、前端页面、集成挂钩都以此为准。
> 对应《PC控制台功能清单.docx》批次 0–3 中 LLM 组负责的全部条目。

## 1. 架构与文件职责

```
浏览器 http://<PC_IP>:8001/app
        │  (2s 轮询 GET；POST 带 X-Pet-Secret)
        ▼
pc/server.py          既有 FastAPI 主服务（8001）。include console 路由；
                      在融合/决策/聊天路径上调用 console_state 挂钩与门控
pc/console.py         APIRouter：全部 /app/* 端点（本文件 §3）
                      ⚠ 禁止在模块顶层 import pc.server（循环导入）；
                      handler 内部 `from pc import server as srv` 延迟导入
pc/console_state.py   状态与策略层：设置持久化 / 决策环形缓冲 / 冷却 / DND /
                      人格预设 / 情绪与使用历史 JSONL / LLM 指标 / 日志缓冲。
                      不 import 任何 pc.* 模块（依赖方向：server、console → console_state）
pc/static/console.html 单文件深色仪表盘（无外部 CDN，全部内联）
data/                 运行时数据目录（gitignore）：settings.json、decisions.jsonl、
                      emotion_history.jsonl、usage_history.jsonl
```

认证沿用既有中间件：**GET 一律豁免（只读演示）；POST 必须带 `X-Pet-Secret`**。
页面首次 POST 收到 401 时弹窗输入密钥，存 localStorage（键名 `pet_secret`），后续 POST 自动附带。

## 2. Settings 结构（data/settings.json）

```json
{
  "move_enabled": true,
  "camera_enabled": true,
  "voice_enabled": true,
  "sit_thresholds_min": {"gentle": 30, "firm": 60, "urgent": 90},
  "reminder_cooldown_min": 10,
  "dnd": {"scheduled": false, "start": "23:00", "end": "07:00", "until_ts": 0},
  "persona": {"preset": "gentle", "pet_name": "Tommy"},
  "tts": {"voice": "", "rate": ""}
}
```

校验规则（`console_state.update_settings` 内实现）：
- 三开关强制 bool；
- `sit_thresholds_min` 各值 clamp 到 5–240 且吸附到 5 的倍数（对应 `_decision_signature` 300s 分桶），升序排序后依次赋给 gentle/firm/urgent；
- `reminder_cooldown_min` clamp 0–120；
- `dnd.start/end` 必须 `HH:MM`；`until_ts` 为 epoch 秒；
- `persona.preset` ∈ {gentle, coach, buddy}；`pet_name` ≤ 20 字符；
- `tts.rate` 为空或匹配 `^[+-]\d{1,3}%$`（edge-tts 格式），`tts.voice` ≤ 60 字符。

**门控语义**（B1/C2，服务器端真实拦截）：
- `move_enabled=false` → 移动工具（move_*/turn_*）与 `/app/control` 的移动动作返回被拦截；`stop`、`emergency_stop` **永远放行**；
- `camera_enabled=false` → `_build_fusion_state` 中 emotion 固定为 `{"emotion":"neutral","confidence":0,"face_detected":false}`（不把摄像头数据交给 LLM）；
- `voice_enabled=false` → `/voice`、`/transcribe`、`/app/say` 返回 403 `voice disabled`；`_play_action_on_pi` 直接跳过；
- DND 生效（`until_ts` 未来 或 `scheduled` 且当前时间在窗口内，窗口可跨午夜）→ **传感器路径跳过 LLM 决策**（除非 `edge_danger=true`，紧急路径永远放行）。用户主动操作（文字聊天、遥控、替它说话）不受 DND 影响。

## 3. /app/* 端点契约（全部由 pc/console.py 提供）

| 方法 | 路径 | 认证 | 说明 |
|---|---|---|---|
| GET | `/app` | 无 | 返回 `pc/static/console.html`（text/html） |
| GET | `/app/state` | 无 | 状态总览（A1），见下 |
| GET | `/app/settings` | 无 | `{"settings": {...}, "personas": {"gentle": {"label": "温柔陪伴"}, ...}, "dnd_active": bool}` |
| POST | `/app/settings` | 密钥 | body=settings 的**部分补丁**（深合并）。特殊键 `{"dnd_snooze_min": 60}` 表示"勿扰 N 分钟"（设 until_ts=now+N*60；传 0 取消）。返回 `{"code":200,"settings":{...}}`；非法值 400 |
| GET | `/app/decisions?limit=50` | 无 | `{"decisions":[记录,...]}` 新的在前 |
| GET | `/app/chat` | 无 | `{"history":[{"role","content",...},...]}`（读 server._chat_history） |
| POST | `/app/chat/clear` | 密钥 | 清空历史+文件，`{"code":200}` |
| POST | `/app/say` | 密钥 | `{"text": "...", "tone": "friendly"}` 或 `{"preset": "sit_60"}`（preset 用 tools 的 12 个 key，文本取 `_VOICE_TEXT`/动态久坐文本）。voice 门控生效。转发 Pi `/speak`（附 settings.tts 的 voice/rate，非空才带）。返回 `{"code":200,"msg":"ok"}` 或 502/403 |
| POST | `/app/control` | 密钥 | `{"action":"forward"\|"backward"\|"left"\|"right"\|"stop"\|"emergency_stop", "duration":2.0, "speed":0.5}`。移动受 move 门控；stop/emergency_stop 永远放行。转发 Pi `/move` 或 `/stop`。另支持 B4 表情：`{"action":"expression","type":"happy"\|"sad"\|"angry"\|"neutral"\|"tired"\|"warning"}` → 转发 Pi `/set_expression`（不受 move 门控）。记录一条 `source="manual"` 决策（tool=手动动作） |
| POST | `/app/simulate` | 密钥 | E1 模拟注入，见下 |
| GET | `/app/emotion/history?hours=24` | 无 | `{"points":[{"ts","emotion","confidence","face_detected"},...]}`（≤2000 点） |
| GET | `/app/usage` | 无 | `{"per_app": {"VSCode": 分钟,...}, "timeline":[{"ts","app","continuous_s","today_total_s"},...], "today_total_min": 数}` |
| GET | `/app/metrics` | 无 | F1：`{"calls","failures","avg_latency_ms","prompt_tokens","completion_tokens","by_kind":{...},"last_error","last_ok_ts"}` |
| GET | `/app/effect` | 无 | D2：`{"total","responded","rate","window_min":5,"events":[{"ts","key","responded","response_type","elapsed_s"},...]}` |
| GET | `/app/logs?limit=200` | 无 | `{"lines":["10:00:01 INFO ...",...]}` 旧→新 |
| POST | `/app/health/run` | 密钥 | A6：`{"checks":[{"name":"pi","ok":true,"detail":"...","latency_ms":12},...]}`，检查项：`pi`（GET PI_BASE/ 超时3s）、`llm`（最小 invoke 超时10s）、`tts`（edge-tts/pyttsx3 可导入）、`env`（OPENAI_API_KEY/OPENAI_BASE_URL/PET_SECRET 非默认/PI_BASE_URL 检查） |
| POST | `/app/report` | 密钥 | D3：`{"period":"today"\|"week"}` → 用使用/情绪/决策统计喂 LLM，以当前人格口吻生成中文总结 `{"code":200,"report":"..."}`（在 `srv._agent_lock` 内 to_thread 调用，超时 30s） |
| GET | `/app/export/{kind}` | 无 | D4：`kind ∈ decisions\|emotion\|usage\|chat`，返回 `text/csv`（UTF-8 BOM，Excel 友好），`Content-Disposition: attachment` |
| POST | `/voice` | 密钥 | （既有端点）B6 文字聊天直接用它 |

### GET /app/state 响应

```json
{
  "ts": 1755672000.0,
  "pi_online": true,  "pi_age_s": 2.1,
  "pc_online": true,  "pc_age_s": 4.0,
  "llm": {"ok": true, "last_ok_ts": 1755671990.0, "last_error": null},
  "fusion": { ...与喂给 LLM 的融合状态同构，可为 null... },
  "gates": {"move": true, "camera": true, "voice": true},
  "dnd_active": false,
  "settings": { ...完整 settings... }
}
```

`pi_online` = 最近一次 `/pi/upload` 距今 < 15s；`pc_online` = 最近一次 `/pc/upload` 距今 < 30s（server 需记录 `_pi_last_ts/_pc_last_ts`）。`llm` 来自 metrics。

### POST /app/simulate（E1）

请求（全部可选，缺省用安静默认值）：
```json
{
  "emotion": "sad", "confidence": 0.9, "face_detected": true,
  "edge_danger": false, "obstacle_detected": false,
  "current_app": "YouTube", "continuous_minutes": 65, "today_minutes": 240,
  "user_speaking": false
}
```
行为：构造合法 PiData/PCData 写入 `srv._pi_state/_pc_state`，**将 `srv._last_signature` 置 None**（强制触发），调用 `await srv._handle_fusion(source="simulate")`，透传其返回（含 `fusion_state` 与 `action`）。决策记录 `source="simulate"`。

### 决策记录结构（环形缓冲 50 条 + decisions.jsonl 全量）

```json
{
  "id": 17, "ts": 1755672000.0,
  "source": "sensor" | "chat" | "simulate" | "manual",
  "trigger": "emotion=sad(0.90) app=YouTube sit=65min",
  "tool": "play_voice", "args": {"message": "sit_60"},
  "result": "You've been sitting for an hour...",
  "speak_text": "",
  "path": ["llm", "play_voice", "llm"],
  "latency_ms": 1834,
  "suppressed": false, "suppress_reason": "",
  "note": ""
}
```
`path` 是 E2 状态机可视化的数据源（llm 节点与工具节点交替出现的实际执行路径）。
被冷却拦截的提醒也记录，`suppressed=true`、`suppress_reason="cooldown sit_60 (412s left)"`，且**不播报**。
`source="chat"` 时 `trigger` 为 `用户说: "..."`。

## 4. console_state 公共 API（已实现，勿改签名）

见 `pc/console_state.py` 模块 docstring 与各函数 docstring。集成方需要用到的：

- 设置/门控：`get_settings()` `update_settings(patch)` `dnd_snooze(minutes)`
  `is_move_enabled()` `is_camera_enabled()` `is_voice_enabled()` `is_dnd_active()`
  `on_settings_change(cb)`（server 注册：设置变更 → `_last_signature=None`）
- 人格/阈值→prompt：`get_prompt_vars()` 返回
  `{pet_name, persona_label, persona_style, t_gentle_min/s, t_firm_min/s, t_urgent_min/s}`；
  `sit_voice_text(key)` 给 `play_voice` 的 sit_30/60/90 生成与当前阈值一致的播报文本
- 决策：`record_decision(source, fusion, action, latency_ms, note, suppressed, suppress_reason)`
  `get_decisions(limit)`；提醒冷却+效果登记一体：`gate_reminder(action, usage)` → `(allowed, reason)`
  （**仅 sensor/simulate 路径调用**；chat/manual 用户主动，不冷却）
- 历史：`record_emotion(emotion_dict)`（pi upload 时调）`get_emotion_history(hours, max_points)`
  `record_usage(usage_dict, per_app)`（pc upload 时调）`get_usage_today()` `observe_usage(usage_dict)`（D2 评估，pc upload 时调）`get_effect_stats()`
- 指标：`record_llm_call(kind, latency_ms, ok, usage, error)`（agent.py 的 llm 节点内调，kind ∈ sensor/chat/report/health）`get_metrics()`
- 日志：`install_log_buffer()`（server 启动时调一次）`get_logs(limit)`
- 导出：`export_csv(kind)` → `(filename, csv_text)`，kind ∈ decisions/emotion/usage

## 5. 前端页面要求（pc/static/console.html）

- 单文件、无外部请求（CSS/JS/图标全内联；图表手写 SVG）；深色仪表盘风格，适合投屏；中文 UI。
- 顶栏：宠物名 + Pi/PC/LLM 三颗在线指示灯 + DND 徽标 + 密钥状态。
- Tab：**总览**(A1 状态卡片+最近决策) / **决策流水**(A2，含 suppressed 灰显) / **聊天**(B6 发送框+A3 历史/清空/导出) / **控制**(B2 大红急停、B3 方向盘+速度滑块、B4 六表情按钮、B5 文本朗读+12 预设快捷键) / **设置**(B1 三开关、C1 阈值滑块+冷却、C2 勿扰时段+勿扰1小时、C3 人格单选+宠物名、B8 音色/语速) / **数据**(D1 使用图表、A5 情绪曲线、D2 响应率、F1 指标、D3 生成日报/周报按钮+朗读、D4 导出) / **演示**(E1 注入面板、E3 一键演示脚本、E2 状态机图) / **系统**(A6 一键自检、A7 日志)。
- 轮询：可见 Tab 相关接口 2s（state/decisions），数据图表 10s，日志 5s；页面隐藏时暂停。
- E2：SVG 画 START→llm⇄tools→END 拓扑，取最新决策的 `path` 高亮实际路径与工具名。
- E3 一键演示：JS 顺序执行 打招呼(/app/say preset=welcome) → 久坐(/app/simulate continuous_minutes=95) → 情绪安抚(/app/simulate emotion=sad) → 紧急停止(/app/simulate edge_danger=true)，步骤间等上一步返回+2s，进度可视。
- 所有 POST 失败弹 toast；401 触发密钥弹窗。

## 6. 明确不做 / 延后

- A4 相机预览（等 Vision 组 JPEG 接口）、B7 区域限位（批次3有余力）、F2 原生壳、C4 应用分类、WebSocket、数据库、账号系统。
- 隐私：数据仅存本地 `data/`；导出必须用户手动点击；页面页脚注明。
