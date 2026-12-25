# zh-transcribe

面向 **macOS（Apple Silicon）** 与 **AI Agent 工作流** 的本地离线中文音视频转录 CLI。基于阿里开源 FunASR 四组件流水线（`SeACo-Paraformer-Large` + `FSMN-VAD` + `CT-Punc` + `CAM++`）构建，模型预热后 **100% 纯离线零网络请求运行**，默认在音频旁生成结构清晰、检索友好的说话人分离 Markdown 文稿。

## 核心特性

- **多格式直接输入**：支持 `.m4a`、`.mp3`、`.mp4`、`.mov`（macOS 录屏默认格式）、`.wav`、`.aac`、`.flac`，支持单文件、多文件及目录递归批量处理。
- **说话人分离 + 单人极速跳过**：
  - 默认自动声纹聚类，按首次开口顺序归一化为 `说话人 1`、`说话人 2`……支持 `--speakers N` 指定精确人数；
  - 传入 `--speakers 1` 或 `--no-diarize` 时直接跳过 `CAM++` 声纹模型（提速约 25%，避免单人网课或备忘录被误切分）。
- **双层词库与按场景动态挂载**：
  - 默认加载 `~/.config/zh-transcribe/common.txt` 个人常驻专有词库；
  - 内置 **互联网 / AI / 软件研发（`tech`）** 与 **职场办公 / 商业会议（`business`）** 领域词库，通过 `--domain tech,business` 按主题挂载，保持声学热词高信噪比；
  - 支持「普通热词」与「`错词 -> 标准词`」双语法，采用中英混排 ASCII 边界保护与按长度降序的单遍联合正则替换。
- **防误伤命名避让与双指纹幂等缓存**：
  - 若同目录已存在非本工具生成的手写同名 `.md`（如手写会议议程），自动避让输出为 `<文件名>.transcript.md`（即使传 `--force` 也绝不覆盖用户原文档）；
  - 同目录并存 `周会.m4a` 与 `周会.mp4` 时自动补齐扩展名防冲突；
  - 基于「源文件指纹 + 参数词库指纹」双重校验：重复调用毫秒级秒回，修改 `--speakers` / `--hotwords` / `--domain` 或替换音频后自动重跑刷新。
- **Apple Silicon 混合 MPS 加速 + CPU 批处理兜底**：
  - 默认 `--device auto` 在有 MPS 的 Apple Silicon Mac 上自动启用 **混合加速**（`ASR + SPK` 走 MPS GPU，`VAD + Punc` 留 CPU，默认封顶 2 线程消除 OpenMP 争抢），实测 95 分钟会议 **M3 Max 仅 2 分 01 秒（47.3×）、M4 仅 2 分 05 秒（45.7×）**，峰值内存约 2.5 GB；
  - 在屏蔽 Metal 的沙箱或无 MPS 环境下自动无感回退 `cpu`，并绕开 FunASR 默认 `device == "cpu"` 时强制 `batch_size = 0` 的限制，恢复 `batch_size_s=300` 批处理。
- **实时阶段进度回报**：
  - `stderr` 按 `VAD → ASR(+声纹提取) → 标点恢复 → 说话人聚类` 输出纯换行 `[progress]` 日志（含有效语音时长、完成段数/百分比、批次数与耗时），方便 AI Agent 后台监控，`stdout` 始终保持单一合法 JSON。
- **AI Agent 原生契约**：
  - 底层隔离文件描述符 `fd 1`，默认模式下无论成功、缓存命中或异常报错，`stdout` **始终输出单一合法 JSON**；
  - 正文采用**同行紧凑对话式**排版，单次 `rg` / `grep` 命中即可同时获取说话人、时间戳与上下文；
  - 附带标准 [SKILL.md](skill/SKILL.md)，一键挂载至 Antigravity、Codex 及 `.agents` 兼容 Agent。

---

## 环境要求

- **系统与硬件**：macOS（Apple Silicon M1 ~ M4 系列，建议 16 GB+ 统一内存）
- **基础工具**：Homebrew（用于自动或手动安装 `ffmpeg` 与 `uv`）

---

## 快速安装

### 方式一：一键脚本安装（推荐）

自动检查 `ffmpeg` 与 `uv`、使用独立 Python 3.12 环境注册全局 `transcribe` 命令（同时覆盖 `~/.local/bin` 与 `/opt/homebrew/bin`）、初始化 `~/.config/zh-transcribe/`、挂载全局 Agent `SKILL.md` 并预下载约 1.2 GB 本地模型：

```bash
git clone https://github.com/Prrada058/zh-transcribe.git
cd zh-transcribe
./scripts/install_mac.sh
```

> 采用非 editable 独立打包安装，安装完成后移动或删除源码目录不影响全局 `transcribe` 调用。

### 方式二：手动分步安装

```bash
brew install ffmpeg uv
uv tool install --force --python 3.12 .
transcribe --download-models
```

---

## 快速上手

```bash
# 1. 多人技术/商业会议转录（默认在源文件同目录生成同名 .md）
transcribe ~/Downloads/产品周会.m4a --domain tech,business --hotwords "张三,李四,星辰项目"

# 2. 已知双人对话访谈
transcribe ~/Downloads/客户访谈.mp4 --speakers 2 --hotwords "王总,云原生方案"

# 3. 单人网课 / 语音备忘录（跳过声纹聚类，省略说话人前缀）
transcribe ~/Downloads/课程录屏.mov --speakers 1 --domain tech

# 4. 递归批量转录整个文件夹并输出到指定目录
transcribe ~/Downloads/会议录音/ -r -o ~/Documents/会议纪要/ --domain business

# 5. 纯管道预览（单文件直出 Markdown 到 stdout，不写磁盘文件）
transcribe ~/Downloads/语音备忘.m4a --speakers 1 --stdout
```

---

## 命令行参数

```text
transcribe [input_path...] [options]
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `input_path` | 必填（除 `--download-models`） | 音视频文件或目录路径（`.m4a/.mp3/.mp4/.mov/.wav/.aac/.flac`） |
| `-s`, `--speakers N` | 自动检测 | 指定说话人数；`N >= 2` 精确聚类，**`1` 跳过 `CAM++` 声纹模型** |
| `--no-diarize` | `False` | 等价于 `--speakers 1`，关闭说话人分离 |
| `-w`, `--hotwords STR` | 空 | 逗号（`,` 或 `，`）分隔的临时热词，支持 `错词->标准词` 语法 |
| `-d`, `--domain STR` | 空 | 按场景挂载内置领域词库：`tech`、`business`、`tech,business` 或 `all` |
| `-v`, `--vocab FILE` | 空 | 叠加自定义 `.txt` 词库文件（可多次传入） |
| `--no-default-vocab` | `False` | 不加载 `~/.config/zh-transcribe/common.txt` |
| `-o`, `--output-dir DIR` | 源文件同目录 | 自定义 `.md` 输出目录 |
| `-f`, `--force` | `False` | 忽略缓存强制重跑（遇到非本工具手写 `.md` 仍自动避让不覆盖） |
| `-r`, `--recursive` | `False` | 传入目录时递归扫描子目录 |
| `--stdout` | `False` | 单文件管道模式：不落盘，直接向 `stdout` 输出 Markdown 全文 |
| `--device auto\|cpu\|mps` | `auto` | 推理设备：`auto` 在 Apple Silicon 有 MPS 时自动启用混合模式（`ASR/SPK=mps, VAD/Punc=cpu`），无 MPS 时自动回退启用批处理的 `cpu`；也可显式指定 `cpu` 或 `mps`（若 MPS 不可用则自动降级 `cpu`） |
| `--download-models` | `False` | 预下载并校验本地 FunASR 四组件模型，输出 JSON 状态后退出 |
| `-q`, `--quiet` | `False` | 静默 `stderr` 阶段进度日志 |
| `--verbose` | `False` | 在 `stderr` 输出模型加载与详细调试信息 |

### 语义化退出码

- `0`：全部处理成功（含 `transcribed`、`cached`、`empty_speech` 或空目录）
- `1`：命令行参数错误或输入路径不存在
- `2`：部分或全部文件无有效音轨 / `ffmpeg` 解码失败
- `3`：模型加载或运行时异常（如首次未执行 `--download-models` 且处于断网环境）

---

## 输出示例

### 1. 生成的 `.md` 转录文稿

```markdown
---
generator: zh-transcribe
source: /Users/demo/Downloads/产品周会.m4a
source_fingerprint: 48291042:1766547000123456789
config_fingerprint: a94f1c8e3b20
duration: 00:30:42
duration_sec: 1842.5
diarized: true
speakers_count: 2
char_count: 6420
speakers:
- id: 说话人 1
  talk_time_sec: 1120.4
- id: 说话人 2
  talk_time_sec: 645.1
domains:
- tech
- business
transcribed_at: '2026-12-24T12:40:00+08:00'
engine: funasr/seaco-paraformer-large+cam++
---

# 产品周会

**说话人 1** `[00:00:03 - 00:00:38]`：大家早上好，今天我们快速对齐一下下周 Agent 模块的排期。目前 MCP 工具链的联调已经基本闭环了，接下来重点看看上线前的灰度策略和 OKR 验收指标。

**说话人 2** `[00:00:39 - 00:00:41]`：好的，明白。

**说话人 1** `[00:00:42 - 00:01:15]`：后端接口这边的压测昨天已经跑完了，整体延迟在预期范围内。
```

### 2. `stdout` 标准 JSON 返回结构

```json
{
  "ok": true,
  "summary": {
    "total": 1,
    "transcribed": 1,
    "cached": 0,
    "empty_speech": 0,
    "failed": 0
  },
  "results": [
    {
      "input_path": "/Users/demo/Downloads/产品周会.m4a",
      "output_path": "/Users/demo/Downloads/产品周会.md",
      "status": "transcribed",
      "cached": false,
      "collision_avoided": false,
      "duration_sec": 1842.5,
      "speakers_count": 2,
      "char_count": 6420,
      "elapsed_sec": 24.8
    }
  ]
}
```

---

## 性能实测与设备策略

以下数据实测于 **Apple M3 Max（10P + 4E 共 14 核，36 GB）** 与 **Apple M4（4P + 6E 共 10 核，16 GB）**，FunASR 1.4.30 / PyTorch 2.16.0。

### 1. 全量长录音端到端对比（同一段 `01:35:25` 会议录音，含 ffmpeg / 加载 / 写盘）

| 设备 | 模式 | `threads` | 总耗时 | 实时倍速 | 字数 / 说话人 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| M3 Max | `cpu (batch=1)` | `10` | 916.88s（15m17s） | 6.2× | — | 优化前沙箱 CPU 基线 |
| M3 Max | `cpu (batch=on)` | `10` | 484.32s（8m04s） | 11.8× | — | 沙箱 CPU（含 `--domain business`） |
| M3 Max | `mps-hybrid` | `10` | 179.47s（2m59s） | 31.9× | 29,430 / 6 | 多核同步屏障拖慢 |
| M3 Max | `mps-hybrid` | `4` | 129.93s（2m10s） | 44.1× | 29,430 / 6 | 较 2t 慢 `+8.93s` |
| **M3 Max** | **`mps-hybrid`** | **`2`** | **121.00s（2m01s）** | **47.3×** | **29,430 / 6** | **最优，较 10t 提速 1.48×** |
| M4 | `cpu (batch=1)` | `4` | 391.04s（6m31s） | 14.6× | 29,426 / 6 | 优化前默认基线 |
| M4 | `mps-hybrid` | `4` | 132.95s（2m13s） | 43.1× | 29,426 / 8 | 较 2t 慢 `+7.63s`（含热词） |
| **M4** | **`mps-hybrid`** | **`2`** | **125.32s（2m05s）** | **45.7×** | **29,426 / 8** | **最优，较原基线提速 3.12×** |

> 注：M4 与纯 CPU 稿纯文本相似度为 **99.17%**；MPS 浮点微差偶发会导致极短发言在自动聚类时多拆段，已知人数时建议传 `--speakers N`。

### 2. 为什么这么设计

- **`VAD` 与 `Punc` 留 CPU**：M4 5 分钟切片实测中，`FSMN-VAD` 上 MPS 慢约 **15×**（`0.42s → 6.40s`）、`CT-Punc` 慢约 **4×**（`0.55s → 2.24s`），而 `ASR` 在 MPS 上快约 **5.5×**（`13.43s → 2.46s`）。
- **Apple Silicon 默认封顶 `2` 线程**：PyTorch 2.16 在 macOS 上矩阵乘法走 **Apple Accelerate / AMX**，碎算子走 **OpenMP**。线程数过多时两套调度器抢核、同步屏障开销反超计算本身——M3 Max `10t → 2t` 提速 **1.48×**，M4 `4t → 2t` 同样再省 **7.63s**（其中 `CT-Punc` 从 `16.2s` 降至 `11.3s`）。
- **兼容与回退**：适用所有 Apple Silicon（M1–M4，统一内存峰值仅 ~2.5 GB）；Intel Mac 或屏蔽 Metal 的沙箱会自动降级为 `cpu (batch=on)`。若在极少数老机型/系统上遇到 MPS 算子兼容问题，可显式传 `--device cpu`。

> **AI Agent 提示**：沙箱通常会屏蔽 Metal/MPS，导致只能走 CPU 回退（慢 2–4 倍）。在 macOS 上调用 `transcribe` 时建议**主动向用户申请沙箱外权限运行**以启用 GPU 加速。

---

## 自定义词库维护

首次运行后会自动创建 `~/.config/zh-transcribe/common.txt`，日常可随时向该文件追加常用人名、团队名或纠错规则（即时生效，且会自动触发新任务缓存更新）：

```text
# 1. 普通专有热词（≤10 个汉字或 ≤15 个无空格英文字母，注入 SeACo 偏置解码器）
星辰项目
通义千问

# 2. 错词/变体 -> 标准词（后处理单遍安全替换；合格目标词同步注入声学热词）
chat gpt -> ChatGPT
claude code -> Claude Code
o k r -> OKR
```

环境变量支持：
- `ZH_TRANSCRIBE_CONFIG_DIR`：自定义用户配置目录（默认 `~/.config/zh-transcribe`）
- `ZH_TRANSCRIBE_MODEL_DIR`：自定义本地模型缓存根目录（默认读取 `$MODELSCOPE_CACHE` 或 `~/.cache/modelscope`）
- `ZH_TRANSCRIBE_CPU_BATCH`：设为 `0` 可关闭 CPU 批处理补丁（默认启用）
- `ZH_TRANSCRIBE_THREADS`：正整数，手动覆盖 PyTorch/OpenMP CPU 线程数（Apple Silicon 默认自动封顶为 `2`）
- `NUMBA_CACHE_DIR`：可选；未设置时自动探测首个可写目录（`~/.cache/zh-transcribe/numba` → `$TMPDIR` → `/tmp`），避免只读沙箱下说话人聚类失败

---

## 项目结构与测试

```text
.
├── pyproject.toml
├── scripts/
│   └── install_mac.sh            # macOS 一键安装、Skill 挂载与模型预热脚本
├── skill/
│   └── SKILL.md                  # AI Agent 技能调用规范
├── src/zh_transcribe/
│   ├── audio.py                  # ffprobe 探测与 ffmpeg 16kHz 单声道转码
│   ├── cache.py                  # 手写文档冲突避让与双指纹幂等缓存
│   ├── cli.py                    # CLI 参数解析、退出码与 JSON I/O 契约
│   ├── engine.py                 # 纯离线模型加载、stdout fd 隔离与推理引擎
│   ├── formatter.py              # 说话人重编号、句末优先分段与紧凑 Markdown 渲染
│   ├── vocab.py                  # 词库挂载、热词提纯与单遍联合正则替换
│   └── vocab_data/               # 内置模板与 tech / business 领域词库
└── tests/
    └── test_core.py              # 核心词库、缓存避让与排版单元测试
```

运行单元测试：

```bash
python3 -m unittest discover -s tests -v
```
