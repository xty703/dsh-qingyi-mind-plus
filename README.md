# dsh-qingyi-mind（升级版清漪 · 自用魔改增强版）

> **声明**：本项目是基于开源项目 [Theflowyears/QingyiPersonal](https://github.com/Theflowyears/QingyiPersonal) 核心记忆引擎提取并深度魔改增强的 **DSH（Cordis）记忆与心智插件**。
> **定位**：个人自用魔改分享，**随缘同步、不承诺长期 SLA 维护**；欢迎按需 Fork 或二开。

---

## 为什么做这版魔改？

在给 AI 搭长期记忆系统时，常见方案往往会陷入两个极端：要么靠后台反复调 LLM 做归纳/整理/两跳展开，**隐藏 Token 费用高、延迟大**；要么纯靠传统关键词或时间倒序截断，**聊久了老记忆沉底、换个说法就搜不到**。

这版升级版清漪只盯一个目标：**零云端额外费用 + 单步直出 + 极简可审计**。

- **零额外 LLM API 费用**：检索 0 次 LLM、写入 0 次 LLM、整理 0 次 LLM，也没有「先给标题卡再二次工具展开」的两跳往返上下文重发开销。
- **单步直出、极简轻量**：核心代码不到 40 个文件，Node.js 桥接层 **零第三方 npm 依赖**；Python 侧常驻单一 stdio NDJSON worker，异常自动静默降级（Fail-Open），绝不卡死主对话。
- **本地 23.4 MB 语义向量 + 零正文旁路索引**：只用一个 23.4 MB 的量化中文模型（`bge-small-zh-v1.5` INT8 ONNX），离线单条检索均耗约 **57 ms**；旁路库 `vectors.sqlite` **严格不存任何聊天正文或事实正文**，仅存向量与引用 ID。

---

## 核心特性

1. **P0 多词命中优先排序（`engine/qingyi_core/self_model.py`）**
   - 零改表，将底层粗筛从纯时间截断（`ORDER BY last_ts DESC LIMIT ?`）升级为按查询词命中数优先、时间次之排序，彻底抹平「新近记录霸榜、老记忆被截断」的断崖问题。
2. **P1 向量救回 `belief` 回流词法重算 + RRF 多路融合（`engine/qingyi_core/memory_runtime.py`）**
   - 仅将语义向量路救回的精炼 `belief` 条目回流词法池重算，再与词法/实体/时间分做 RRF 融合，既保住老事实不被双路近窗碾压，又避免冗长多轮聊窗挤占前排席位。
3. **CRAG 保守低置信弃权门控（`engine/qingyi_core/memory_runtime.py`）**
   - 对纯寒暄、无实体命中且低向量相似度的查询主动 `abstain` 弃权返回空线索，宁缺毋滥，绝不强行凑满 Top-4 无关老聊天污染上下文。
4. **同会话防复读冷却（Anti-Repeat）**
   - 在常驻 worker 内存态维护同会话近期已注入片段冷却窗口（绝不写库），避免同一场对话里连续几轮反复注入同一条旧事。
5. **事件溯源 + 单一写入者 + `mind_explain` 因果查账**
   - 原始 `event` 表永不覆写；上层 `belief` / `commitment` / `goal` 统一经 `cognition_writer` 单一写入者校验落账，修订历史走 `invalidation_dag` 派生失效图。
   - 内置 **`mind_explain` 因果溯源查账接口**：可一键追查任意记忆/信念的当前结论、历史修订原因、逐字原话出处与原始事件时间，并天然预留给外部可视化记忆面板做二次开发。
6. **紧凑 `<心智>` 注入 + 承诺注意力 + 情绪动力学表达门**
   - 默认 `maxChars: 1500`（记忆线索 + 未完成承诺/目标 + 1 行克制语气底色），不臃肿、不抢戏。

---

## `hive-memory-bench` 实测数据与对比

以下数据全部来自开源记忆评测集 [FuRongJun-1999/hive-memory-bench](https://github.com/FuRongJun-1999/hive-memory-bench) 的本地隔离沙盒实测（未修改评测题库与判分脚本）。

### 1. 官方 552 多跳主榜同尺对比

评测口径：100% 对齐 `hive-memory-bench` 主榜统一尺度（单断言 / `deepseek-chat` / `temperature=0` / `max_tokens=16` / 官方 `run_rubric.py` 中性提示词 / 机械判分，552/552 有效题）。

| 条件 | 平衡准确率 | φ (MCC) | 认出真 (TPR) | 认出假 (TNR) | 平均材料字数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **升级版清漪（dsh-qingyi-mind）· 单跳 top-1** | **88.2%** | **0.766** | **85.1%** | **91.3%** | **2,668** |
| 只给所引章节（上限锚） | 87.7% | 0.754 | 85.9% | 89.5% | 2,670 |
| dsh-memu-memory 1.3.1（两跳·章节） | 87.3% | 0.747 | 86.2% | 88.4% | 5,384 |
| dsh-memu-memory 1.3.1（两跳·top-1 章） | 87.3% | 0.747 | 85.1% | 89.5% | 2,663 |
| dsh-memory（灵枢）0.10.0 · top-3 | 86.4% | 0.730 | 83.0% | 89.9% | 5,302 |
| dsh-memory（灵枢）0.10.0 · top-1 | 85.9% | 0.719 | 82.6% | 89.1% | 2,714 |
| surfcore 0.8.6 | 82.8% | 0.656 | 81.2% | 84.4% | 25,251 |
| OpenViking 0.4.22 | 76.6% | 0.556 | 62.3% | 90.9% | 25,484 |
| 千问 RAG（qwen3-embedding-4b） | 69.6% | 0.448 | 45.3% | 93.8% | 9,727 |
| 不给材料（下界） | 50.0% | 0.000 | 0.0% | 100.0% | 0 |

> 升级版清漪在该 552 题集上的检索层命中率为 **Hit@1 = 97.28%（537/552）**、**Hit@3 = 99.82%（551/552）**，离线检索均耗 **57.0 ms/条**。

### 2. 全量 1,028 条断言检索层 A/B（Baseline vs P0+P1）

| 数据集（条数） | 模式 | 版本 | Hit@1 | Δ Hit@1 | Hit@3 | Hit@5 | MRR | Avg (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (1028)** | `Vector=0`（纯词法） | Baseline | 49.42% | — | 55.16% | 55.74% | 0.5227 | 25.32 |
| **Overall (1028)** | `Vector=0`（纯词法） | **Patched (P0+P1)** | **93.00%** | **+43.58 pp** | **98.25%** | **98.83%** | **0.9557** | 30.20 |
| **Overall (1028)** | `Vector=1`（+23M向量） | Baseline | 52.14% | — | 64.69% | 84.82% | 0.6248 | 56.65 |
| **Overall (1028)** | `Vector=1`（+23M向量） | **Patched (P0+P1)** | **95.04%** | **+42.90 pp** | **98.83%** | **99.32%** | **0.9689** | 61.73 |

> 即使不装任何 ONNX 向量模型（`Vector=0` 纯词法模式），单靠 P0+P1 也能达到 **93.00% Hit@1 / 98.25% Hit@3**，平均耗时仅 **30.20 ms**。

---

## 目录结构

```text
.
├── index.js                         # DSH Cordis 插件主入口（生命周期钩子 + 4 个工具注册）
├── client.js                        # 常驻 Python stdio NDJSON worker 客户端（带超时与 Fail-Open）
├── package.json                     # 插件元信息与 DSH bundle 声明
├── cordis.patch.yml                 # DSH profile 挂载补丁（默认使用相对占位路径）
├── cordis.patch.yml.example         # 带完整注释的配置模板
├── engine/
│   ├── worker.py                    # Python 常驻 NDJSON 进程入口
│   ├── mind_service.py              # 引擎外观：入账、检索编排、防复读冷却、<心智> 格式化
│   ├── build_vector_index.py        # 旁路向量索引全量初始化 / 增量同步 CLI
│   └── qingyi_core/                 # 核心算法模块（单一写入者 / Ripple / RRF / 向量 / 情绪 / 因果）
│       ├── self_model.py            # 认知账本单一写入者 + P0 多词命中初筛
│       ├── memory_runtime.py        # RRF 双路融合 + P1 精调回流 + CRAG 弃权门控
│       ├── vector_index.py          # 本地 ONNX 向量引擎 + 零正文 vectors.sqlite 旁路索引
│       ├── claim_provenance.py      # 逐字原话出处与因果证据链
│       ├── invalidation_dag.py      # 派生失效 DAG
│       ├── persona_dict.txt.example # 自定义分词词典模板（保护人名/宠物名/梗词不被切碎）
│       └── ...
└── tests/                           # 隔离单元测试（全在临时目录运行，零线上依赖）
```

---

## 快速安装与配置

### 1. 环境准备

- **Node.js**：≥ 20（DSH 宿主自带，本插件 **无需 `npm install`**）
- **Python**：3.10+（推荐 3.12）
  - 零外部依赖核心模式（纯词法 + Ripple）：**纯 Python 标准库即可运行**，无需额外 `pip install`（可选安装 `jieba` 提升中文分词精度）
  - 开启本地语义向量（推荐）：安装可选依赖 `pip install -r requirements-optional.txt`（即 `numpy`、`onnxruntime`、`jieba`；内置纯 Python BERT WordPiece 分词器，**无需** `tokenizers`）

### 2. 下载本地轻量中文向量模型（可选，约 23.4 MB）

将 `bge-small-zh-v1.5` 的量化 ONNX 文件（`onnx/model_quantized.onnx` 或根目录 `model_quantized.onnx`，以及 `vocab.txt` 与可选 `config.json`）放到插件目录下的 `models/bge-small-zh/`，或通过环境变量指定路径：

```bash
# 指定本地 ONNX 模型目录（不设则默认读取 <插件目录>/models/bge-small-zh）
export QINGYI_VECTOR_MODEL_DIR=/path/to/bge-small-zh

# 如需临时关闭向量路、仅走纯词法模式：
export QINGYI_VECTOR_ENABLED=0
```

> 若未放置模型文件或缺少 `onnxruntime`，插件会自动静默降级为纯词法检索，不会报错中断对话。

### 3. 配置并挂载到 DSH

参考 `cordis.patch.yml.example` 修改 `cordis.patch.yml` 中的 `dbPath` 与 `scopeCwd`（`scopeCwd` 留空则对所有工作区生效）：

```yaml
- insert:
    - id: qingyi-mind
      name: 'dsh-qingyi-mind'
      config:
        enabled: true
        scopeCwd: ''
        sessionScope: 'private:default'
        dbPath: './data/mind.sqlite'
        includeEmotion: true
        recallBudget: 4
        attentionBudget: 4
        maxChars: 1500
        order: 902
```

如需保护角色名、自定义称呼或专有梗词不被分词切碎，可将 `engine/qingyi_core/persona_dict.txt.example` 复制为 `engine/qingyi_core/persona_dict.txt` 并每行填入一个词。

### 4. 为已有库构建/同步旁路向量索引

```bash
python engine/build_vector_index.py --db ./data/mind.sqlite
```

### 5. 运行单元测试

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 内置 Agent 工具一览

插件会自动向 DSH 宿主注册 4 个工具供模型主动调用：

| 工具名 | 用途 |
| --- | --- |
| `mind_remember` | 经单一写入者校验记录一条承诺（`commitment`）、目标（`goal`）或信念（`belief`），附带原句出处 |
| `mind_complete` | 将一条承诺或目标标记为已完成（`kept`）/ 取消（`cancelled`）/ 爽约（`broken`） |
| `mind_recall` | 主动触发 Ripple + 向量混合检索，同时列出当前未完成的承诺与目标 |
| `mind_explain` | **因果溯源查账接口**：查询某条信念/关键词的当前结论、历史修订原因、逐字原话出处与原始事件时间（可直接对接可视化面板） |

---

## 致谢与许可协议

- 本项目核心认知账本、Ripple 关联检索、情绪动力学与失效图谱源自 **[Theflowyears/QingyiPersonal](https://github.com/Theflowyears/QingyiPersonal)**（MIT License），在此向原作者致谢。
- 依照原仓库 [LICENSE](LICENSE) 要求，保留以下完整归属声明：底层平台部分代码源自 [CeylanCLC/agent-qq-sandbox-bot](https://github.com/CeylanCLC/agent-qq-sandbox-bot)，其原始代码版权仍归原作者所有，不受本 MIT 协议覆盖。
- 评测基准使用开源项目 [FuRongJun-1999/hive-memory-bench](https://github.com/FuRongJun-1999/hive-memory-bench)。
- **免责说明**：本仓库为个人自用魔改分享，随缘同步更新；使用前请自行做好本地 SQLite 数据库备份。
