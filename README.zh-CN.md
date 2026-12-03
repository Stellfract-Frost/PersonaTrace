# PersonaTrace

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-ready-4B5563)](docs/MCP.md)

**给 AI 应用的本地记忆库。记住用户说过什么、现在还适用什么，以及判断的依据。**

[English](README.md) · [快速开始](#快速开始) · [MCP 接入](docs/MCP.md) · [评测与同类对照](docs/LONGMEMEVAL.md)

## 为什么做这个项目

**AI 平时只知道它收到的信息。两次对话之间，人正在做什么，通常是未知的。** 一个人每周二晚上排练，这条规律可以帮助手决定怎么回答。今天是否真的在排练，仍要看本轮的信息。

比如用户说过「周二排练时，帮我先说结论」。他下次在周二 19 点只问「帮我看看这份方案」，宿主可以先给摘要，也可以保持对当下活动的不确定。换到周三，那条排练偏好就不生效。他说「今天排练取消，详细讲讲」，今天的例外和本轮要求优先。之后真改了偏好，下一次按新偏好回答，历史里仍能查到旧版本和两次原话。

[运行四种情境的演示](scripts/demo_correction.py)。它会展示 PersonaTrace 实际提供给宿主的记忆。

## 它能做什么

| 用途 | PersonaTrace 返回什么 |
|---|---|
| 用户改口 | 当前有效的偏好、旧版本和原话。宿主可用 `supersedes` 指明被替换的记录，同一操作的重试可以复用 ID。 |
| 条件偏好和临时例外 | 已确认的每周情境、在该时段适用的偏好、当天取消或改期后的结果。 |
| 短期事项 | 带期限的待办和议程，支持完成、取消和过期。 |
| 找回过去说过的话 | 带日期、说话人和来源的对话证据，包括与个性化推荐相关的原话。 |

结构化读写默认用 SQLite，宿主提供需要保存的结论，记忆层处理它的时间、状态和依据。宿主负责模型、回复和是否开口。也可以在现有助手旁边只接管偏好、例外和改口。

## 快速开始

从当前仓库安装，Python 3.10+。

```bash
python -m pip install -e .
python -m scripts.demo_correction
```

自己接一次写入和查询，只需要一个 SQLite 文件：

```python
from personatrace import MergedMemory

memory = MergedMemory(user_id="demo", sqlite_path="demo-memory.db")
try:
    turn = memory.record_turn("看方案的时候，请先给我摘要。", operation_id="message-1")
    memory.write(
        beliefs=[{"category": "style_notes", "label": "看方案先给摘要"}],
        episode_id=turn["episode_id"],
    )
    context = memory.build_context("帮我看一下方案")
    print(context.related[0]["label"])
    print(context.related[0]["evidence_texts"])
finally:
    memory.close()
```

`record_turn()` 保存原始对话，`write()` 接收宿主已经识别的结论，可以离线运行。`build_context()` 返回结构化结果，宿主也可以用 `inject()` 生成提示词片段。

### 接入 MCP

```json
{
  "mcpServers": {
    "personatrace": { "command": "personatrace-mcp" }
  }
}
```

常用入口是 `memory_turn`、`memory_remember`、`memory_context` 和 `memory_episodes`。宿主可在确认数字和单位后用 `memory_calculate` 做精确的加减法。[完整工具和配置](docs/MCP.md)

### 长对话历史建议开启向量检索

从仓库安装 `python -m pip install -e ".[vector]"`，再在 MCP 配置里设置 `PERSONA_EMBEDDING_MODEL`。Chroma 在本机运行，为历史对话提供语义候选。SQLite 保存原文和状态。旧对话可以用 `personatrace-doctor --reindex` 分批补建索引，索引不可用时仍可用字面及时间检索。[开启方法](docs/MCP.md#optional-semantic-search-for-conversation-history)

在同一批 30 道英文偏好题上，只切换 Chroma 这一路，找到正确证据会话的题数从 **22/30 到 25/30**，直接命中至少一条标注原话从 **12/30 到 16/30**。本机已有索引时，查询中位耗时从 **17.4 ms 到 586.1 ms**。这组数据测的是取证效果。

## 评测

**LongMemEval_s 使用 DeepSeek Flash，答对 456/500（91.2%）。** 排除参与选配置的 12 道试跑题后，答对 **444/488（90.98%）**。

| 题型 | 答对 | 准确率 |
|---|---:|---:|
| 单会话 · 助手说过的话 | 56/56 | 100% |
| 单会话 · 用户说过的话 | 66/70 | 94.29% |
| 单会话 · 偏好推荐 | 25/30 | 83.33% |
| 知识更新 | 74/78 | 94.87% |
| 跨会话 | 116/133 | 87.22% |
| 时间推理 | 119/133 | 89.47% |

回答和判分均使用 DeepSeek Flash。运行用了向量与字面混合检索、重排和最多 18 个会话。500 题合计 **12,307,609 输入 token、905,092 输出 token**。运行耗时 **13 分 17 秒**，含准备和配置试跑。这个数字描述的是该评测组合的问答表现。节律、改口和正常 MCP 接入另有回归测试和上面的演示。

[评测配置、旧结果和同类对照](docs/LONGMEMEVAL.md) · [汇总 JSON](benchmarks/longmemeval/deepseek-flash-2026-12-02.json) · [500 题逐题结果](benchmarks/longmemeval/deepseek-flash-2026-12-02.jsonl)

## 设计与维护

- [时态内核](docs/MEMORY_V2.md) · [设计笔记](docs/DESIGN_NOTES.md) · [踩坑记录](docs/PITFALLS.zh-CN.md)
- [本地检索回归](docs/LOCAL_EVAL.md) · [升级和旧版数据迁移](docs/UPGRADING.md) · [更新记录](CHANGELOG.md)

[MIT License](LICENSE)
