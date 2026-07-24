# Coding Agent

一个基于 Python 3.11、Typer、SQLAlchemy async、asyncpg 和 PostgreSQL 的 coding agent 项目骨架。

## 目录结构

```text
.
├── pyproject.toml
├── README.md
├── .gitignore
└── src/
    └── coding_agent/
        ├── __init__.py
        ├── __main__.py
        ├── cli/
        │   ├── __init__.py
        │   ├── main.py
        │   └── commands/
        │       ├── __init__.py
        │       ├── init.py
        │       └── status.py
        ├── core/
        │   ├── __init__.py
        │   ├── agent_loop.py
        │   ├── context_manager.py
        │   ├── intent_gateway.py
        │   ├── memory.py
        │   ├── tokenizer.py
        │   ├── tool_result_store.py
        │   └── subagents/
        │       ├── schemas.py
        │       ├── runtime.py
        │       ├── review.py
        │       └── orchestrator.py
        ├── config/
        │   ├── __init__.py
        │   └── loader.py
        ├── models/
        │   ├── __init__.py
        │   └── qwen.py
        ├── indexer/
        │   ├── __init__.py
        │   ├── scanner.py
        │   ├── chunker.py
        │   ├── embedder.py
        │   └── retriever.py
        ├── sandbox/
        │   ├── __init__.py
        │   ├── command_guard.py
        │   ├── fs_guard.py
        │   └── rollback.py
        ├── tools/
        │   ├── __init__.py
        │   ├── base.py
        │   ├── file_tools.py
        │   └── shell_tools.py
        ├── utils/
        │   ├── __init__.py
        │   └── diff.py
        └── storage/
            ├── __init__.py
            ├── db.py
            └── models.py
```

运行 `agent init` 后会生成：

```text
.
└── .agent/
    └── config.toml
```

配置文件包含数据库和 Docker 执行环境：

```toml
[docker]
enabled = false
image = "python:3.11"
network = "none"

[docker.network_policy]
allow_temporary_network = true
temporary_network = "bridge"

[subagents]
enabled = true
max_parallel = 4
max_steps = 6
max_rework_rounds = 1
validation_timeout_seconds = 120.0
max_output_chars = 20000

[intent]
enabled = true
model = "qwen3.6-flash"
timeout_seconds = 20.0
fallback_to_rules = true
history_turns = 3

[context]
max_context_tokens = 262144
compression_trigger_tokens = 262144
recent_turns_to_keep = 3
summary_model = "qwen3.6-flash"
max_summary_tokens = 2000
tool_results_dir = ".agent/tool-results"
recent_tool_results_to_keep = 3
```

默认情况下 Docker 关闭，Docker 网络为 `none`。agent 需要执行 shell 命令时，会先请求用户为本次命令临时启用 Docker；如果命令看起来需要联网，例如 `pip install`、`npm install`、`curl`、`wget` 或包含 URL，还会再次请求用户为本次命令临时使用 `bridge` 网络。用户拒绝则不执行。命令执行仍会经过 `CommandGuard` 风险分类，高风险命令默认还会再次要求用户确认。

## 快速开始

```bash
python -m pip install -e .
```

如果 Windows PowerShell 提示找不到 `agent`，说明 Python 用户脚本目录不在 `PATH` 中。可以先直接使用模块入口：

```powershell
python -m coding_agent init
python -m coding_agent status
```

或把用户脚本目录加入当前 PowerShell 会话：

```powershell
$env:Path += ";$env:APPDATA\Python\Python314\Scripts"
```

准备 PostgreSQL 数据库，并提供 asyncpg 驱动格式的 SQLAlchemy URL：

```bash
# macOS/Linux
export AGENT_DATABASE_URL="postgresql+asyncpg://postgres:postgres@localhost:5432/coding_agent"

# Windows PowerShell
$env:AGENT_DATABASE_URL = "postgresql+asyncpg://postgres:postgres@localhost:5432/coding_agent"
```

初始化 workspace：

```bash
agent init
```

查看状态：

```bash
agent status
```

启动对话式 coding agent：

```bash
agent chat --mode write
```

只读对话模式：

```bash
agent chat --mode readonly
```

对话内置命令：

```text
/exit
/clear
/history
/mode readonly
/mode write
```

也可以显式传入数据库地址：

```bash
agent init --database-url "postgresql+asyncpg://postgres:postgres@localhost:5432/coding_agent"
```

## 关键设计点

- CLI 使用 Typer 暴露 `agent init` 和 `agent status`，命令内部通过 `asyncio.run()` 调用异步实现。
- 对话入口使用 `agent chat`。每轮消息写入 PostgreSQL；累计上下文超过 256K token 后由轻量模型生成结构化摘要，同时保留最近 3 轮原文。
- `IntentGateway` 使用四层本地优先级联：确定性硬规则 -> FastText 风格子词 embedding 向量索引 -> 本地子词线性分类器 -> `qwen2.5-7b-instruct` 长尾解析。只有前三级低置信时才调用 LLM；风险等级、计划门禁、允许模式和工具权限始终由本地策略决定。
- 配置由 pydantic v2 模型校验，`.agent/config.toml` 只负责持久化，业务代码始终使用强类型配置对象。
- 数据库层使用 SQLAlchemy 2.x async engine 和 async sessionmaker，驱动 URL 强制要求 `postgresql+asyncpg://`。
- 文件工具统一经过 `FilesystemGuard`，只允许访问 workspace 内路径，并支持 `.env`、私钥等 deny patterns。
- Shell 工具通过 `CommandGuard` 限制 cwd/path 在 workspace 内，禁止 `sudo`/提权命令、远程脚本管道执行、破坏性 git 清理、宽范围递归删除等危险命令。若 `[docker].enabled = false`，会请求用户为本次命令临时启用 Docker；网络默认仍为 `none`，只有命令疑似需要联网且用户确认后，才为本次容器改用 `bridge`。workspace 默认以只读方式挂载，疑似修改 workspace 的命令必须单独确认读写挂载。
- 只读 agent 使用 Qwen tool calling，只注册文件读取/搜索与 `delegate_analysis`，并通过 `tiktoken` 和 `ContextManager` 控制 256K 上下文窗口；不可用时降级到内置正则 tokenizer。
- 每次工具调用的完整参数和结果都会原子写入 `.agent/tool-results/<run_id>/`。上下文溢出时，较旧工具结果从发送给模型的消息中卸载，仅保留磁盘路径、SHA-256 和大小；目录由文件工具 deny patterns 隔离。
- 多文件改动可通过 `delegate_change` 临时派生代码探索、影响分析、模块实现、测试诊断和安全审查 Subagent。实现 Subagent 只能返回分配文件集合内的候选内容，主 Harness 统一生成带 before hash 的 unified diff。
- 文件写集合重叠的任务会合并为单个串行实现任务；写集合不相交时才并行。Subagent 的局部消息在任务完成后销毁，不共享父 Agent 的全量上下文或授权状态。
- 候选 Patch 会先在新临时 workspace 中应用，再通过 Docker 编译/测试；失败日志被截断并结构化诊断，最多按配置返修。安全审查只能给出 `allow/review/block` 证据，不能授予写权限。
- `apply_candidate_patch` 仍由主 Agent 持有：安全审查和验证通过后展示 diff，要求用户确认，并再次校验真实 workspace 的 before snapshot，才能应用到真实文件。
- 代码索引系统扫描 workspace 文件，按 Python 函数/类分块，生成 embedding 后写入 PostgreSQL + pgvector，并提供 `retrieve(query)` 语义检索。
- Patch 系统使用 before/after snapshot 生成 unified diff，彩色展示并确认后按 diff 应用，支持反向 patch rollback。
- `agent init` 会创建 `.agent/`、写入配置、检查数据库连接、创建基础表，并登记当前 workspace。
- `agent status` 会读取配置、检查数据库连接，并输出 workspace、配置文件、数据库状态等信息。

## 受控自我改进

自我改进是离线控制面，不是用户请求中的后台写代码线程。在线对话和 E2E 仅把失败指标、错误码和截断证据写入 `.agent/self-improvement/`，不保存 gold answer 或私有验证器内容。

```text
用户任务 / E2E 失败
  -> FailureCollector 结构化归因
  -> 排除 Docker、网络、限流、用户拒绝等环境失败
  -> 按 reason + component 聚类
  -> daily: 只分析
  -> weekly: SubagentOrchestrator 生成候选 diff
  -> 临时 workspace + Docker 预验证
  -> compileall + 单测 + 确定性 Benchmark 回归验证
  -> AWAITING_APPROVAL
  -> 用户显式 agent improve apply
  -> 哈希冲突复检 + 展示 diff + 再次确认
  -> 真实 workspace
```

常用命令：

```powershell
python -m coding_agent improve status
python -m coding_agent improve cycle --profile daily
python -m coding_agent improve cycle --profile weekly
python -m coding_agent improve show <proposal-id>
python -m coding_agent improve apply <proposal-id>
python -m coding_agent improve reject <proposal-id> --reason "原因"
```

`daily` 默认只聚类，不调用改进 LLM；`weekly` 只有在有效失败总数和同类重复数达到配置阈值后才生成一个候选。候选禁止修改 `tests/`、`benchmarks/`、私有评测隔离、安全命令策略、文件边界和 Patch 原子回滚模块。自动周期永远没有发布权限。

Windows 定时任务安装脚本不会被项目启动自动执行，需要操作者显式运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_improvement_schedule.ps1
```

计划任务会调用 `scripts/run_improvement.ps1`，每日执行分析、每周尝试生成候选。跨进程文件锁避免重复周期，前台 Agent activity marker 会让周期在活跃窗口内跳过。
## Subagent 执行边界

```text
delegate_analysis
  -> Explorer
  -> parallel Impact analyzers
  -> structured evidence only

delegate_change
  -> Explorer
  -> parallel Impact analyzers
  -> disjoint Implementers
  -> merged candidate PatchSet
  -> Security review
  -> temporary workspace + Docker validation
  -> candidate_id (real workspace unchanged)

apply_candidate_patch(candidate_id)
  -> show review and unified diff
  -> user confirmation
  -> before snapshot conflict check
  -> apply to real workspace
```

## 代码索引

PostgreSQL 需要启用 pgvector 扩展，索引器会自动执行：

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

示例：

```python
import asyncio

from coding_agent.indexer import CodeIndexer, retrieve


async def main() -> None:
    indexer = CodeIndexer.from_workspace(".")
    try:
        stats = await indexer.index_workspace()
        print(stats)
    finally:
        await indexer.close()

    result = await retrieve("哪里定义了文件搜索工具？", workspace_root=".")
    print(result["matches"])


asyncio.run(main())
```
