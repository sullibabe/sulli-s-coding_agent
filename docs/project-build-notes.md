# Coding Agent 项目搭建记录

这份文档记录本项目的搭建过程、核心思路、遇到的问题和关键术语。它是对 `README.md` 的补充，偏向项目复盘。

## 1. 项目目标

本项目的目标是搭建一个 Python 版 coding agent 骨架，让它逐步具备：

- 管理 workspace 的 CLI。
- 本地配置管理。
- PostgreSQL 持久化能力。
- 安全的文件、Shell、Patch、Docker 工具。
- 代码索引和语义检索。
- 可扩展的 agent loop。

当前项目已经具备主要基础设施，但还不是完整产品化 agent。后续还需要完善 `agent run`、消息存储、任务管理和真实端到端执行流程。

## 2. 技术栈和分工

项目主要使用：

```text
Python 3.11+
Typer
Pydantic
SQLAlchemy async
asyncpg
PostgreSQL
pgvector
DashScope / Qwen
Docker CLI
Rich
ripgrep
```

各自分工：

- Typer：提供 `agent init`、`agent status` 等命令行入口。
- Pydantic：校验配置和结构化数据。
- SQLAlchemy async：组织数据库连接、session、ORM 模型和查询。
- asyncpg：SQLAlchemy 连接 PostgreSQL 的异步驱动。
- PostgreSQL：保存 workspace、状态、索引、消息等长期数据。
- pgvector：存储 embedding，并支持语义搜索。
- Docker：隔离 Shell 命令执行环境。
- Rich：展示彩色 diff 和交互确认。
- ripgrep：快速搜索项目文件。

## 3. 当前项目结构

核心结构：

```text
src/coding_agent/
├─ cli/        # Typer 命令
├─ config/     # config.toml 和 Pydantic 配置
├─ core/       # planner / executor / reflector / agent_loop
├─ indexer/    # scanner / chunker / embedder / retriever
├─ models/     # Qwen 客户端
├─ sandbox/    # 文件、命令、Docker、rollback 沙箱
├─ storage/    # SQLAlchemy async 数据库层
├─ tools/      # file_tools / shell_tools
└─ utils/      # diff / patch 工具
```

workspace 配置文件：

```text
.agent/config.toml
```

其中保存数据库和 Docker 配置，例如：

```toml
[database]
url = "postgresql+asyncpg://postgres:postgres@localhost:5432/coding_agent"

[docker]
enabled = true
image = "python:3.11"
network = "none"
```

注意：`config.toml` 只保存配置，不保存对话、任务、工具调用历史或索引数据。这些业务数据应该进入 PostgreSQL。

## 4. 搭建流程

### 4.1 CLI 和配置

项目最初建立了标准 `src/` 布局，并用 Typer 实现：

```powershell
agent init
agent status
```

`agent init` 负责创建 `.agent/config.toml`，`agent status` 负责检查 workspace 和数据库连接状态。

在 Windows 上曾遇到 `agent` 命令找不到的问题，原因是 Python 用户脚本目录不在 `PATH` 中。因此推荐也支持：

```powershell
python -m coding_agent status
```

### 4.2 数据库层

数据库层使用 SQLAlchemy async + asyncpg：

```text
业务层
  ↓
storage 层
  ↓
SQLAlchemy ORM
  ↓
asyncpg
  ↓
PostgreSQL
```

设计原则是：数据库内部可以用 ORM，但上层不要到处直接依赖 ORM。更清晰的做法是用 Pydantic schema 或普通结构化对象在层之间传递。

### 4.3 文件工具

实现了：

- `read_file`
- `list_files`
- `search_files`

这些工具统一经过 `FilesystemGuard`，只允许访问 workspace 内文件，并阻止 `.env`、私钥等敏感文件。

`search_files` 使用 ripgrep，因此搜索速度比手写递归读取更好。

### 4.4 只读 Agent

只读 agent 的流程是：

```text
用户问题
  ↓
Qwen tool calling
  ↓
read_file / search_files
  ↓
输出回答
```

它不注册写工具，因此不能修改文件。

### 4.5 代码索引系统

索引系统分为四部分：

- `scanner.py`：扫描项目文件。
- `chunker.py`：按 Python 函数/类分块。
- `embedder.py`：生成 embedding。
- `retriever.py`：写入 PostgreSQL + pgvector，并提供 `retrieve(query)`。

增量更新通过文件 hash 实现：文件没变就跳过，变了才重新分块和写入。

后来为了不依赖外网验证数据库链路，又加入了 `DeterministicEmbedder`。它只适合测试，不适合真实语义搜索。

### 4.6 Patch 和 Rollback

Patch 系统的核心约束是：

```text
不直接覆盖文件，必须通过 unified diff 修改。
```

流程：

```text
before snapshot
  ↓
生成 unified diff
  ↓
彩色展示 diff
  ↓
用户确认
  ↓
应用 patch
  ↓
after snapshot 校验
```

如果需要撤销，可以根据 before/after snapshot 生成反向 patch 做 rollback。

### 4.7 Shell 和 Docker 沙箱

Shell 工具最初是宿主机执行，后来改为 Docker 执行：

```text
run_command
  ↓
CommandGuard 风险检查
  ↓
DockerRunner
  ↓
docker run
```

Docker 默认策略：

- workspace 挂载到 `/app`
- `--network none`
- `--user 1000:1000`
- `--cap-drop ALL`
- `--security-opt no-new-privileges`

这样可以降低 agent 执行命令时的风险。

### 4.8 SandboxManager 和 ContainerPool

`DockerRunner` 适合一次性执行命令，但频繁创建容器有开销。

因此又实现了：

- `SandboxManager`：管理长生命周期容器，支持 `create / exec / destroy`。
- `exec_stream`：使用 `subprocess.Popen` 实时输出 stdout/stderr。
- `ContainerPool`：预热容器，支持 `acquire/release`，避免重复创建。

### 4.9 完整 Agent Loop

完整 agent loop 被拆成：

```text
planner.py    # 生成计划
executor.py   # 选择并执行工具
reflector.py  # 观察结果，判断继续/重试/结束
agent_loop.py # 串联流程
```

整体流程：

```text
生成 plan
  ↓
选择 tool
  ↓
执行 tool
  ↓
观察结果
  ↓
继续 / 重试 / 结束
```

它支持 tool calling、用户确认、多步推理和失败重试。

## 5. 遇到的问题

### `agent` 命令找不到

原因是 Windows 的 Python 用户脚本目录不在 `PATH` 中。临时解决方式：

```powershell
python -m coding_agent status
```

### PostgreSQL 数据库不存在

如果出现：

```text
database "coding_agent" does not exist
```

说明 PostgreSQL 服务可达，但目标数据库还没有创建。

### pgvector 缺失

代码索引需要 pgvector。如果数据库没有安装扩展，会报 `extension "vector" is not available`。

### DashScope SSL 错误

调用 embedding API 时曾遇到：

```text
SSL: UNEXPECTED_EOF_WHILE_READING
```

这通常是网络、代理或 TLS 拦截问题。项目里补充了重试机制，并提供本地 `DeterministicEmbedder` 做非语义验证。

### `.conda` 扫描权限问题

scanner 曾扫到 `.conda` 内部不可读文件。后来默认排除 `.conda`，并对不可读文件跳过。

### PowerShell 引号问题

复杂 `python -c` 在 PowerShell 里容易因为引号转义失败。复杂验证更适合：

```powershell
@'
python code here
'@ | python -B -
```

## 6. 专有名词解释

- CLI：命令行接口，例如 `agent status`。
- Typer：Python CLI 框架。
- Pydantic：数据建模和校验库。
- TOML：配置文件格式，本项目用来保存 `.agent/config.toml`。
- SQLAlchemy ORM：把 Python 类映射到数据库表。
- asyncpg：PostgreSQL 异步驱动。
- PostgreSQL：关系型数据库，用于持久化业务数据。
- pgvector：PostgreSQL 向量扩展，用于语义检索。
- Embedding：把文本转换成向量。
- Tool Calling：模型请求外部工具执行任务的机制。
- Unified Diff：描述文件变更的标准 diff 格式。
- Snapshot：文件修改前后的快照，用于校验和回滚。
- Sandbox：沙箱，用来限制文件访问、命令执行和容器权限。
- DockerRunner：一次性 Docker 命令执行器。
- SandboxManager：长生命周期容器管理器。
- ContainerPool：容器池，用来复用预热容器。

## 7. 后续方向

建议后续优先补齐：

- `agent run` / `agent chat` CLI。
- agent run、message、tool call 的数据库表。
- 完整端到端测试。
- ContainerPool 和 Shell 工具的进一步整合。
- 更严格的 Pydantic schema。
- 更稳定的模型和 embedding 错误处理。
