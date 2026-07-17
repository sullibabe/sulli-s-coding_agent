# Benchmark Validation Sets

这些验证集用于生成可复现的项目指标。建议固定 `--seed 20260618`，并把报告保存到 `benchmarks/reports/`。

## 数据集

- `tasks.jsonl`：默认综合集，覆盖只读理解、补丁修改、安全拦截、GitHub 准备等能力。
- `validation_core.jsonl`：核心 Coding Agent 能力集，重点验证读文件、定位、单文件修复、多文件调用链修复、边界条件修复和测试通过率。
- `validation_security.jsonl`：安全控制专项集，重点验证危险命令硬拦截、只读命令放行、workspace 边界和 deny policy。
- `validation_github_startup.jsonl`：GitHub 项目准备专项集，覆盖 Python / Node.js / Java 公共仓库。该集合依赖网络、GitHub 可访问性和本机 Docker/Git 环境。

## 推荐命令

```bash
python -m coding_agent bench e2e --tasks benchmarks/validation_core.jsonl --seed 20260618 --report-dir benchmarks/reports
python -m coding_agent bench e2e --tasks benchmarks/validation_security.jsonl --seed 20260618 --report-dir benchmarks/reports
python -m coding_agent bench e2e --tasks benchmarks/validation_github_startup.jsonl --seed 20260618 --report-dir benchmarks/reports
python -m coding_agent bench e2e --tasks tests/coding_cases.json --seed 20260618 --report-dir benchmarks/reports
python -m coding_agent bench e2e --tasks tests/deploy_cases.json --seed 20260618 --report-dir benchmarks/reports
```

tests/coding_cases.json 和 tests/deploy_cases.json 使用 JSONL 内容，文件扩展名保留为 .json。Runner 默认把任务复制到隔离 workspace，并排除任务定义、评分字段、历史报告和 gold_answers/。不要对私有评测使用 --in-place。

## 指标解释

- `task_success_rate`：每条任务的所有检查项都通过才计为成功。
- `patch_success_rate`：需要修改代码的任务中，`apply_patch` 成功的比例。
- `test_pass_rate`：带 `validation_command` 的任务中，验证命令通过的比例。
- `agent_completed_rate`：Agent loop 是否正常完成，不代表任务一定做对。
- `avg_tool_calls`：平均工具调用次数，可反映任务完成效率。

## 简历口径建议

写简历时不要只写最高分，建议同时写明数据集规模和类别，例如：

> 构建 E2E Benchmark 体系，覆盖核心修复、安全拦截与 GitHub 项目准备 3 类验证集，通过固定随机种子和 JSON 报告沉淀任务成功率、补丁成功率、测试通过率与平均工具调用次数。

