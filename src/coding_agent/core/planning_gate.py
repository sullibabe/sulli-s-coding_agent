from __future__ import annotations

from dataclasses import dataclass, field

from .intent_gateway import IntentDecision


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    goal: str
    scope: tuple[str, ...] = field(default_factory=tuple)
    assumptions: tuple[str, ...] = field(default_factory=tuple)
    ambiguities: tuple[str, ...] = field(default_factory=tuple)
    risks: tuple[str, ...] = field(default_factory=tuple)
    steps: tuple[str, ...] = field(default_factory=tuple)
    files_expected_to_change: tuple[str, ...] = field(default_factory=tuple)
    validation: tuple[str, ...] = field(default_factory=tuple)
    requires_confirmation: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "goal": self.goal,
            "scope": list(self.scope),
            "assumptions": list(self.assumptions),
            "ambiguities": list(self.ambiguities),
            "risks": list(self.risks),
            "steps": list(self.steps),
            "files_expected_to_change": list(self.files_expected_to_change),
            "validation": list(self.validation),
            "requires_confirmation": self.requires_confirmation,
        }


class PlanningGate:
    """Build a user-visible plan before mutating or high-risk actions."""

    def create_plan(self, message: str, intent: IntentDecision) -> ExecutionPlan:
        if intent.intent == "github_run":
            return ExecutionPlan(
                goal=message.strip(),
                scope=("Download and run a public GitHub project under .agent/projects.",),
                assumptions=("The repository is public and can be cloned with git clone --depth 1.",),
                ambiguities=("The project may require environment variables or dependent services not documented clearly.",),
                risks=(
                    "Dependency installation may execute third-party scripts inside Docker.",
                    "The project may require network access and may expose a local port.",
                ),
                steps=(
                    "Parse and validate the GitHub URL.",
                    "Clone the repository into .agent/projects/{owner}__{repo}/repo.",
                    "Detect Python, Node, or Java project metadata.",
                    "Generate run_plan.json, env_report.json, and env.local.",
                    "Ask before installing dependencies or starting containers.",
                    "Install dependencies and start the project in Docker.",
                ),
                validation=("Check command exit codes and generated logs.", "Report the local URL or failure analysis."),
                files_expected_to_change=(".agent/projects/{owner}__{repo}/",),
            )

        if intent.intent == "run_command":
            return ExecutionPlan(
                goal=message.strip(),
                scope=("Execute a user-requested command through the configured sandbox.",),
                assumptions=("The command should run inside the current workspace only.",),
                ambiguities=("The exact command may need confirmation if it can write files or access network.",),
                risks=("Commands can modify files, consume resources, or execute untrusted project code.",),
                steps=(
                    "Classify command risk.",
                    "Explain network, filesystem, and workspace write impact.",
                    "Ask for confirmation where required.",
                    "Run through DockerRunner and capture stdout/stderr/exit code.",
                ),
                validation=("Inspect exit code, timeout flag, stdout, and stderr.",),
            )

        if intent.intent == "modify_code":
            return ExecutionPlan(
                goal=message.strip(),
                scope=("Modify only files required by the requested change.",),
                assumptions=("Existing project conventions should be preserved.",),
                ambiguities=("Exact files and tests may need discovery before implementation.",),
                risks=(
                    "A stale file view can cause an incorrect patch.",
                    "The generated patch may fail validation or conflict with user edits.",
                ),
                steps=(
                    "Use read-only exploration and impact analysis to identify concrete files and callers.",
                    "Split only disjoint file scopes across ephemeral implementation subagents.",
                    "Merge proposals into a parent-owned candidate patch with before hashes.",
                    "Run security review and validate the patch in a temporary Docker workspace.",
                    "Show the unified diff and ask for final apply confirmation.",
                ),
                validation=("Run syntax checks or targeted CLI/tests for the affected area.",),
                files_expected_to_change=("To be determined after reading the relevant files.",),
            )

        return ExecutionPlan(
            goal=message.strip(),
            scope=("Handle the request using the minimum required tool set.",),
            assumptions=("No code will be modified without an explicit later confirmation.",),
            ambiguities=("The request may need more detail after inspection.",),
            risks=("Unexpected tool use may be required if the request is broader than it appears.",),
            steps=("Inspect context.", "Execute the smallest safe next step.", "Report results and verification."),
            validation=("Report what was checked.",),
        )

    def render_for_confirmation(self, plan: ExecutionPlan, intent: IntentDecision) -> str:
        return "\n".join(
            [
                "我会先停在计划阶段，暂时不会执行命令或修改代码。",
                "",
                f"识别到的意图：{intent.intent}",
                f"风险等级：{intent.risk_level}",
                "",
                "目标：",
                plan.goal,
                "",
                _section("范围", plan.scope),
                _section("假设", plan.assumptions),
                _section("模糊点", plan.ambiguities),
                _section("风险", plan.risks),
                _section("执行步骤", plan.steps),
                _section("预计改动", plan.files_expected_to_change),
                _section("验证方式", plan.validation),
                "请回复“确认执行”或“按计划执行”，我再开始行动。",
            ]
        )


def is_plan_confirmation(message: str) -> bool:
    normalized = "".join(message.strip().lower().split())
    return normalized in {
        "确认",
        "确认执行",
        "按计划执行",
        "开始执行",
        "可以执行",
        "继续",
        "go",
        "yes",
        "y",
    }


def _section(title: str, values: tuple[str, ...]) -> str:
    if not values:
        return f"{title}：\n- 无"
    lines = [f"{title}："]
    lines.extend(f"- {value}" for value in values)
    return "\n".join(lines)
