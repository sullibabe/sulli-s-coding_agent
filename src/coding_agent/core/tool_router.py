from __future__ import annotations

from dataclasses import dataclass, field

from .intent_gateway import IntentDecision


@dataclass(frozen=True, slots=True)
class ToolProfile:
    name: str
    tools: tuple[str, ...] = field(default_factory=tuple)
    mcp_servers: tuple[str, ...] = field(default_factory=tuple)
    reason: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "tools": list(self.tools),
            "mcp_servers": list(self.mcp_servers),
            "reason": self.reason,
        }


class ToolRouter:
    """Select the smallest useful tool surface for an intent."""

    def select(self, intent: IntentDecision) -> ToolProfile:
        if intent.intent == "answer_only":
            return ToolProfile(
                name="answer_only",
                tools=(),
                mcp_servers=(),
                reason="general answers do not need workspace tools",
            )

        if intent.intent in {"read_only_analysis", "code_review"}:
            return ToolProfile(
                name="read_only",
                tools=("list_files", "read_file", "search_files", "delegate_analysis"),
                mcp_servers=(),
                reason="read-only analysis only needs filesystem inspection tools",
            )

        if intent.intent == "modify_code":
            command_tools = ("run_command",) if "run_command" in intent.secondary_intents else ()
            return ToolProfile(
                name="code_editing",
                tools=(
                    "list_files",
                    "read_file",
                    "search_files",
                    "delegate_analysis",
                    "delegate_change",
                    "apply_candidate_patch",
                    "apply_patch",
                    "rollback_patch",
                    *command_tools,
                ),
                mcp_servers=(),
                reason="code changes may use isolated subagents, with direct patch tools retained as a fallback",
            )

        if intent.intent == "run_command":
            return ToolProfile(
                name="command_execution",
                tools=("list_files", "read_file", "search_files", "run_command"),
                mcp_servers=(),
                reason="command execution needs shell tool plus read-only context tools",
            )

        if intent.intent == "github_run":
            return ToolProfile(
                name="github_project_run",
                tools=("github_prepare", "run_command", "list_files", "read_file", "search_files"),
                mcp_servers=("github",),
                reason="GitHub project runs use the structured GitHub runner first, with shell only for follow-up diagnostics",
            )

        if intent.intent == "index_build":
            return ToolProfile(
                name="indexing",
                tools=("list_files", "read_file", "search_files", "run_command"),
                mcp_servers=("postgres",),
                reason="index workflows may need inspection and controlled commands",
            )

        return ToolProfile(
            name="minimal_readonly",
            tools=("list_files", "read_file", "search_files"),
            mcp_servers=(),
            reason="unknown intent gets only read-only tools",
        )
