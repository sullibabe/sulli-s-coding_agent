from __future__ import annotations

import typer

from .commands.bench import bench_app
from .commands.chat import chat_command
from .commands.github import github_app
from .commands.init import init_command
from .commands.improve import improve_app
from .commands.skills import skills_app
from .commands.status import status_command

app = typer.Typer(
    name="agent",
    help="Coding agent workspace CLI.",
    no_args_is_help=True,
)

app.command("chat")(chat_command)
app.command("init")(init_command)
app.command("status")(status_command)
app.add_typer(bench_app)
app.add_typer(github_app)
app.add_typer(improve_app)
app.add_typer(skills_app)
