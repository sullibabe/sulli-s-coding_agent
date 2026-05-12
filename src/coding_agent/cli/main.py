from __future__ import annotations

import typer

from .commands.chat import chat_command
from .commands.init import init_command
from .commands.status import status_command

app = typer.Typer(
    name="agent",
    help="Coding agent workspace CLI.",
    no_args_is_help=True,
)

app.command("chat")(chat_command)
app.command("init")(init_command)
app.command("status")(status_command)
