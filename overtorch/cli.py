import argparse
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import sys

from ._config import CONFIG_ENV, MODE_ENV, Config


def main():
    parser = argparse.ArgumentParser(
        description="Run a PyTorch training script with OverTorch.",
    )
    parser.add_argument("--mode", choices=("manual", "dynamic"), default="manual")
    parser.add_argument("--config", type=Path, help="manual configuration in JSON")
    for field in fields(Config):
        parser.add_argument("--" + field.name.replace("_", "-"), type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("supply a training script or command after --")

    overrides = {
        field.name: getattr(args, field.name)
        for field in fields(Config)
        if getattr(args, field.name) is not None
    }
    env = os.environ.copy()
    env[MODE_ENV] = args.mode
    env.pop(CONFIG_ENV, None)
    if args.mode == "dynamic":
        if args.config or overrides:
            parser.error("dynamic mode selects all six settings")
    else:
        try:
            config = json.loads(args.config.read_text()) if args.config else {}
            if not isinstance(config, dict):
                raise TypeError("configuration must contain a JSON object")
            env[CONFIG_ENV] = json.dumps(asdict(Config(**(config | overrides))))
        except (OSError, TypeError, ValueError) as error:
            parser.error(str(error))

    if command[0].endswith(".py"):
        command.insert(0, sys.executable)
    try:
        os.execvpe(command[0], command, env)
    except OSError as error:
        parser.exit(1, f"overtorch: {error}\n")
