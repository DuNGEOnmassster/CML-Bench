"""Render/install/manage the current user's macOS LaunchAgent for the worker.

No service is installed on import or by the default ``render`` command. The
explicit ``install`` command installs only this worker, never a privileged daemon.
"""
from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from .worker import ROOT, DEFAULT_CONFIG, load_config, local_path

LABEL = "org.cmlbench.corpus-worker"


def specification(config_path, python):
    config_path = Path(config_path).resolve()
    python = Path(python).resolve()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("executable_python_required")
    config = load_config(config_path)
    state = local_path(config["state_dir"])
    state.mkdir(parents=True, exist_ok=True)
    return {"Label": LABEL, "ProgramArguments": [str(python), "-u", "-m", "dataset_sources.worker", "--config", str(config_path), "run", "--until-target"],
            "WorkingDirectory": str(ROOT), "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False}, "ThrottleInterval": 60,
            "ProcessType": "Background", "Nice": 10,
            "StandardOutPath": str(state / "launchd.stdout.log"),
            "StandardErrorPath": str(state / "launchd.stderr.log")}


def installed_path():
    return Path.home() / "Library" / "LaunchAgents" / (LABEL + ".plist")


def check_owned(path):
    if path.is_symlink():
        raise ValueError("refusing_symlink_service_file")
    if path.exists():
        data = plistlib.loads(path.read_bytes())
        args = data.get("ProgramArguments", [])
        if data.get("Label") != LABEL or data.get("WorkingDirectory") != str(ROOT) or "dataset_sources.worker" not in args:
            raise ValueError("existing_service_does_not_belong_to_this_repository")


def run(*args, check=True):
    return subprocess.run(["/bin/launchctl", *args], check=check, text=True, capture_output=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["render", "install", "uninstall", "status", "start", "stop"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    spec = specification(args.config, args.python)
    state = local_path(load_config(args.config)["state_dir"])
    rendered = state / (LABEL + ".plist")
    domain = "gui/" + str(os.getuid())
    target = domain + "/" + LABEL
    if args.command in {"render", "install"}:
        rendered.write_bytes(plistlib.dumps(spec, sort_keys=False))
        if args.command == "render":
            print(rendered)
            return 0
    if sys.platform != "darwin":
        raise RuntimeError("launchd_requires_macos")
    installed = installed_path()
    check_owned(installed)
    if args.command == "install":
        installed.parent.mkdir(parents=True, exist_ok=True)
        if installed.exists():
            run("bootout", domain, str(installed), check=False)
        shutil.copyfile(rendered, installed)
        result = run("bootstrap", domain, str(installed))
        print("Installed " + str(installed))
    elif args.command == "uninstall":
        if installed.exists():
            run("bootout", domain, str(installed), check=False)
            installed.unlink()
        print("Uninstalled worker LaunchAgent; corpus, database, and logs retained")
        return 0
    elif args.command == "start":
        result = run("kickstart", target)
    elif args.command == "stop":
        result = run("kill", "SIGTERM", target)
    else:
        result = run("print", target, check=False)
    print(result.stdout or result.stderr)
    return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
