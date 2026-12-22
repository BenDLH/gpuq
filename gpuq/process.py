"""Starting a job's command on Windows, and stopping it again."""

import logging
import os
import shutil
import subprocess
from typing import IO, Callable

from gpuq.arbiters import RESERVATION_ENV

# Set in every job's environment, so a script can label what it starts.
JOB_ENV = "GPUQ_JOB_ID"
# The docker label that ties a container to its job, so stopping the job stops it.
JOB_LABEL = "gpuq.job"
# taskkill's exit code for a process that is already gone.
TASKKILL_NOT_FOUND = 128
KILL_TIMEOUT_SECONDS = 30

# What decides which Python and which tools a bare name such as `python` means:
# a job keeps these from the shell it was added in, so that an activated venv
# or conda environment still counts. Nothing else is kept, as a shell's
# environment can hold secrets.
SHELL_ENV = ("PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV")

log = logging.getLogger("gpuq")


def shell_environment() -> dict[str, str]:
    """What a job added from this shell keeps of its environment."""
    return {name: os.environ[name] for name in SHELL_ENV if os.environ.get(name)}


def _environment(kept: dict[str, str] | None) -> dict[str, str]:
    """This process's environment, with what the job kept from its shell put first."""
    env = dict(os.environ)
    if not kept:
        return env
    for name in SHELL_ENV:
        if name != "PATH":
            env.pop(name, None)
    folders = f"{kept.get('PATH', '')}{os.pathsep}{env.get('PATH', '')}".split(os.pathsep)
    env.update(kept)
    env["PATH"] = os.pathsep.join(dict.fromkeys(folder for folder in folders if folder))
    return env


def resolve_executable(name: str, cwd: str | None = None, path: str | None = None) -> str | None:
    """The program a command names. path: where to look, instead of this process's PATH."""
    # CreateProcess finds neither a relative path written with forward slashes
    # nor a .cmd shim on its own, and Python 3.10 adds no .exe to a name with
    # a folder in it. A relative path is relative to the job's cwd.
    candidate = name
    if cwd and ("/" in name or "\\" in name) and not os.path.isabs(name):
        candidate = os.path.join(cwd, name)
    found = shutil.which(candidate, path=path) or shutil.which(f"{candidate}.exe", path=path)
    if found is None and cwd:
        # A script in the job's own folder, as the shell there would find it.
        found = shutil.which(os.path.join(cwd, name))
    return os.path.abspath(found) if found else None


def labelled_for_job(command: list[str], job_id: str) -> list[str]:
    """Puts the job's label on a `docker run`, so stopping the job finds its container."""
    if command[:2] != ["docker", "run"]:
        return command
    return ["docker", "run", "--label", f"{JOB_LABEL}={job_id}", *command[2:]]


def _hidden_run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, capture_output=True, text=True, timeout=KILL_TIMEOUT_SECONDS,
        stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def kill_job(job_id: str, pid: int, *, run: Callable[[list[str]], subprocess.CompletedProcess] = _hidden_run,
             docker: str | None = None) -> None:
    """Stops a job: the containers labelled with its id, then its whole process tree.

    Killing an attached `docker run` only ends the client, and the container
    would keep the card, so containers go first. Raises when something is
    left running, for the caller to try again.
    """
    docker = docker or shutil.which("docker")
    if docker:
        try:
            listed = run([docker, "ps", "-q", "--filter", f"label={JOB_LABEL}={job_id}"])
        except (OSError, subprocess.TimeoutExpired) as error:
            listed = None
            log.warning("Could not list the containers of %s: %s", job_id[:8], error)
        # A docker with no engine running has no containers to stop.
        containers = listed.stdout.split() if listed is not None and listed.returncode == 0 else []
        if containers:
            killed = run([docker, "kill", *containers])
            if killed.returncode != 0:
                raise RuntimeError(f"docker kill: {(killed.stderr or killed.stdout).strip()}")
    result = run(["taskkill", "/PID", str(pid), "/T", "/F"])
    if result.returncode not in (0, TASKKILL_NOT_FOUND):
        raise RuntimeError(f"taskkill: {(result.stderr or result.stdout).strip()}")


def spawn(
    command: list[str],
    *,
    reservation_id: str,
    job_id: str | None = None,
    cwd: str | None = None,
    environment: dict[str, str] | None = None,
    log: IO[bytes] | None = None,
    hidden: bool = False,
) -> subprocess.Popen:
    """Starts the command with the reservation's id in its environment.

    environment: what the job kept from the shell it was added in (`shell_environment`).
    hidden: for the daemon, which has no console. The command gets no console
    window of its own and no stdin, and a Ctrl+C meant for whoever started
    the daemon does not reach it.
    """
    env = {**_environment(environment), RESERVATION_ENV: reservation_id}
    executable = resolve_executable(command[0], cwd, env.get("PATH")) or command[0]
    if job_id is not None:
        env[JOB_ENV] = job_id
    if log is not None:
        # Python writes to a file in the console's code page (cp1252), and
        # dies on a character it cannot encode; and it holds output back in
        # blocks, so `gpuq log -f` would show nothing for minutes.
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUNBUFFERED", "1")
    flags = 0
    if hidden:
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return subprocess.Popen(
        [executable, *command[1:]],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL if hidden else None,
        stdout=log,
        stderr=subprocess.STDOUT if log is not None else None,
        creationflags=flags,
    )
