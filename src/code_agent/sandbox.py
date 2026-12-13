"""Run Python code in a throw-away Docker container with no network."""

from pathlib import Path

import docker

from code_agent.config import WORKSPACE


def run_python(code: str, filename: str = "main.py", timeout: int = 30) -> str:
    """Write code to the workspace and run it in a `python:3.12-slim` container.

    The container has no network, 256 MB of memory and is removed afterwards.
    Only the standard library is available.

    Args:
        code: Python source to run.
        filename: File name inside the workspace; any directory part is dropped.
        timeout: Seconds before the container is killed.

    Returns:
        `exit_code=<n>` followed by the last 4000 characters of stdout and stderr,
        or `error: <type>: <message>` if the run timed out or Docker failed.
    """
    filename = Path(filename).name  # no "../" escapes out of the workspace
    WORKSPACE.mkdir(exist_ok=True)
    (WORKSPACE / filename).write_text(code, encoding="utf-8")
    c = docker.from_env().containers.run(
        "python:3.12-slim", ["python", filename], working_dir="/workspace",
        volumes={str(WORKSPACE.resolve()): {"bind": "/workspace", "mode": "rw"}},
        network_disabled=True, mem_limit="256m", pids_limit=64, detach=True)
    try:
        status = c.wait(timeout=timeout)["StatusCode"]
        return f"exit_code={status}\n{c.logs().decode()[-4000:]}"
    except Exception as e:  # requests' ReadTimeout when the run outlives `timeout`
        try:
            c.kill()
        except Exception:
            pass
        return f"error: {type(e).__name__}: {e}"
    finally:
        c.remove(force=True)


if __name__ == "__main__":
    print(run_python("print(2 + 2)"))
