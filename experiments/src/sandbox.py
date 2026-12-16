"""Run LeetCodeDataset programs in a locked-down Docker container (experiments/protocol.md, Generation study)."""
import subprocess
import time
import uuid


def image_id(tag: str) -> str | None:
    p = subprocess.run(["docker", "image", "inspect", tag, "--format", "{{.Id}}"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def check_image(tag: str, expected_id: str) -> None:
    """Refuse to score unless the tag is the exact image the reference check ran on (rebuilds change the id)."""
    found = image_id(tag)
    if found != expected_id:
        raise RuntimeError(f"sandbox image {tag} is {found}, expected {expected_id} from the reference check; "
                           "do not rebuild between the reference check and scoring")


def program(problem: dict, code: str) -> str:
    return f"{problem['prompt']}\n{code}\n{problem['test']}\ncheck({problem['entry_point']})\n"


def docker_args(cfg: dict, name: str) -> list[str]:
    return ["docker", "run", "--rm", "-i", "--pull", "never", "--name", name, "--network", "none", "--read-only",
            "--tmpfs", f"/tmp:rw,size={cfg['tmpfs_size']}", "--user", "65534:65534",
            "--cpus", str(cfg["cpus"]), "--memory", cfg["memory"], "--memory-swap", cfg["memory"],
            "--pids-limit", str(cfg["pids_limit"]), "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
            cfg["image_tag"], "python", "-"]


def run(cfg: dict, source: str) -> dict:
    """Pass = exit code 0 within cfg['timeout_s'] seconds wall time (container killed on timeout)."""
    name = f"codeqa-sbx-{uuid.uuid4().hex[:12]}"
    start = time.monotonic()
    try:
        p = subprocess.run(docker_args(cfg, name), input=source, capture_output=True, text=True,
                           timeout=cfg["timeout_s"])
        if p.returncode == 125:  # docker itself failed (e.g. missing image); never a program outcome
            raise RuntimeError(f"docker run failed: {p.stderr.strip()}")
        status = "pass" if p.returncode == 0 else "fail"
        out = {"returncode": p.returncode, "stderr_tail": p.stderr[-2000:]}
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        status, out = "timeout", {"returncode": None, "stderr_tail": ""}
    return {"status": status, "passed": status == "pass", "seconds": round(time.monotonic() - start, 2), **out}
