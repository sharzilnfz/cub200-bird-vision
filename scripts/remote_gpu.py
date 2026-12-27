#!/usr/bin/env python3
"""Unified CLI runner for free remote GPUs (Kaggle T4x2 & Google Colab T4).

Designed so both humans and autonomous agents can run GPU experiments with one
command, zero manual metadata editing, automatic output retrieval, and strict
session cleanup.

Subcommands:
  setup           Interactive one-time login for Kaggle and Google Colab.
  doctor          Check CLI installation and authentication status.
  kaggle-dataset  Create or update a private Kaggle dataset from a local folder.
  kaggle-run      Push a script to Kaggle (default NvidiaTeslaT4 = T4x2), poll
                  until completion, and download outputs/logs.
  colab-run       Run a script on a Colab GPU with optional uploads, pip installs,
                  Google Drive mount, output downloads, and guaranteed teardown.
  smoke           Run a short PyTorch + nvidia-smi GPU verification check.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

CONFIG_PATH = Path.home() / ".config" / "remote-gpu.json"
MAX_INLINE_BUNDLE_BYTES = 1_500_000  # 1.5 MB cap for --extra inline bundling

SMOKE_SCRIPT = """\
import json, os, platform, subprocess, sys
from pathlib import Path

info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "cwd": os.getcwd(),
}
try:
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    info["nvidia_smi_rc"] = smi.returncode
    info["gpus_smi"] = [line.strip() for line in smi.stdout.splitlines() if line.strip()]
except FileNotFoundError:
    info["gpus_smi"] = []

try:
    import torch
    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    info["cuda_device_count"] = torch.cuda.device_count()
    info["cuda_devices"] = [
        {
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3), 2),
        }
        for i in range(torch.cuda.device_count())
    ]
    if torch.cuda.is_available():
        x = torch.randn(512, 512, device="cuda:0")
        info["matmul_check"] = float((x @ x.T).mean().item())
except Exception as exc:
    info["torch_error"] = repr(exc)

out_path = Path("smoke_receipt.json")
out_path.write_text(json.dumps(info, indent=2) + "\\n")
print(json.dumps(info, indent=2))
if not info.get("cuda_available"):
    sys.exit(2)
"""


def _load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_config(data: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(data, indent=2) + "\n")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:50] or "gpu-job"


def _run(
    cmd: list[str],
    *,
    capture: bool = False,
    check: bool = True,
    stdin_devnull: bool = False,
    timeout: float | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    kwargs: dict = {
        "text": True,
        "cwd": str(cwd) if cwd else None,
        "timeout": timeout,
    }
    if capture:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    if stdin_devnull:
        kwargs["stdin"] = subprocess.DEVNULL
    proc = subprocess.run(cmd, **kwargs)
    if check and proc.returncode != 0:
        detail = ""
        if capture:
            detail = f"\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}{detail}")
    return proc


def _detect_kaggle_owner(explicit_owner: str | None = None) -> str:
    if explicit_owner:
        cfg = _load_config()
        if cfg.get("kaggle_owner") != explicit_owner:
            cfg["kaggle_owner"] = explicit_owner
            _save_config(cfg)
        return explicit_owner

    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        try:
            user = json.loads(kaggle_json.read_text()).get("username", "").strip()
            if user:
                return user
        except Exception:
            pass

    cfg_user = _load_config().get("kaggle_owner", "").strip()
    if cfg_user:
        return cfg_user

    # Try kaggle config view
    if shutil.which("kaggle"):
        try:
            proc = _run(["kaggle", "config", "view"], capture=True, check=False, stdin_devnull=True, timeout=15)
            m = re.search(r"username:\s*([A-Za-z0-9_-]+)", proc.stdout)
            if m and m.group(1).lower() != "none":
                return m.group(1)
        except Exception:
            pass

        # Fallback: inspect user's own kernels list
        try:
            proc = _run(
                ["kaggle", "kernels", "list", "--mine", "--page-size", "1", "--csv"],
                capture=True, check=False, stdin_devnull=True, timeout=20,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2 and "/" in lines[1].split(",")[0]:
                owner = lines[1].split(",")[0].split("/")[0].strip()
                if owner:
                    return owner
        except Exception:
            pass

    raise RuntimeError(
        "Could not auto-detect Kaggle username. Pass --owner <your-kaggle-username> once "
        "(it will be cached in ~/.config/remote-gpu.json), or set KAGGLE_USERNAME."
    )


def _colab_has_cached_auth() -> bool:
    if (Path.home() / ".config" / "colab-cli" / "token.json").exists():
        return True
    if sys.platform == "darwin":
        proc = subprocess.run(
            ["security", "find-generic-password", "-s", "google-colab-cli"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode == 0
    return False


def _kaggle_has_auth_files() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return True
    kdir = Path.home() / ".kaggle"
    for fname in ("access_token", "kaggle.json", "oauth_token.json"):
        if (kdir / fname).exists():
            return True
    # Also check platformdirs/kaggle oauth cache
    for cand in (
        Path.home() / ".kaggle" / "credentials.json",
        Path.home() / ".config" / "kaggle" / "access_token",
        Path.home() / ".config" / "kaggle" / "kaggle.json",
    ):
        if cand.exists():
            return True
    return False


# ---------------------------------------------------------------------------
# Subcommand: setup
# ---------------------------------------------------------------------------
def cmd_setup(args: argparse.Namespace) -> int:
    """Walk through one-time OAuth login for Kaggle and/or Google Colab."""
    want_kaggle = args.backend in ("kaggle", "both")
    want_colab = args.backend in ("colab", "both")

    if want_kaggle:
        if not shutil.which("kaggle"):
            print("[setup] Installing kaggle CLI via uv...")
            _run(["uv", "tool", "install", "--with", "six", "kaggle"], check=True)
        probe = _run(
            ["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
            capture=True, check=False, stdin_devnull=True, timeout=20,
        )
        authed = probe.returncode == 0 and "Authentication required" not in (probe.stdout + probe.stderr)
        if authed and not args.force:
            print("[setup] Kaggle is already authenticated.")
        else:
            print("\n=== Step 1: Kaggle OAuth Login ===")
            cmd = ["kaggle", "auth", "login"]
            if args.force:
                cmd.append("--force")
            _run(cmd, check=True)
        if args.owner:
            _detect_kaggle_owner(args.owner)
        else:
            try:
                owner = _detect_kaggle_owner(None)
                print(f"[setup] Detected Kaggle username: {owner}")
            except RuntimeError:
                entered = input("Enter your Kaggle username (from kaggle.com/<username>): ").strip()
                if entered:
                    _detect_kaggle_owner(entered)

    if want_colab:
        if not shutil.which("colab"):
            print("[setup] Installing google-colab-cli via uv...")
            _run(["uv", "tool", "install", "google-colab-cli"], check=True)
        if _colab_has_cached_auth() and not args.force:
            print("[setup] Google Colab already has cached OAuth credentials.")
        else:
            print("\n=== Step 2: Google Colab OAuth Login ===")
            print("Open the URL printed below, sign in with Google, and paste the code back here.")
            _run(["colab", "usage"], check=False)

    print("\n=== Verification (doctor) ===")
    rc = cmd_doctor(argparse.Namespace(owner=args.owner))
    if rc == 0 and args.smoke:
        rc = cmd_smoke(argparse.Namespace(backend=args.backend, owner=args.owner))
    return rc


# ---------------------------------------------------------------------------
# Subcommand: doctor
# ---------------------------------------------------------------------------
def cmd_doctor(args: argparse.Namespace) -> int:
    report: dict = {"kaggle": {}, "colab": {}}

    kaggle_bin = shutil.which("kaggle")
    report["kaggle"]["installed"] = bool(kaggle_bin)
    report["kaggle"]["path"] = kaggle_bin
    if kaggle_bin:
        ver = _run(["kaggle", "--version"], capture=True, check=False, stdin_devnull=True, timeout=10)
        report["kaggle"]["version"] = (ver.stdout or ver.stderr).strip()
        # Probe auth non-interactively
        probe = _run(
            ["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
            capture=True, check=False, stdin_devnull=True, timeout=20,
        )
        authed = probe.returncode == 0 and "Authentication required" not in (probe.stdout + probe.stderr)
        report["kaggle"]["authenticated"] = authed
        if authed:
            try:
                report["kaggle"]["owner"] = _detect_kaggle_owner(args.owner)
            except Exception as exc:
                report["kaggle"]["owner_hint"] = str(exc)
        else:
            report["kaggle"]["setup_cmd"] = "kaggle auth login  # OR save KGAT_ token to ~/.kaggle/access_token"
    else:
        report["kaggle"]["install_cmd"] = "uv tool install --with six kaggle"

    colab_bin = shutil.which("colab")
    report["colab"]["installed"] = bool(colab_bin)
    report["colab"]["path"] = colab_bin
    if colab_bin:
        ver = _run(["colab", "version"], capture=True, check=False, stdin_devnull=True, timeout=10)
        report["colab"]["version"] = (ver.stdout or ver.stderr).strip()
        if _colab_has_cached_auth():
            probe = _run(["colab", "whoami"], capture=True, check=False, stdin_devnull=True, timeout=20)
            report["colab"]["authenticated"] = probe.returncode == 0
            if probe.returncode == 0:
                report["colab"]["whoami"] = probe.stdout.strip()
            else:
                report["colab"]["auth_error"] = (probe.stderr or probe.stdout).strip()[:300]
                report["colab"]["setup_cmd"] = "colab usage"
        else:
            report["colab"]["authenticated"] = False
            report["colab"]["setup_cmd"] = "colab usage  # opens one-time Google OAuth copy-paste flow"
    else:
        report["colab"]["install_cmd"] = "uv tool install google-colab-cli"

    print(json.dumps(report, indent=2))
    both_ok = report["kaggle"].get("authenticated") or report["colab"].get("authenticated")
    return 0 if both_ok else 1


# ---------------------------------------------------------------------------
# Subcommand: kaggle-dataset
# ---------------------------------------------------------------------------
def cmd_kaggle_dataset(args: argparse.Namespace) -> int:
    if not shutil.which("kaggle"):
        raise RuntimeError("kaggle CLI not installed. Run: uv tool install --with six kaggle")

    src_dir = Path(args.dir).resolve()
    if not src_dir.is_dir():
        raise RuntimeError(f"Dataset directory does not exist: {src_dir}")

    owner = _detect_kaggle_owner(args.owner)
    slug = _slugify(args.slug)
    dataset_id = f"{owner}/{slug}"

    meta_path = src_dir / "dataset-metadata.json"
    meta = {
        "title": args.title or slug.replace("-", " ").title(),
        "id": dataset_id,
        "licenses": [{"name": getattr(args, "license", None) or "CC-BY-NC-SA-4.0"}],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    # Check if dataset already exists
    check = _run(
        ["kaggle", "datasets", "status", dataset_id],
        capture=True, check=False, stdin_devnull=True, timeout=20,
    )
    if check.returncode == 0 and "404" not in (check.stdout + check.stderr):
        print(f"[kaggle-dataset] Updating existing private dataset: {dataset_id}")
        _run(
            ["kaggle", "datasets", "version", "-p", str(src_dir), "-m", args.message, "-r", args.dir_mode],
            check=True,
        )
    else:
        print(f"[kaggle-dataset] Creating new private dataset: {dataset_id}")
        _run(
            ["kaggle", "datasets", "create", "-p", str(src_dir), "-r", args.dir_mode],
            check=True,
        )

    print(f"[kaggle-dataset] Ready: {dataset_id}  -> mounts at /kaggle/input/{slug}/")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: kaggle-run
# ---------------------------------------------------------------------------
def _build_bundled_entry(script_path: Path, extra_paths: list[Path], script_args: list[str]) -> str:
    """Create a self-extracting Python script bundling small helper modules + args."""
    repo_root = Path.cwd().resolve()
    files_b64: dict[str, str] = {}
    total_bytes = 0

    def add_file(path: Path) -> None:
        nonlocal total_bytes
        raw = path.read_bytes()
        total_bytes += len(raw)
        if total_bytes > MAX_INLINE_BUNDLE_BYTES:
            raise RuntimeError(
                f"Total --extra bundle exceeds {MAX_INLINE_BUNDLE_BYTES // 1024} KB. "
                "Upload large data/code with `kaggle-dataset` and attach via `--dataset`."
            )
        try:
            rel = str(path.resolve().relative_to(repo_root))
        except ValueError:
            rel = path.name
        files_b64[rel] = base64.b64encode(raw).decode("ascii")

    for ep in extra_paths:
        p = ep.resolve()
        if p.is_dir():
            for child in sorted(p.rglob("*.py")):
                add_file(child)
        elif p.is_file():
            add_file(p)
        else:
            raise RuntimeError(f"--extra path not found: {ep}")

    add_file(script_path)
    try:
        main_rel = str(script_path.resolve().relative_to(repo_root))
    except ValueError:
        main_rel = script_path.name

    return f'''\
"""Auto-generated Kaggle wrapper by scripts/remote_gpu.py."""
import base64
import os
from pathlib import Path
import runpy
import sys

_BUNDLE_ROOT = Path("/kaggle/working/_bundle") if Path("/kaggle/working").exists() else Path("_bundle")
_FILES = {json.dumps(files_b64, indent=2)}
_MAIN = {json.dumps(main_rel)}
_ARGS = {json.dumps(script_args)}

_sys_dirs = [str(_BUNDLE_ROOT)]
for _rel, _b64 in _FILES.items():
    _dst = _BUNDLE_ROOT / _rel
    _dst.parent.mkdir(parents=True, exist_ok=True)
    _dst.write_bytes(base64.b64decode(_b64))
    _parent = str(_dst.parent)
    if _parent not in _sys_dirs:
        _sys_dirs.append(_parent)

for _d in reversed(_sys_dirs):
    if _d not in sys.path:
        sys.path.insert(0, _d)

_main_path = _BUNDLE_ROOT / _MAIN
sys.argv = [str(_main_path)] + _ARGS
runpy.run_path(str(_main_path), run_name="__main__")
'''


def _parse_kaggle_status(text: str) -> str:
    low = text.lower()
    if "error" in low or "failed" in low:
        return "error"
    if "cancel" in low:
        return "cancelled"
    if "complete" in low:
        return "complete"
    if "running" in low:
        return "running"
    if "queued" in low or "pending" in low:
        return "queued"
    return "unknown"


def cmd_kaggle_run(args: argparse.Namespace) -> int:
    if not shutil.which("kaggle"):
        raise RuntimeError("kaggle CLI not installed. Run: uv tool install --with six kaggle")

    script_path = Path(args.script).resolve()
    if not script_path.is_file():
        raise RuntimeError(f"Script not found: {script_path}")

    owner = _detect_kaggle_owner(args.owner)
    slug = _slugify(args.slug or script_path.stem)
    kernel_ref = f"{owner}/{slug}"
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_paths = [Path(p) for p in (args.extra or [])]
    script_args = list(args.script_args or [])
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]

    datasets = []
    for ds in args.dataset or []:
        datasets.append(ds if "/" in ds else f"{owner}/{ds}")

    with tempfile.TemporaryDirectory(prefix="kaggle_stage_") as tmp:
        stage = Path(tmp)
        code_file = "kaggle_entry.py" if (extra_paths or script_args) else script_path.name
        if extra_paths or script_args:
            (stage / code_file).write_text(_build_bundled_entry(script_path, extra_paths, script_args))
        else:
            shutil.copy2(script_path, stage / code_file)

        use_gpu = args.accelerator.lower() != "none"
        metadata = {
            "id": kernel_ref,
            "title": args.title or slug.replace("-", " ").title(),
            "code_file": code_file,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": use_gpu,
            "enable_tpu": args.accelerator.lower().startswith("tpu"),
            "enable_internet": not args.no_internet,
            "dataset_sources": datasets,
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        if use_gpu:
            metadata["machine_shape"] = args.accelerator

        (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

        push_cmd = ["kaggle", "kernels", "push", "-p", str(stage)]
        if use_gpu:
            push_cmd += ["--accelerator", args.accelerator]
        if args.run_timeout:
            push_cmd += ["-t", str(args.run_timeout)]

        print(f"[kaggle-run] Pushing {kernel_ref} (accelerator={args.accelerator}, datasets={datasets})...")
        _run(push_cmd, check=True)

    if args.no_wait:
        print(f"[kaggle-run] Submitted {kernel_ref} (--no-wait). Poll with: kaggle kernels status {kernel_ref}")
        return 0

    deadline = time.monotonic() + args.timeout
    # Brief grace period so Kaggle transitions off prior version's status
    time.sleep(min(8, args.poll))
    last_raw = ""
    final_state = "timeout"

    while time.monotonic() < deadline:
        proc = _run(
            ["kaggle", "kernels", "status", kernel_ref],
            capture=True, check=False, stdin_devnull=True, timeout=30,
        )
        raw = (proc.stdout + " " + proc.stderr).strip()
        state = _parse_kaggle_status(raw)
        if raw != last_raw:
            print(f"[kaggle-run] {time.strftime('%H:%M:%S')} status={state} | {raw}", flush=True)
            last_raw = raw
        if state in ("complete", "error", "cancelled"):
            final_state = state
            break
        time.sleep(args.poll)

    print(f"[kaggle-run] Downloading outputs/logs to {out_dir} ...")
    dl = _run(
        ["kaggle", "kernels", "output", kernel_ref, "-p", str(out_dir), "-o"],
        capture=True, check=False, stdin_devnull=True, timeout=180,
    )
    if dl.stdout.strip():
        print(dl.stdout.strip())
    if dl.stderr.strip():
        print(dl.stderr.strip(), file=sys.stderr)

    # Print tail of .log file if present for immediate agent visibility
    logs = sorted(out_dir.glob("*.log"))
    if logs:
        log_text = logs[-1].read_text(errors="replace")
        tail = "\n".join(log_text.splitlines()[-40:])
        print(f"\n--- {logs[-1].name} (last 40 lines) ---\n{tail}\n--- end log ---")

    if final_state != "complete":
        print(f"[kaggle-run] FAILED: final_state={final_state}", file=sys.stderr)
        return 1
    print(f"[kaggle-run] SUCCESS: outputs saved in {out_dir}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: colab-run
# ---------------------------------------------------------------------------
def _split_mapping(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise RuntimeError(f"Expected SRC:DST mapping, got: {spec}")
    left, right = spec.split(":", 1)
    return left.strip(), right.strip()


def cmd_colab_run(args: argparse.Namespace) -> int:
    if not shutil.which("colab"):
        raise RuntimeError("colab CLI not installed. Run: uv tool install google-colab-cli")

    script_path = Path(args.script).resolve()
    if not script_path.is_file():
        raise RuntimeError(f"Script not found: {script_path}")

    script_args = list(args.script_args or [])
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]

    uploads = [_split_mapping(s) for s in (args.upload or [])]
    downloads = [_split_mapping(s) for s in (args.download or [])]
    pip_pkgs = list(args.pip or [])
    envs = list(args.env or [])
    use_gpu = args.gpu and args.gpu.lower() != "none"

    # Fast path: pure ephemeral `colab run`
    if not uploads and not downloads and not pip_pkgs and not args.drive and not args.session:
        cmd = ["colab", "run", "--timeout", "0"]
        if use_gpu:
            cmd += ["--gpu", args.gpu]
        if args.keep:
            cmd += ["--keep"]
        for kv in envs:
            cmd += ["--env", kv]
        cmd.append(str(script_path))
        cmd.extend(script_args)
        print(f"[colab-run] Ephemeral run: {' '.join(cmd)}")
        proc = subprocess.run(cmd)
        return proc.returncode

    session = args.session or f"gpu-{_slugify(script_path.stem)[:20]}-{secrets.token_hex(2)}"
    created = False
    rc = 0
    try:
        new_cmd = ["colab", "new", "-s", session]
        if use_gpu:
            new_cmd += ["--gpu", args.gpu]
        print(f"[colab-run] Provisioning session '{session}' (gpu={args.gpu})...")
        _run(new_cmd, check=True)
        created = True

        if args.drive:
            print(f"[colab-run] Mounting Google Drive in '{session}'...")
            _run(["colab", "drivemount", "-s", session], check=True)

        if pip_pkgs:
            print(f"[colab-run] Installing packages: {pip_pkgs}")
            _run(["colab", "install", "-s", session, *pip_pkgs], check=True)

        for local_p, remote_p in uploads:
            lp = Path(local_p).resolve()
            if not lp.exists():
                raise RuntimeError(f"Upload file not found: {lp}")
            print(f"[colab-run] Uploading {lp} -> {remote_p}")
            _run(["colab", "upload", "-s", session, str(lp), remote_p], check=True)

        remote_script = f"/content/{script_path.name}"
        _run(["colab", "upload", "-s", session, str(script_path), remote_script], check=True)

        # Execute via python3 -u so live logs flush, sys.argv works, and non-zero exits raise
        runner_snippet = (
            "import subprocess, sys\n"
            f"cmd = [sys.executable, '-u', {json.dumps(remote_script)}] + {json.dumps(script_args)}\n"
            "res = subprocess.run(cmd)\n"
            "if res.returncode != 0:\n"
            "    raise SystemExit(res.returncode)\n"
        )
        exec_cmd = ["colab", "exec", "-s", session, "--timeout", "0"]
        for kv in envs:
            exec_cmd += ["--env", kv]

        print(f"[colab-run] Executing {remote_script} ...")
        proc = subprocess.run(exec_cmd, input=runner_snippet, text=True)
        rc = proc.returncode

        for remote_p, local_p in downloads:
            lp = Path(local_p).resolve()
            lp.parent.mkdir(parents=True, exist_ok=True)
            print(f"[colab-run] Downloading {remote_p} -> {lp}")
            dl = _run(["colab", "download", "-s", session, remote_p, str(lp)], check=False)
            if dl.returncode != 0 and rc == 0:
                rc = dl.returncode
    finally:
        if created and not args.keep:
            print(f"[colab-run] Stopping session '{session}' to protect free GPU quota...")
            _run(["colab", "stop", "-s", session], check=False, stdin_devnull=True)
        elif created and args.keep:
            print(f"[colab-run] Session '{session}' kept alive (--keep). Stop later: colab stop -s {session}")

    return rc


# ---------------------------------------------------------------------------
# Subcommand: smoke
# ---------------------------------------------------------------------------
def cmd_smoke(args: argparse.Namespace) -> int:
    backends = ["kaggle", "colab"] if args.backend == "both" else [args.backend]
    rc = 0
    with tempfile.TemporaryDirectory(prefix="gpu_smoke_") as tmp:
        smoke_py = Path(tmp) / "gpu_smoke_test.py"
        smoke_py.write_text(SMOKE_SCRIPT)

        for backend in backends:
            print(f"\n=== Smoke test: {backend} ===")
            if backend == "kaggle":
                out_dir = Path(tmp) / "kaggle_out"
                ns = argparse.Namespace(
                    script=str(smoke_py),
                    slug="remote-gpu-smoke-test",
                    title="Remote GPU Smoke Test",
                    owner=args.owner,
                    dataset=[],
                    extra=[],
                    accelerator="NvidiaTeslaT4",
                    out=str(out_dir),
                    poll=10,
                    timeout=600,
                    run_timeout=300,
                    no_internet=False,
                    no_wait=False,
                    script_args=[],
                )
                rc |= cmd_kaggle_run(ns)
            elif backend == "colab":
                out_file = Path(tmp) / "colab_smoke_receipt.json"
                ns = argparse.Namespace(
                    script=str(smoke_py),
                    gpu="T4",
                    upload=[],
                    download=[f"/content/smoke_receipt.json:{out_file}"],
                    pip=[],
                    drive=False,
                    env=[],
                    session=None,
                    keep=False,
                    script_args=[],
                )
                rc |= cmd_colab_run(ns)
    return rc


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified free GPU runner for Kaggle (T4x2) and Google Colab (T4).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    st = sub.add_parser("setup", help="One-time OAuth login for Kaggle and/or Google Colab.")
    st.add_argument("--backend", choices=("kaggle", "colab", "both"), default="both")
    st.add_argument("--owner", help="Your Kaggle username (cached in ~/.config/remote-gpu.json).")
    st.add_argument("--force", action="store_true", help="Re-authenticate even if already logged in.")
    st.add_argument("--smoke", action="store_true", help="Also run a live GPU smoke test after login.")
    st.set_defaults(func=cmd_setup)

    doc = sub.add_parser("doctor", help="Check Kaggle & Colab CLI installation and auth status.")
    doc.add_argument("--owner", help="Optional Kaggle username to save as default.")
    doc.set_defaults(func=cmd_doctor)

    kds = sub.add_parser("kaggle-dataset", help="Create or update a private Kaggle dataset.")
    kds.add_argument("--dir", required=True, help="Local directory containing dataset files.")
    kds.add_argument("--slug", required=True, help="Dataset slug (e.g. wimans-cache).")
    kds.add_argument("--title", help="Human-readable dataset title.")
    kds.add_argument("--owner", help="Kaggle username (auto-detected if omitted).")
    kds.add_argument("--message", "-m", default="Update dataset cache", help="Version update note.")
    kds.add_argument("--license", default="CC-BY-NC-SA-4.0", help="Kaggle license identifier (default: CC-BY-NC-SA-4.0).")
    kds.add_argument("--dir-mode", choices=("zip", "tar", "skip"), default="zip")
    kds.set_defaults(func=cmd_kaggle_dataset)

    kr = sub.add_parser("kaggle-run", help="Push, wait, and pull outputs from a Kaggle GPU kernel.")
    kr.add_argument("--script", required=True, help="Entry Python script to execute.")
    kr.add_argument("--slug", help="Kaggle kernel slug (defaults to script filename).")
    kr.add_argument("--title", help="Kaggle kernel title.")
    kr.add_argument("--owner", help="Kaggle username (auto-detected if omitted).")
    kr.add_argument("--dataset", action="append", default=[], help="Attach private/public Kaggle dataset (<owner>/<slug> or <slug>). Repeatable.")
    kr.add_argument("--extra", action="append", default=[], help="Extra helper .py file or directory to bundle (<1.5 MB total). Repeatable.")
    kr.add_argument("--accelerator", default="NvidiaTeslaT4", help="Kaggle accelerator (default: NvidiaTeslaT4 = T4x2; use 'none' for CPU).")
    kr.add_argument("--out", default="./kaggle_outputs", help="Local folder to download kernel outputs and logs.")
    kr.add_argument("--poll", type=int, default=15, help="Status polling interval in seconds.")
    kr.add_argument("--timeout", type=int, default=7200, help="Local wait timeout in seconds.")
    kr.add_argument("--run-timeout", type=int, default=None, help="Kaggle server-side execution limit in seconds.")
    kr.add_argument("--no-internet", action="store_true", help="Disable outbound internet in kernel.")
    kr.add_argument("--no-wait", action="store_true", help="Submit asynchronously and exit immediately.")
    kr.add_argument("script_args", nargs=argparse.REMAINDER, help="Optional arguments after `--` forwarded to the script.")
    kr.set_defaults(func=cmd_kaggle_run)

    cr = sub.add_parser("colab-run", help="Run a script on a Google Colab GPU with automatic cleanup.")
    cr.add_argument("--script", required=True, help="Entry Python script to execute.")
    cr.add_argument("--gpu", default="T4", help="GPU type (T4 on Free; L4/A100/H100 on Pro; 'none' for CPU).")
    cr.add_argument("--upload", action="append", default=[], help="Upload LOCAL:REMOTE before running. Repeatable.")
    cr.add_argument("--download", action="append", default=[], help="Download REMOTE:LOCAL after running. Repeatable.")
    cr.add_argument("--pip", action="append", default=[], help="Extra pip package(s) to install on VM. Repeatable.")
    cr.add_argument("--drive", action="store_true", help="Mount Google Drive at /content/drive.")
    cr.add_argument("--env", action="append", default=[], help="Remote env var KEY=VALUE. Repeatable.")
    cr.add_argument("--session", help="Reuse or name a specific Colab session.")
    cr.add_argument("--keep", action="store_true", help="Keep session alive after completion (default: always stop).")
    cr.add_argument("script_args", nargs=argparse.REMAINDER, help="Optional arguments after `--` forwarded to the script.")
    cr.set_defaults(func=cmd_colab_run)

    sm = sub.add_parser("smoke", help="Run a quick PyTorch + nvidia-smi GPU verification check.")
    sm.add_argument("--backend", choices=("kaggle", "colab", "both"), default="both")
    sm.add_argument("--owner", help="Kaggle username (auto-detected if omitted).")
    sm.set_defaults(func=cmd_smoke)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"[remote_gpu] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
