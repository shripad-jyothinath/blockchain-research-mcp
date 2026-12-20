"""Cross-harness installer and dataset bootstrap CLI for Blockchain Research MCP."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

import httpx

from .config import (
    DEFAULT_DATA_ASSET,
    DEFAULT_GITHUB_REPO,
    DEFAULT_RELEASE_TAG,
    PACKAGE_ROOT,
    user_cache_data_dir,
)

HARNESS_CHOICES = (
    "claude-code",
    "antigravity",
    "opencode",
    "codex",
    "cursor",
    "vscode",
)


def default_command_spec(data_dir: Path | None = None, *, use_uvx: bool = False) -> tuple[str, list[str], dict[str, str]]:
    """Return (command, args, env) suitable for local venv or uvx invocation."""
    env: dict[str, str] = {}
    if data_dir is not None:
        env["BLOCKCHAIN_MCP_DATA_DIR"] = str(data_dir.expanduser().resolve())

    if use_uvx:
        return (
            "uvx",
            ["--from", f"git+https://github.com/{DEFAULT_GITHUB_REPO}.git", "blockchain-research-mcp"],
            env,
        )

    venv_bin = PACKAGE_ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin") / "blockchain-research-mcp"
    if venv_bin.exists():
        return (str(venv_bin), [], env)

    which_bin = shutil.which("blockchain-research-mcp")
    if which_bin:
        return (which_bin, [], env)

    return (
        "uvx",
        ["--from", f"git+https://github.com/{DEFAULT_GITHUB_REPO}.git", "blockchain-research-mcp"],
        env,
    )


def _target_data_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    local_data = PACKAGE_ROOT / "data"
    if (PACKAGE_ROOT / "pyproject.toml").exists() and (local_data / "blockchain_research.db").exists():
        return local_data
    return user_cache_data_dir()


def download_release_data(
    *,
    data_dir: Path,
    repo: str = DEFAULT_GITHUB_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    asset: str = DEFAULT_DATA_ASSET,
    url: str | None = None,
    force: bool = False,
) -> Path:
    """Download and extract the prebuilt 160k+ paper corpus archive from GitHub Releases."""
    data_dir.mkdir(parents=True, exist_ok=True)
    db_file = data_dir / "blockchain_research.db"
    if db_file.exists() and not force:
        print(f"[data] Database already present at {db_file}; skipping download (pass --force to overwrite).")
        return data_dir

    download_url = url or f"https://github.com/{repo}/releases/download/{tag}/{asset}"
    tmp_archive = data_dir / f"{asset}.part"
    print(f"[data] Downloading corpus archive from {download_url} -> {data_dir}")

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        with client.stream("GET", download_url) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            written = 0
            last_pct = -1
            with open(tmp_archive, "wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    out.write(chunk)
                    written += len(chunk)
                    if total > 0:
                        pct = int((written * 100) / total)
                        if pct >= last_pct + 5 or pct == 100:
                            last_pct = pct
                            mb = written / (1024 * 1024)
                            tot_mb = total / (1024 * 1024)
                            print(f"[data]   {mb:.1f} / {tot_mb:.1f} MB ({pct}%)", flush=True)

    print(f"[data] Extracting archive into {data_dir}...")
    with tarfile.open(tmp_archive, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe archive entry rejected: {member.name}")
        tf.extractall(path=data_dir)
    tmp_archive.unlink(missing_ok=True)

    if not db_file.exists():
        raise FileNotFoundError(f"Expected {db_file} after extracting archive, check archive layout.")
    print(f"[data] Ready: {db_file} ({db_file.stat().st_size / (1024 * 1024):.1f} MB)")
    return data_dir


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return parsed


def _write_json_dict(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _merge_mcp_servers_json(path: Path, name: str, entry: dict[str, Any], root_key: str = "mcpServers") -> Path:
    data = _load_json_dict(path)
    section = data.setdefault(root_key, {})
    if not isinstance(section, dict):
        raise ValueError(f"Expected '{root_key}' object in {path}")
    section[name] = entry
    _write_json_dict(path, data)
    return path


def _merge_opencode_json(path: Path, name: str, cmd: str, args: list[str], env: dict[str, str]) -> Path:
    data = _load_json_dict(path)
    data.setdefault("$schema", "https://opencode.ai/config.json")
    mcp = data.setdefault("mcp", {})
    servers = mcp.setdefault("servers", {})
    entry: dict[str, Any] = {
        "type": "local",
        "command": [cmd, *args],
        "protocol": "legacy",
    }
    if env:
        entry["environment"] = env
    servers[name] = entry
    _write_json_dict(path, data)
    return path


def _merge_codex_toml(path: Path, name: str, cmd: str, args: list[str], env: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""

    header = f"[mcp_servers.{name}]"
    block_lines = [header, f'command = {json.dumps(cmd)}']
    if args:
        block_lines.append(f"args = {json.dumps(args)}")
    if env:
        pairs = ", ".join(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in env.items())
        block_lines.append(f"env = {{ {pairs} }}")
    new_block = "\n".join(block_lines) + "\n"

    # Replace existing [mcp_servers.<name>] section if present, else append cleanly.
    pattern = re.compile(rf"(?ms)^\[mcp_servers\.{re.escape(name)}\]\s*\n(?:(?!^\[).*\n)*")
    if pattern.search(existing):
        updated = pattern.sub(new_block, existing)
    else:
        sep = "" if (not existing or existing.endswith("\n\n")) else ("\n" if existing.endswith("\n") else "\n\n")
        updated = existing + sep + new_block
    path.write_text(updated, encoding="utf-8")
    return path


def _copy_skills(dest_skills_dir: Path) -> list[str]:
    src_skills_dir = PACKAGE_ROOT / "skills"
    if not src_skills_dir.exists():
        return []
    copied: list[str] = []
    for skill_dir in sorted(src_skills_dir.iterdir()):
        if not skill_dir.is_dir() or not (skill_dir / "SKILL.md").exists():
            continue
        target = dest_skills_dir / skill_dir.name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(skill_dir / "SKILL.md", target / "SKILL.md")
        copied.append(skill_dir.name)
    return copied


def install_harness(
    harness: str,
    *,
    cmd: str,
    args: list[str],
    env: dict[str, str],
    project_dir: Path | None = None,
    with_skills: bool = True,
) -> dict[str, Any]:
    """Configure blockchain-research MCP for a specific coding harness."""
    name = "blockchain-research"
    stdio_entry: dict[str, Any] = {"type": "stdio", "command": cmd, "args": args}
    if env:
        stdio_entry["env"] = env

    skills_copied: list[str] = []
    if harness == "claude-code":
        cfg_path = (project_dir / ".mcp.json") if project_dir else (Path.home() / ".claude.json")
        _merge_mcp_servers_json(cfg_path, name, stdio_entry, root_key="mcpServers")
        if with_skills:
            skills_base = (project_dir / ".claude" / "skills") if project_dir else (Path.home() / ".claude" / "skills")
            skills_copied = _copy_skills(skills_base)
    elif harness == "antigravity":
        cfg_path = (
            (project_dir / "mcp.json")
            if project_dir
            else (Path.home() / ".gemini" / "config" / "mcp_config.json")
        )
        ag_entry: dict[str, Any] = {"command": cmd, "args": args}
        if env:
            ag_entry["env"] = env
        if project_dir:
            ag_entry["type"] = "stdio"
        _merge_mcp_servers_json(cfg_path, name, ag_entry, root_key="mcpServers")
        if with_skills and not project_dir:
            skills_copied = _copy_skills(Path.home() / ".gemini" / "config" / "skills")
    elif harness == "opencode":
        cfg_path = (
            (project_dir / "opencode.json")
            if project_dir
            else (Path.home() / ".config" / "opencode" / "opencode.json")
        )
        _merge_opencode_json(cfg_path, name, cmd, args, env)
        if with_skills:
            skills_base = (project_dir / ".opencode" / "skills") if project_dir else (Path.home() / ".config" / "opencode" / "skills")
            skills_copied = _copy_skills(skills_base)
    elif harness == "codex":
        cfg_path = (project_dir / ".codex" / "config.toml") if project_dir else (Path.home() / ".codex" / "config.toml")
        _merge_codex_toml(cfg_path, name, cmd, args, env)
        if with_skills:
            skills_base = (project_dir / ".codex" / "skills") if project_dir else (Path.home() / ".codex" / "skills")
            skills_copied = _copy_skills(skills_base)
    elif harness == "cursor":
        cfg_path = (project_dir / ".cursor" / "mcp.json") if project_dir else (Path.home() / ".cursor" / "mcp.json")
        cursor_entry: dict[str, Any] = {"command": cmd, "args": args}
        if env:
            cursor_entry["env"] = env
        _merge_mcp_servers_json(cfg_path, name, cursor_entry, root_key="mcpServers")
    elif harness == "vscode":
        base = project_dir if project_dir else Path.cwd()
        cfg_path = base / ".vscode" / "mcp.json"
        _merge_mcp_servers_json(cfg_path, name, stdio_entry, root_key="servers")
    else:
        raise ValueError(f"Unsupported harness: {harness}")

    return {"harness": harness, "config_path": str(cfg_path), "skills_installed": skills_copied}


def print_configs(cmd: str, args: list[str], env: dict[str, str]) -> None:
    print("=== Claude Code (.mcp.json or ~/.claude.json) ===")
    claude_entry = {"mcpServers": {"blockchain-research": {"type": "stdio", "command": cmd, "args": args, **({"env": env} if env else {})}}}
    print(json.dumps(claude_entry, indent=2))

    print("\n=== OpenCode (opencode.json or ~/.config/opencode/opencode.json) ===")
    oc_entry = {
        "$schema": "https://opencode.ai/config.json",
        "mcp": {
            "servers": {
                "blockchain-research": {
                    "type": "local",
                    "command": [cmd, *args],
                    "protocol": "legacy",
                    **({"environment": env} if env else {}),
                }
            }
        },
    }
    print(json.dumps(oc_entry, indent=2))

    print("\n=== Antigravity (~/.gemini/config/mcp_config.json) ===")
    ag_entry = {"mcpServers": {"blockchain-research": {"command": cmd, "args": args, **({"env": env} if env else {})}}}
    print(json.dumps(ag_entry, indent=2))

    print("\n=== Codex (~/.codex/config.toml) ===")
    print("[mcp_servers.blockchain-research]")
    print(f"command = {json.dumps(cmd)}")
    if args:
        print(f"args = {json.dumps(args)}")
    if env:
        pairs = ", ".join(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in env.items())
        print(f"env = {{ {pairs} }}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap data & install MCP configs for coding harnesses.")
    parser.add_argument("--download-data", action="store_true", help="Download the prebuilt 160k+ paper SQLite & vector corpus from GitHub Releases.")
    parser.add_argument("--force", action="store_true", help="Re-download even if blockchain_research.db already exists.")
    parser.add_argument("--data-dir", help="Target directory for database & embeddings.")
    parser.add_argument("--repo", default=DEFAULT_GITHUB_REPO, help="GitHub owner/repo hosting the release archive.")
    parser.add_argument("--tag", default=DEFAULT_RELEASE_TAG, help="Release tag containing the corpus archive.")
    parser.add_argument("--url", help="Custom archive URL override.")
    parser.add_argument(
        "--install-harness",
        nargs="+",
        choices=[*HARNESS_CHOICES, "all"],
        help="Configure MCP server + skills for one or more harnesses.",
    )
    parser.add_argument("--project-dir", help="Install project-scoped config in this directory instead of user global config.")
    parser.add_argument("--uvx", action="store_true", help="Write portable uvx command entries instead of local venv path.")
    parser.add_argument("--no-skills", action="store_true", help="Do not copy SKILL.md files into the target harness.")
    parser.add_argument("--print-configs", action="store_true", help="Print JSON/TOML MCP config snippets for all harnesses.")

    args = parser.parse_args(argv)
    if not (args.download_data or args.install_harness or args.print_configs):
        parser.print_help()
        return 0

    data_dir = _target_data_dir(args.data_dir)
    if args.download_data:
        download_release_data(
            data_dir=data_dir,
            repo=args.repo,
            tag=args.tag,
            url=args.url,
            force=args.force,
        )

    cmd, cmd_args, env = default_command_spec(data_dir=data_dir, use_uvx=args.uvx)

    if args.print_configs:
        print_configs(cmd, cmd_args, env)

    if args.install_harness:
        targets = list(HARNESS_CHOICES) if "all" in args.install_harness else list(dict.fromkeys(args.install_harness))
        proj = Path(args.project_dir).expanduser().resolve() if args.project_dir else None
        for h in targets:
            res = install_harness(
                h,
                cmd=cmd,
                args=cmd_args,
                env=env,
                project_dir=proj,
                with_skills=not args.no_skills,
            )
            print(json.dumps(res))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
