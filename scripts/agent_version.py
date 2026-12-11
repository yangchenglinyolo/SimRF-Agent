"""Self-contained RF-Agent version, snapshot, changelog, and rollback CLI (no git required)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^v\d+\.\d+\.\d+$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions_dir(root: Path) -> Path:
    return root / "runs" / "rf_agent" / "agent_versions"


def _normalize_relpath(raw: str, root: Path) -> Path:
    p = Path(raw)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    rel = resolved.relative_to(root.resolve())
    return rel


def _render_changelog_section(manifest: dict[str, Any]) -> str:
    ver = manifest["version"]
    lines = [
        f"## {ver} - {manifest['title']} ({manifest['timestamp']})",
        "",
        f"- **Summary**: {manifest['summary']}",
        f"- **Verification**: {manifest.get('evidence') or 'Pending'}",
        f"- **Rollback**: `python scripts/agent_version.py rollback {ver}`",
        "- **Files**:",
    ]
    for entry in manifest["files"]:
        lines.append(
            f"  - `{entry['path']}` (`sha256:{entry['sha256'][:12]}`, {entry['bytes']} bytes)"
        )
    lines.append("")
    return "\n".join(lines)


def _upsert_changelog(root: Path, manifest: dict[str, Any]) -> Path:
    cl_path = root / "AGENT_CHANGELOG.md"
    header = "# RF-Agent Version & Change Log\n\n> Auto-managed by `scripts/agent_version.py`. Every version stores verified SHA-256 snapshots under `runs/rf_agent/agent_versions/<version>/` for deterministic rollback.\n\n"
    section = _render_changelog_section(manifest)
    if not cl_path.is_file():
        cl_path.write_text(header + section, encoding="utf-8")
        return cl_path
    existing = cl_path.read_text(encoding="utf-8")
    marker = f"## {manifest['version']} - "
    if marker in existing:
        parts = existing.split(marker, 1)
        tail = parts[1]
        next_idx = tail.find("\n## ")
        rest = tail[next_idx + 1 :] if next_idx != -1 else ""
        updated = parts[0].rstrip() + "\n\n" + section + (("\n" + rest.lstrip()) if rest else "")
        cl_path.write_text(updated.rstrip() + "\n", encoding="utf-8")
    else:
        body = existing
        if body.startswith("# RF-Agent Version & Change Log"):
            first_sec = body.find("\n## ")
            if first_sec != -1:
                cl_path.write_text(
                    body[:first_sec].rstrip() + "\n\n" + section + "\n" + body[first_sec + 1 :].lstrip(),
                    encoding="utf-8",
                )
                return cl_path
        cl_path.write_text(body.rstrip() + "\n\n" + section, encoding="utf-8")
    return cl_path


def record_version(
    *,
    version: str,
    title: str,
    summary: str,
    files: list[str],
    evidence: str = "",
    root: Path = ROOT,
    force: bool = False,
    allow_pending: bool = False,
) -> dict[str, Any]:
    """Record a new RF-Agent code snapshot, update rf_agent/VERSION, and write AGENT_CHANGELOG.md."""
    root = Path(root).resolve()
    ver = version.strip()
    if not SEMVER_RE.fullmatch(ver):
        raise ValueError(f"Version {ver!r} must follow semantic format vX.Y.Z (e.g. v0.5.0)")
    ver_dir = _versions_dir(root) / ver
    if (ver_dir / "manifest.json").is_file() and not force:
        raise FileExistsError(f"Version {ver} already exists; pass --force to overwrite")
    if not evidence.strip() and not allow_pending:
        raise ValueError("Verification --evidence is required (or pass --allow-pending explicitly)")
    snap_dir = ver_dir / "snapshot"
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)

    file_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in files:
        rel = _normalize_relpath(raw, root)
        rel_posix = rel.as_posix()
        if rel_posix in seen:
            continue
        seen.add(rel_posix)
        src = root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Snapshot file not found: {src}")
        dst = snap_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        file_records.append(
            {
                "path": rel_posix,
                "sha256": _sha256_file(src),
                "bytes": src.stat().st_size,
            }
        )

    manifest: dict[str, Any] = {
        "schema": "rfdesignbench.agent_version.v1",
        "version": ver,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "title": title.strip(),
        "summary": summary.strip(),
        "evidence": evidence.strip(),
        "files": file_records,
    }
    (ver_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    ver_file = root / "rf_agent" / "VERSION"
    ver_file.parent.mkdir(parents=True, exist_ok=True)
    ver_file.write_text(ver.lstrip("v") + "\n", encoding="utf-8")
    cl_path = _upsert_changelog(root, manifest)
    manifest["changelog_path"] = str(cl_path)
    manifest["manifest_path"] = str(ver_dir / "manifest.json")
    return manifest


def list_versions(*, root: Path = ROOT) -> list[dict[str, Any]]:
    """Return all recorded RF-Agent version manifests ordered by timestamp."""
    root = Path(root).resolve()
    vdir = _versions_dir(root)
    if not vdir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for mp in sorted(vdir.glob("*/manifest.json")):
        if mp.parent.name.startswith("_"):
            continue
        out.append(json.loads(mp.read_text(encoding="utf-8")))
    out.sort(key=lambda m: str(m.get("timestamp") or ""))
    return out


def _append_rollback_changelog(
    root: Path,
    *,
    target_ver: str,
    ts: str,
    backup_dir: Path | None,
    changed_files: list[str],
    newer_files: list[str],
) -> None:
    cl_path = root / "AGENT_CHANGELOG.md"
    lines = [
        f"## Rollback -> {target_ver} ({ts})",
        "",
        f"- **Target Version**: `{target_ver}`",
        f"- **Pre-Rollback Backup**: `{backup_dir}`" if backup_dir else "- **Pre-Rollback Backup**: None",
        f"- **Restored Changed Files ({len(changed_files)})**: {', '.join(f'`{p}`' for p in changed_files) or 'None (already identical)'}",
    ]
    if newer_files:
        lines.append(
            f"- **Warning (files added in newer versions left on disk)**: {', '.join(f'`{p}`' for p in newer_files)}"
        )
    lines.append("")
    section = "\n".join(lines)
    if not cl_path.is_file():
        cl_path.write_text("# RF-Agent Version & Change Log\n\n" + section, encoding="utf-8")
        return
    body = cl_path.read_text(encoding="utf-8")
    first_sec = body.find("\n## ")
    if first_sec != -1:
        cl_path.write_text(
            body[:first_sec].rstrip() + "\n\n" + section + "\n" + body[first_sec + 1 :].lstrip(),
            encoding="utf-8",
        )
    else:
        cl_path.write_text(body.rstrip() + "\n\n" + section, encoding="utf-8")


def rollback_version(
    *,
    version: str,
    dry_run: bool = False,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Verify SHA-256 hashes of snapshot files, back up current workspace files, and restore target version."""
    root = Path(root).resolve()
    ver = version.strip()
    ver_dir = _versions_dir(root) / ver
    mp = ver_dir / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"No recorded version manifest for {ver!r}: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    snap_dir = ver_dir / "snapshot"

    # Integrity verification pass before mutating any file
    verified: list[tuple[Path, Path, str]] = []
    target_paths: set[str] = set()
    for entry in manifest["files"]:
        rel_posix = entry["path"]
        target_paths.add(rel_posix)
        snap_file = snap_dir / rel_posix
        if not snap_file.is_file():
            raise FileNotFoundError(f"Snapshot missing file for {ver}: {snap_file}")
        actual_sha = _sha256_file(snap_file)
        if actual_sha != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch in snapshot for {rel_posix}: expected {entry['sha256']}, got {actual_sha}"
            )
        verified.append((snap_file, root / rel_posix, rel_posix))

    # Warn about files introduced in versions recorded after the rollback target
    target_ts = str(manifest.get("timestamp") or "")
    newer_files: list[str] = []
    seen_newer: set[str] = set()
    for m in list_versions(root=root):
        if str(m.get("timestamp") or "") > target_ts:
            for entry in m.get("files") or []:
                rp = str(entry.get("path") or "")
                if rp and rp not in target_paths and rp not in seen_newer and (root / rp).is_file():
                    seen_newer.add(rp)
                    newer_files.append(rp)

    backup_dir: Path | None = None
    if not dry_run:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = _versions_dir(root) / "_backups" / f"pre_rollback_{stamp}_to_{ver}"
        b_snap = backup_dir / "snapshot"
        b_snap.mkdir(parents=True, exist_ok=True)
        backed_up: list[dict[str, Any]] = []
        for _sf, dst_file, rel_posix in verified:
            if dst_file.is_file():
                b_dst = b_snap / rel_posix
                b_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst_file, b_dst)
                backed_up.append({"path": rel_posix, "sha256": _sha256_file(dst_file)})
        (backup_dir / "backup_manifest.json").write_text(
            json.dumps(
                {
                    "schema": "rfdesignbench.rollback_backup.v1",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "target_version": ver,
                    "files": backed_up,
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    changes: list[dict[str, Any]] = []
    changed_paths: list[str] = []
    for snap_file, dst_file, rel_posix in verified:
        cur_sha = _sha256_file(dst_file) if dst_file.is_file() else None
        changed = cur_sha != _sha256_file(snap_file)
        diff_lines: list[str] = []
        if changed and dst_file.is_file():
            cur_txt = dst_file.read_text(encoding="utf-8", errors="replace").splitlines()
            snap_txt = snap_file.read_text(encoding="utf-8", errors="replace").splitlines()
            diff_lines = list(
                difflib.unified_diff(cur_txt, snap_txt, fromfile=f"current/{rel_posix}", tofile=f"{ver}/{rel_posix}", n=2)
            )[:40]
        changes.append({"path": rel_posix, "changed": changed, "diff_preview": diff_lines})
        if changed:
            changed_paths.append(rel_posix)
        if not dry_run and changed:
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snap_file, dst_file)

    if not dry_run:
        (root / "rf_agent" / "VERSION").write_text(ver.lstrip("v") + "\n", encoding="utf-8")
        _append_rollback_changelog(
            root,
            target_ver=ver,
            ts=datetime.now(timezone.utc).isoformat(),
            backup_dir=backup_dir,
            changed_files=changed_paths,
            newer_files=newer_files,
        )

    return {
        "version": ver,
        "dry_run": dry_run,
        "files": changes,
        "newer_files_not_in_target": newer_files,
        "backup_dir": str(backup_dir) if backup_dir else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RF-Agent version snapshot & rollback tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record a snapshot version and update AGENT_CHANGELOG.md")
    p_rec.add_argument("--version", required=True)
    p_rec.add_argument("--title", required=True)
    p_rec.add_argument("--summary", required=True)
    p_rec.add_argument("--files", nargs="+", required=True)
    p_rec.add_argument("--evidence", default="")
    p_rec.add_argument("--force", action="store_true")
    p_rec.add_argument("--allow-pending", action="store_true")
    p_rec.add_argument("--root", default=str(ROOT))

    p_list = sub.add_parser("list", help="List recorded versions")
    p_list.add_argument("--root", default=str(ROOT))

    p_rb = sub.add_parser("rollback", help="Verify snapshot SHA-256 and restore files to a version")
    p_rb.add_argument("version")
    p_rb.add_argument("--dry-run", action="store_true")
    p_rb.add_argument("--root", default=str(ROOT))

    args = parser.parse_args(argv)
    if args.cmd == "record":
        res = record_version(
            version=args.version,
            title=args.title,
            summary=args.summary,
            files=args.files,
            evidence=args.evidence,
            root=Path(args.root),
            force=args.force,
            allow_pending=args.allow_pending,
        )
        print(json.dumps({"version": res["version"], "files": len(res["files"]), "manifest_path": res["manifest_path"]}, ensure_ascii=False))
        return 0
    if args.cmd == "list":
        for m in list_versions(root=Path(args.root)):
            print(f"{m['version']:10s} | {m['timestamp']} | {len(m['files']):2d} files | {m['title']}")
        return 0
    if args.cmd == "rollback":
        res = rollback_version(version=args.version, dry_run=args.dry_run, root=Path(args.root))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
