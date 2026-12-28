#!/usr/bin/env python3
"""Portable path resolution and read-only guard for public CryoDyna-10177 scripts.

Pure Python 3.10 standard library (zero third-party dependencies).
No cluster-specific paths or local archive manifests are required.
Configure external tools and datasets via environment variables (see env/paths.env.example).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

PathLike = Union[str, os.PathLike[str]]

GUARD_BLOCKED_TAG = "[CRYODYNA_WRITE_GUARD_BLOCKED]"
SAFE_OUTDIR_REQUIRED_TAG = "[CRYODYNA_SAFE_OUTDIR_REQUIRED]"

PROTECTED_PUBLIC_FILES: Tuple[str, ...] = (
    "README.md",
    "DATA.md",
    "PIPELINE.md",
    "EXTERNAL_RESOURCES.md",
    "reproduce.py",
    "inputs.json",
    "expected.json",
)

PROTECTED_PUBLIC_DIRS: Tuple[str, ...] = (
    ".git",
    "data",
    "relax/inputs",
    "relax/endpoints",
    "relax/mdp",
)


class WriteProtectionError(RuntimeError):
    """Raised before mkdir/rmtree/unlink/write when a target hits a protected path."""


def sha256_file(path: PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _abs_uncollapsed(path: PathLike, base_dir: Optional[Path] = None) -> str:
    raw_str = os.fspath(path)
    if os.path.isabs(raw_str):
        return raw_str
    base_str = os.fspath(base_dir) if base_dir is not None else os.getcwd()
    if not os.path.isabs(base_str):
        base_str = os.path.join(os.getcwd(), base_str)
    return os.path.join(base_str, raw_str)


def _abs_lexical(path: PathLike, base_dir: Optional[Path] = None) -> Path:
    return Path(os.path.abspath(_abs_uncollapsed(path, base_dir=base_dir)))


def _abs_real(path: PathLike, base_dir: Optional[Path] = None) -> Path:
    return Path(os.path.realpath(_abs_uncollapsed(path, base_dir=base_dir)))


def _is_same_or_descendant(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def _is_strict_ancestor(candidate_dir: Path, protected_file: Path) -> bool:
    try:
        return len(protected_file.relative_to(candidate_dir).parts) > 0
    except ValueError:
        return False


def get_repo_root(cli_repo_root: Optional[PathLike] = None) -> Path:
    """Resolve repository root: --repo-root > CRYODYNA_ROOT > scripts/repro/paths.py parents[2]."""
    if cli_repo_root is not None and str(cli_repo_root).strip():
        return _abs_real(cli_repo_root)
    env_root = os.environ.get("CRYODYNA_ROOT", "").strip()
    if env_root:
        return _abs_real(env_root)
    return Path(__file__).resolve().parents[2]


def _which_or_default(env_keys: Tuple[str, ...], binary_name: str, fallback: str) -> Path:
    for key in env_keys:
        val = os.environ.get(key, "").strip()
        if val:
            return Path(val)
    found = shutil.which(binary_name)
    if found:
        return Path(found)
    return Path(fallback)


def get_external_paths(repo_root: Optional[Path] = None) -> Dict[str, Path]:
    """Resolve configurable external tool and dataset paths with env overrides (no cluster paths)."""
    root = repo_root if repo_root is not None else get_repo_root()
    conda_base = Path(os.environ.get("CONDA_BASE", str(Path.home() / "miniconda3")))
    avgflow_root = Path(os.environ.get("AVGFLOW_ROOT", str(Path.home() / "tools/avgflow")))
    data_dir = Path(os.environ.get("CRYODYNA_DATA_DIR", str(root / "data_10177")))
    return {
        "repo_root": root,
        "data_dir": data_dir,
        "shared_meta_dir": Path(os.environ.get("CRYODYNA_SHARED_META_DIR", str(data_dir))),
        "shared_processed_dir": Path(os.environ.get("CRYODYNA_SHARED_PROCESSED_DIR", str(root / "10177"))),
        "conda_base": conda_base,
        "gmx_bin": _which_or_default(("GMX_BIN", "REAL_GMX"), "gmx", "gmx"),
        "gmx_safe": root / "scripts/gmx_safe.sh",
        "eman2_bin": Path(
            os.environ.get(
                "EMAN2_BIN",
                str(conda_base / "envs/eman2/bin"),
            )
        ),
        "dsdp_bin": _which_or_default(("DSDP_BIN",), "DSDP", str(Path.home() / "tools/DSDP/DSDP_redocking/DSDP")),
        "dsdpflex_bin": _which_or_default(
            ("DSDPFLEX_BIN",),
            "DSDPflex",
            str(Path.home() / "tools/DSDPFlex/bin/DSDPflex"),
        ),
        "avgflow_root": avgflow_root,
        "avgflow_ckpt": Path(
            os.environ.get("AVGFLOW_CKPT", str(avgflow_root / "checkpoints/avgflow_52m_reflow_ckpt.pkl"))
        ),
        "obabel_bin": _which_or_default(
            ("OBABEL_BIN",), "obabel", str(conda_base / "envs/unidock_env/bin/obabel")
        ),
        "unidock_bin": _which_or_default(
            ("UNIDOCK_BIN",), "unidock", str(conda_base / "envs/unidock_env/bin/unidock")
        ),
    }


def default_isolated_out_dir(prefix: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    return Path(tempfile.gettempdir()) / f"{prefix}_{ts}_{os.getpid()}"


def require_explicit_out_path(
    value: Optional[PathLike],
    flag_name: str,
    script_name: str = "",
) -> Path:
    """Require an explicit output directory/file so published repo assets are never overwritten."""
    if value is None or not str(value).strip():
        who = f" ({script_name})" if script_name else ""
        raise WriteProtectionError(
            f"{SAFE_OUTDIR_REQUIRED_TAG}{who} Explicit output path required via {flag_name}."
        )
    return Path(value)


def require_out_path_or_exit(
    value: Optional[PathLike],
    flag_name: str,
    script_name: str = "",
) -> Path:
    try:
        return require_explicit_out_path(value, flag_name, script_name=script_name)
    except WriteProtectionError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)


def _protected_sets(repo_root: Path) -> Tuple[Set[Path], Set[Path]]:
    root_lex = _abs_lexical(repo_root)
    root_real = _abs_real(repo_root)
    p_files: Set[Path] = set()
    for rel in PROTECTED_PUBLIC_FILES:
        for base in (root_lex, root_real):
            p_files.add(_abs_lexical(rel, base_dir=base))
            p_files.add(_abs_real(rel, base_dir=base))
    p_dirs: Set[Path] = set()
    for drel in PROTECTED_PUBLIC_DIRS:
        for base in (root_lex, root_real):
            p_dirs.add(_abs_lexical(drel, base_dir=base))
            p_dirs.add(_abs_real(drel, base_dir=base))
    return p_files, p_dirs


def assert_safe_write_targets(
    targets: Iterable[PathLike],
    repo_root: Optional[PathLike] = None,
    base_dir: Optional[Path] = None,
) -> List[Path]:
    """Validate intended output targets against published read-only repo files/directories."""
    root = get_repo_root(repo_root)
    p_files, p_dirs = _protected_sets(root)
    checked: List[Path] = []
    for raw in targets:
        if raw is None or not str(raw).strip():
            continue
        cand_lex = _abs_lexical(raw, base_dir=base_dir)
        cand_real = _abs_real(raw, base_dir=base_dir)
        for cand in (cand_lex, cand_real):
            if cand in p_files:
                raise WriteProtectionError(
                    f"{GUARD_BLOCKED_TAG} Refusing to overwrite protected repo file: {raw} -> {cand}"
                )
            for d in p_dirs:
                if _is_same_or_descendant(cand, d):
                    raise WriteProtectionError(
                        f"{GUARD_BLOCKED_TAG} Refusing to write inside protected directory: {raw} -> {cand}"
                    )
            for pf in p_files:
                if _is_strict_ancestor(cand, pf):
                    raise WriteProtectionError(
                        f"{GUARD_BLOCKED_TAG} Refusing to target ancestor of protected file {pf}: {raw} -> {cand}"
                    )
        checked.append(cand_real)
    return checked


def assert_safe_output_path(
    target: PathLike,
    repo_root: Optional[PathLike] = None,
    base_dir: Optional[Path] = None,
) -> Path:
    assert_safe_write_targets([target], repo_root=repo_root, base_dir=base_dir)
    return _abs_real(target, base_dir=base_dir)


def enforce_safe_write_targets(
    targets: Iterable[PathLike],
    repo_root: Optional[PathLike] = None,
    base_dir: Optional[Path] = None,
) -> List[Path]:
    try:
        return assert_safe_write_targets(targets, repo_root=repo_root, base_dir=base_dir)
    except WriteProtectionError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Portable path resolver and write guard for CryoDyna-10177.")
    parser.add_argument("--repo-root", default=None, help="Repository root override.")
    parser.add_argument("--check-write", nargs="+", default=None, help="Verify output target paths are safe.")
    parser.add_argument("--print-external", action="store_true", help="Print resolved external paths.")
    args = parser.parse_args(argv)

    root = get_repo_root(args.repo_root)
    if args.print_external:
        for k, v in get_external_paths(root).items():
            print(f"{k}={v}")
    if args.check_write:
        try:
            assert_safe_write_targets(args.check_write, repo_root=root)
        except WriteProtectionError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"WRITE_GUARD_OK ({len(args.check_write)} targets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
