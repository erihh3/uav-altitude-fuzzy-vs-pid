"""SHA-256 helpers for scenario sets, configs and frozen parameter sets.

Stdlib only. A sums file uses the `sha256sum` text format, one `<64 hex>␠␠<repo-relative path>` line per
file, so `sha256sum -c <sums file>` works from the repo root. Sums files are append-only: a path is
listed once and never rewritten.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

_CHUNK = 1 << 20  # bytes read per call in sha256_file
_HEX_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"([0-9a-f]{64}) [ *](\S.*)")  # sha256sum text ("  ") or binary (" *") form



def sha256_bytes(data: bytes) -> str:
    """Lower-case hex SHA-256 of `data` (bytes or another bytes-like object; a str raises TypeError)."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    """Lower-case hex SHA-256 of the file at `path`, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_sums(path) -> dict[str, str]:
    """Parse a sums file into {repo-relative path: hex}, in file order. A missing file gives {}.

    Blank lines are skipped. A malformed line or a path listed twice raises ValueError.
    """
    path = Path(path)
    if not path.exists():
        return {}
    sums: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"{path}:{n}: not a sha256sum line: {line!r}")
        digest, rel = match.groups()
        if rel in sums:
            raise ValueError(f"{path}:{n}: {rel} is listed twice")
        sums[rel] = digest
    return sums


def append_sums(path, entries: Mapping[str, str] | Iterable[tuple[str, str]]) -> list[str]:
    """Append one `<hex>␠␠<rel>` line per (rel, hex) entry to the sums file at `path`; return the lines.

    Append-only: a path that is already listed, or given twice, raises ValueError and nothing is
    written. `rel` is repo-relative (no leading "/", no backslash, no line break, no outer spaces);
    `hex` is 64 lower-case hex digits. The file is created if it does not exist.
    """
    path = Path(path)
    pairs = list(entries.items() if isinstance(entries, Mapping) else entries)
    listed = read_sums(path)
    lines: list[str] = []
    seen: set[str] = set()
    for rel, digest in pairs:
        if not isinstance(rel, str) or not rel or rel != rel.strip() or rel.startswith("/") \
                or any(c in rel for c in "\\\n\r"):
            raise ValueError(f"not a repo-relative path: {rel!r}")
        if not isinstance(digest, str) or _HEX_RE.fullmatch(digest) is None:
            raise ValueError(f"{rel}: not a lower-case hex SHA-256: {digest!r}")
        if rel in listed or rel in seen:
            raise ValueError(f"{rel} is already listed in {path}; sums files are append-only")
        seen.add(rel)
        lines.append(f"{digest}  {rel}")
    if not lines:
        return lines
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                raise ValueError(f"{path}: the last line has no newline; fix the file by hand first")
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(f"{line}\n" for line in lines))
    return lines
