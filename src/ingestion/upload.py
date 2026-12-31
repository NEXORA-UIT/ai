"""Stage a bounded upload and publish it only after local validation."""

import os
import re
from contextlib import suppress
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from uuid import UUID

from src.ingestion.exceptions import FileTooLargeError
from src.ingestion.extraction.file_validator import ValidatedFile, validate_file

_MAX_FILENAME_LENGTH = 255
_MAX_WINDOWS_PATH_LENGTH = 239
_COPY_CHUNK_BYTES = 1024 * 1024
_DEFAULT_FILENAME = "upload.txt"
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")
_WINDOWS_FORBIDDEN_CHARS = re.compile(r'[<>:"/\\|?*]')
_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(0, 10)),
        *(f"LPT{i}" for i in range(0, 10)),
    }
)


def _safe_filename(
    filename: str | None, *, max_length: int = _MAX_FILENAME_LENGTH
) -> str:
    normalized = (filename or _DEFAULT_FILENAME).replace("\\", "/")
    basename = _CONTROL_CHARACTERS.sub("", PurePosixPath(normalized).name)
    basename = _WINDOWS_FORBIDDEN_CHARS.sub("", basename)
    basename = basename.strip(" .") or _DEFAULT_FILENAME
    suffix = Path(basename).suffix
    stem = basename[: -len(suffix)] if suffix else basename
    stem = stem.rstrip(" .") or Path(_DEFAULT_FILENAME).stem
    # Windows reserves device names before the first dot (e.g. CON.a.pdf).
    first_segment = stem.split(".", 1)[0].rstrip(" ")
    if first_segment.upper() in _WINDOWS_RESERVED_STEMS:
        stem = f"_{stem}"
    if len(suffix) >= max_length:
        if max_length <= 2:
            return "f"
        safe_suffix = suffix[: max_length - 1].rstrip(" .")
        return f"f{safe_suffix}" if safe_suffix else "f"
    max_stem = max_length - len(suffix)
    if len(stem) > max_stem:
        stem = stem[:max_stem].rstrip(" .") or "f"
    return f"{stem}{suffix}"


def stage_upload(
    source: BinaryIO,
    filename: str | None,
    *,
    root: Path,
    document_id: UUID,
    max_size_bytes: int,
    attempt_id: UUID | str | None = None,
) -> ValidatedFile:
    destination = (
        root / f"{document_id}-{attempt_id}"
        if attempt_id is not None
        else root / str(document_id)
    )
    available_chars = _MAX_WINDOWS_PATH_LENGTH - len(str(destination)) - 1
    effective_max = max(
        8, min(_MAX_FILENAME_LENGTH, available_chars)
    )
    basename = _safe_filename(filename, max_length=effective_max)
    path = destination / basename
    root.mkdir(parents=True, exist_ok=True)

    staging_path: Path | None = None
    destination_created = False
    try:
        with NamedTemporaryFile(
            dir=root, suffix=Path(basename).suffix, delete=False
        ) as staged:
            staging_path = Path(staged.name)
            size = 0
            while chunk := source.read(_COPY_CHUNK_BYTES):
                size += len(chunk)
                if size > max_size_bytes:
                    raise FileTooLargeError("Upload exceeds the configured size limit")
                staged.write(chunk)
        _, mime_type, size = validate_file(staging_path, max_size_bytes=max_size_bytes)
        destination.mkdir()
        destination_created = True
        os.replace(staging_path, path)
        return ValidatedFile(path, mime_type, size)
    except Exception:
        if destination_created:
            with suppress(OSError):
                destination.rmdir()
        raise
    finally:
        if staging_path is not None:
            with suppress(OSError):
                staging_path.unlink(missing_ok=True)
