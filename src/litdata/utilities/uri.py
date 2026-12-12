# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Canonical URI scheme tables and local/Lightning-mount path normalization helpers."""

from __future__ import annotations

import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

CLOUD_SCHEMES: tuple[str, ...] = (
    "s3://",
    "r2://",
    "gs://",
    "gcs://",
    "az://",
    "azure://",
    "abfs://",
    "abfss://",
    "hf://",
    "http://",
    "https://",
    "memory://",
)

LDV2_CLOUD_SCHEMES: tuple[str, ...] = (
    "memory://",
    "s3://",
    "r2://",
    "gs://",
    "gcs://",
    "az://",
    "azure://",
    "abfs://",
    "abfss://",
)


def normalize_local_uri(uri: str) -> str:
    """Convert ``file://`` (including Windows ``file:///C:/...``, UNC, & ``%20``) and ``local:`` URIs to OS paths."""
    if uri.startswith("local:"):
        rest = uri[len("local:") :]
        if rest.startswith(CLOUD_SCHEMES):
            raise ValueError(f"Invalid URI {uri!r}: 'local:' prefix cannot be combined with a remote cloud scheme.")
        uri = rest
    if uri.startswith("file://"):
        parsed = urllib.parse.urlparse(uri)
        path_part = urllib.request.url2pathname(parsed.path)
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            if os.name == "nt":
                sep = "" if path_part.startswith("\\") else "\\"
                return f"\\\\{parsed.netloc}{sep}{path_part}"
            sep = "" if path_part.startswith("/") else "/"
            return f"//{parsed.netloc}{sep}{path_part}"
        if os.name == "nt" and path_part.startswith("\\\\\\"):
            return "\\\\" + path_part.lstrip("\\")
        return path_part
    return uri


def resolve_teamspace_uri(uri: Any) -> tuple[str, str | None]:
    """Resolve Lightning ``/teamspace/...`` mounts, ``Dir`` objects, ``PathLike``, and ``file://`` URIs.

    Returns ``(resolved_uri, data_connection_id)``. Never routes remote-backed mounts through FUSE
    when a direct cloud URL (``r2://``, ``s3://``, ``gs://``) is available, while keeping local
    NVMe paths (``/cache/...``, ``/teamspace/studios/this_studio/...``) free of heavy imports.
    """
    data_connection_id: str | None = None
    if not isinstance(uri, (str, os.PathLike)):
        url = getattr(uri, "url", None)
        dc_id = getattr(uri, "data_connection_id", None)
        if dc_id:
            data_connection_id = str(dc_id)
        if url:
            return str(url), data_connection_id
        path = getattr(uri, "path", None)
        if not path:
            if hasattr(uri, "url") and hasattr(uri, "path"):
                raise ValueError(f"Cannot resolve empty directory handle with neither url nor path: {uri!r}")
            return str(uri), data_connection_id
        uri_str = str(path)
    else:
        uri_str = os.fspath(uri)

    if uri_str.startswith(CLOUD_SCHEMES):
        return uri_str, data_connection_id

    local_candidate = normalize_local_uri(uri_str)
    has_time_tpl = "{%" in local_candidate and "}" in local_candidate
    posix_candidate = local_candidate.replace("\\", "/")
    abs_candidate = str(Path(local_candidate).absolute().resolve())
    if abs_candidate.startswith("/.project"):
        abs_candidate = os.path.abspath(local_candidate)

    is_this_studio = posix_candidate.startswith("/teamspace/studios/this_studio") or abs_candidate.startswith(
        "/teamspace/studios/this_studio"
    )
    needs_teamspace_resolve = not is_this_studio and (
        posix_candidate.startswith("/teamspace/") or abs_candidate.startswith("/teamspace/")
    )

    if needs_teamspace_resolve or has_time_tpl:
        from litdata.streaming.resolver import _resolve_dir

        if has_time_tpl:
            resolve_arg = local_candidate
        elif posix_candidate.startswith("/teamspace/"):
            resolve_arg = posix_candidate
        else:
            resolve_arg = abs_candidate
        resolved = _resolve_dir(resolve_arg)
        if resolved.data_connection_id and not data_connection_id:
            data_connection_id = str(resolved.data_connection_id)
        if resolved.url:
            return str(resolved.url), data_connection_id
        if resolved.path:
            return str(resolved.path), data_connection_id

    return (local_candidate if uri_str.startswith(("local:", "file://")) else uri_str), data_connection_id


__all__ = [
    "CLOUD_SCHEMES",
    "LDV2_CLOUD_SCHEMES",
    "normalize_local_uri",
    "resolve_teamspace_uri",
]
