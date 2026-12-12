# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""LDV2 Storage & Data-Delivery Engine (`ld.DatasetRepo`, `ld.col`, & Contract 1–3 APIs)."""

from typing import Any

from litdata.ldv2.exceptions import (
    AmbiguousMergeBaseError,
    AmbiguousRefError,
    BranchDeletedError,
    BranchExistsError,
    BranchNotFoundError,
    CasUnsupportedError,
    ConcurrentCommitConflictError,
    ExternalBlobMismatchError,
    GcAbortedError,
    Ldv2Error,
    MergeConflictError,
    RefNotFoundError,
    SchemaEvolutionError,
    SnapshotBeingGarbageCollectedError,
    SnapshotGarbageCollectedError,
    SnapshotNotFoundError,
    TagExistsError,
    TagNotFoundError,
    VerificationError,
    ViewExistsError,
    WriterLeaseExpiredError,
)
from litdata.ldv2.gc import GcReport
from litdata.ldv2.leases import ReaderLease, WriterLease
from litdata.ldv2.repo import (
    Branch,
    DatasetRepo,
    DiffReport,
    Snapshot,
    Tag,
    Transaction,
    VerifyReport,
)
from litdata.ldv2.types import (
    CODEC_ADAPTIVE,
    CODEC_BITPACK,
    CODEC_LZ4,
    CODEC_NONE,
    CODEC_ZSTD,
    ColumnExpr,
    col,
)

__all__ = [
    "DatasetRepo",
    "Branch",
    "Tag",
    "Snapshot",
    "Transaction",
    "DiffReport",
    "VerifyReport",
    "GcReport",
    "Ldv2StreamingDataset",
    "ColumnExpr",
    "col",
    "ReaderLease",
    "WriterLease",
    "CODEC_NONE",
    "CODEC_BITPACK",
    "CODEC_LZ4",
    "CODEC_ZSTD",
    "CODEC_ADAPTIVE",
    "Ldv2Error",
    "RefNotFoundError",
    "BranchNotFoundError",
    "TagNotFoundError",
    "SnapshotNotFoundError",
    "SnapshotGarbageCollectedError",
    "SnapshotBeingGarbageCollectedError",
    "AmbiguousRefError",
    "BranchExistsError",
    "BranchDeletedError",
    "TagExistsError",
    "ViewExistsError",
    "ConcurrentCommitConflictError",
    "MergeConflictError",
    "AmbiguousMergeBaseError",
    "CasUnsupportedError",
    "SchemaEvolutionError",
    "VerificationError",
    "ExternalBlobMismatchError",
    "WriterLeaseExpiredError",
    "GcAbortedError",
]


def __getattr__(name: str) -> Any:
    if name == "Ldv2StreamingDataset":
        from litdata.ldv2 import repo as _repo_mod

        cls = _repo_mod.Ldv2StreamingDataset
        globals()["Ldv2StreamingDataset"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
