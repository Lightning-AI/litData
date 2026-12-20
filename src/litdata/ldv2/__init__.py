# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""LDV2 Storage & Data-Delivery Engine (`ld.DatasetRepo`, `ld.col`)."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from litdata.ldv2.stream import Ldv2StreamingDataset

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
    BranchView,
    DatasetRepo,
    DatasetView,
    DiffReport,
    Snapshot,
    SnapshotView,
    Tag,
    Transaction,
    VerifyReport,
    create_dataset,
    open_dataset,
    open_or_create_dataset,
)
from litdata.ldv2.types import (
    CODEC_ADAPTIVE,
    CODEC_BITPACK,
    CODEC_LZ4,
    CODEC_NONE,
    CODEC_ZSTD,
    ColumnExpr,
    ColumnSchema,
    Schema,
    col,
)

__all__ = [
    "DatasetRepo",
    "create_dataset",
    "open_dataset",
    "open_or_create_dataset",
    "Branch",
    "BranchView",
    "DatasetView",
    "Tag",
    "Snapshot",
    "SnapshotView",
    "Transaction",
    "Schema",
    "ColumnSchema",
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
        from litdata.ldv2.stream import Ldv2StreamingDataset

        globals()["Ldv2StreamingDataset"] = Ldv2StreamingDataset
        return Ldv2StreamingDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
