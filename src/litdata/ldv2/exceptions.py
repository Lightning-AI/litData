# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Normative exception hierarchy for the LDV2 storage engine (Contracts 1–3)."""

from __future__ import annotations


class Ldv2Error(Exception):
    """Base error for all LDV2 operations."""


class RefNotFoundError(Ldv2Error):
    """Raised when a branch, tag, or ref selector cannot be resolved."""


class BranchNotFoundError(RefNotFoundError):
    """Raised when a requested branch does not exist."""


class TagNotFoundError(RefNotFoundError):
    """Raised when a requested tag does not exist."""


class SnapshotNotFoundError(RefNotFoundError):
    """Raised when a requested snapshot ID or ancestry expression does not exist."""


class SnapshotGarbageCollectedError(SnapshotNotFoundError):
    """Raised when walking ancestry hits a historical snapshot already pruned by GC."""


class SnapshotBeingGarbageCollectedError(Ldv2Error):
    """Raised when a reader or ref mutator hits an active GC tombstone for the target snapshot."""


class AmbiguousRefError(Ldv2Error):
    """Raised when an unqualified ref name exists as both a branch and a tag."""


class BranchExistsError(Ldv2Error):
    """Raised when creating a branch that already exists (or optimizing onto an existing branch in create mode)."""


class BranchDeletedError(Ldv2Error):
    """Raised when a CAS commit discovers the target branch was deleted mid-transaction."""


class TagExistsError(Ldv2Error):
    """Raised when creating an immutable tag that already exists."""


class ViewExistsError(Ldv2Error):
    """Raised when creating a selection view that already exists without overwrite=True."""


class ConcurrentCommitConflictError(Ldv2Error):
    """Raised when a concurrent CAS conflict cannot be safely auto-rebased."""


class MergeConflictError(Ldv2Error):
    """Raised when a 3-way branch merge encounters a structural, schema, or chunk conflict."""


class AmbiguousMergeBaseError(Ldv2Error):
    """Raised when criss-cross merge history produces multiple incomparable LCAs."""


class CasUnsupportedError(Ldv2Error):
    """Raised when the startup dual CAS probe proves the endpoint lacks conditional PutObject."""


class SchemaEvolutionError(Ldv2Error):
    """Raised on invalid schema evolution (e.g., narrowing cast, duplicate column name)."""


class VerificationError(Ldv2Error):
    """Raised when `verify()` detects corruption, missing objects, or broken invariants."""


class ExternalBlobMismatchError(Ldv2Error):
    """Raised when an external BLOB_REF or VIDEO_SEGMENT object is missing or its ETag/version changed."""


class WriterLeaseExpiredError(Ldv2Error):
    """Raised when a writer's monotonic heartbeat deadline elapses (zombie-writer fence)."""


class GcAbortedError(Ldv2Error):
    """Raised when GC fails closed (e.g., lost gc/lock CAS, .hb without .born, listing failure)."""
