# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""`litdata` CLI for LDV2 dataset inspection, versioning, verification, and garbage collection."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="litdata repo", description="LitData LDV2 dataset CLI")
    sub = p.add_subparsers(dest="command", required=True)

    # info
    s_info = sub.add_parser("info", help="Show dataset summary for a ref")
    s_info.add_argument("uri")
    s_info.add_argument("--ref", default="main")
    s_info.add_argument("--table", action="store_true", help="Print human-readable summary instead of JSON")

    # schema
    s_sch = sub.add_parser("schema", help="Show typed column schema for a ref")
    s_sch.add_argument("uri")
    s_sch.add_argument("--ref", default="main")
    s_sch.add_argument("--table", action="store_true", help="Print formatted ASCII table instead of JSON")

    # views
    s_vw = sub.add_parser("views", help="List selection views and their row counts for a ref")
    s_vw.add_argument("uri")
    s_vw.add_argument("--ref", default="main")
    s_vw.add_argument("--table", action="store_true", help="Print formatted ASCII table instead of JSON")

    # log
    s_log = sub.add_parser("log", help="Show commit log for a ref")
    s_log.add_argument("uri")
    s_log.add_argument("--ref", default="main")
    s_log.add_argument("--limit", type=int, default=20)

    # diff
    s_diff = sub.add_parser("diff", help="Diff two refs")
    s_diff.add_argument("uri")
    s_diff.add_argument("ref_a")
    s_diff.add_argument("ref_b")

    # branches / tags
    s_br = sub.add_parser("branches", help="List branches")
    s_br.add_argument("uri")
    s_tg = sub.add_parser("tags", help="List tags")
    s_tg.add_argument("uri")

    # branch create / delete
    s_bc = sub.add_parser("branch", help="Create or delete a branch")
    s_bc.add_argument("uri")
    s_bc.add_argument("name")
    s_bc.add_argument("--from", dest="source", default="main")
    s_bc.add_argument("--delete", action="store_true")

    # tag create / delete
    s_tc = sub.add_parser("tag", help="Create or delete a tag")
    s_tc.add_argument("uri")
    s_tc.add_argument("name")
    s_tc.add_argument("--ref", default="main")
    s_tc.add_argument("--message", default="")
    s_tc.add_argument("--delete", action="store_true")
    s_tc.add_argument("--force", action="store_true")

    # rollback
    s_rb = sub.add_parser("rollback", help="Roll back a branch to a target ref")
    s_rb.add_argument("uri")
    s_rb.add_argument("target_ref")
    s_rb.add_argument("--branch", default="main")
    s_rb.add_argument("--message", default="")

    # verify
    s_vf = sub.add_parser("verify", help="Verify LDV2 integrity (CRCs, BLAKE3 hashes, auth tags)")
    s_vf.add_argument("uri")
    s_vf.add_argument("--ref", default="main")
    s_vf.add_argument("--deep", action="store_true")

    # gc
    s_gc = sub.add_parser("gc", help="Run two-phase Peterson-barrier garbage collection")
    s_gc.add_argument("uri")
    s_gc.add_argument("--retention-hours", type=float, default=24.0)
    s_gc.add_argument("--min-retained-snapshots", type=int, default=5)
    s_gc.add_argument("--orphan-grace-hours", type=float, default=6.0)
    s_gc.add_argument("--cooldown-secs", type=float, default=900.0)
    s_gc.add_argument("--dry-run", action="store_true")

    # inspect
    s_in = sub.add_parser("inspect", help="Preview first N rows")
    s_in.add_argument("uri")
    s_in.add_argument("--ref", default="main")
    s_in.add_argument("--view", default=None)
    s_in.add_argument("--columns", default=None, help="Comma-separated list of columns to display")
    s_in.add_argument("--limit", type=int, default=5)
    s_in.add_argument("--table", action="store_true", help="Print aligned table instead of JSON")

    # compact
    s_cp = sub.add_parser("compact", help="Re-pack fragmented chunks (optionally fold sidecars or materialize a view)")
    s_cp.add_argument("uri")
    s_cp.add_argument("--branch", default="main")
    s_cp.add_argument("--target-chunk-bytes", default="64MB", help="Target chunk size (bytes or e.g. 64MB)")
    s_cp.add_argument("--chunk-size", type=int, default=None)
    s_cp.add_argument("--fold-sidecars", action="store_true")
    s_cp.add_argument("--view", default=None)
    s_cp.add_argument("--message", default="")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from litdata.ldv2.repo import DatasetRepo

    repo = DatasetRepo(args.uri)

    if args.command == "info":
        snap = repo.ref(args.ref)
        if getattr(args, "table", False):
            print(snap.info())
        else:
            print(
                json.dumps(
                    {
                        "uri": repo.uri,
                        "snapshot_id": snap.id,
                        "seq": snap.seq,
                        "total_rows": snap.total_rows,
                        "deleted_rows": snap.deleted_rows,
                        "total_chunks": snap.total_chunks,
                        "total_bytes": snap.total_bytes,
                        "columns": snap.columns,
                        "sidecar_layers": snap.sidecar_layers,
                        "views": snap.views,
                        "message": snap.message,
                        "author": snap.author,
                    },
                    indent=2,
                )
            )
    elif args.command == "schema":
        snap = repo.ref(args.ref)
        if getattr(args, "table", False):
            print(snap.schema.to_table())
        else:
            print(json.dumps(snap.schema.to_dict(), indent=2))
    elif args.command == "views":
        snap = repo.ref(args.ref)
        infos = [snap.view_info(v) for v in snap.views]
        if getattr(args, "table", False):
            if not infos:
                print("(no views)")
            else:
                headers = ["name", "rows", "has_weights", "total_weight", "description"]
                str_rows = [
                    [
                        str(inf["name"]),
                        str(inf["rows"]),
                        str(inf["has_weights"]),
                        f"{float(inf['total_weight']):.4g}",
                        " ".join(str(inf.get("description", "")).split())[:60],
                    ]
                    for inf in infos
                ]
                widths = [max([len(h)] + [len(r[j]) for r in str_rows]) for j, h in enumerate(headers)]
                print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
                print("  ".join("-" * w for w in widths))
                for r in str_rows:
                    print("  ".join(v.ljust(w) for v, w in zip(r, widths)))
        else:
            print(json.dumps(infos, indent=2))
    elif args.command == "log":
        for s in repo.log(args.ref, limit=args.limit):
            print(f"{s.id}  seq={s.seq}  rows={s.total_rows}  chunks={s.total_chunks}  {s.message}")
    elif args.command == "diff":
        d = repo.diff(args.ref_a, args.ref_b)
        print(json.dumps(d.__dict__, indent=2))
    elif args.command == "branches":
        for b in repo.list_branches():
            print(b)
    elif args.command == "tags":
        for t in repo.list_tags():
            print(t)
    elif args.command == "branch":
        if args.delete:
            repo.delete_branch(args.name)
            print(f"Deleted branch {args.name}")
        else:
            repo.create_branch(args.name, source=args.source)
            print(f"Created branch {args.name} from {args.source}")
    elif args.command == "tag":
        if args.delete:
            repo.delete_tag(args.name, force=args.force)
            print(f"Deleted tag {args.name}")
        else:
            t = repo.create_tag(args.name, ref=args.ref, message=args.message)
            print(f"Created tag {t.name} -> {t.snapshot_id}")
    elif args.command == "rollback":
        s = repo.branch(args.branch).rollback(args.target_ref, message=args.message)
        print(f"Rolled back {args.branch} -> {s.id} (rollback_of={s.rollback_of})")
    elif args.command == "verify":
        r = repo.verify(args.ref, deep=args.deep)
        print(json.dumps(r.__dict__, indent=2))
    elif args.command == "gc":
        r = repo.gc(
            retention_hours=args.retention_hours,
            min_retained_snapshots=args.min_retained_snapshots,
            orphan_grace_hours=args.orphan_grace_hours,
            cooldown_secs=args.cooldown_secs,
            dry_run=args.dry_run,
        )
        print(
            json.dumps(
                {
                    "gc_tx": r.gc_tx,
                    "dry_run": r.dry_run,
                    "live_snapshots": sorted(r.live_snapshots),
                    "deleted_snapshots": r.deleted_snapshots,
                    "deleted_pages": r.deleted_pages,
                    "deleted_chunks": r.deleted_chunks,
                    "deleted_leases": r.deleted_leases,
                    "bytes_reclaimed": r.bytes_reclaimed,
                },
                indent=2,
            )
        )
    elif args.command == "inspect":
        snap = repo.ref(args.ref)
        cols_arg: list[str] | None = None
        if getattr(args, "columns", None) is not None:
            cols_arg = [c.strip() for c in args.columns.split(",") if c.strip()]
            if not cols_arg:
                parser.error("--columns must contain at least one non-empty column name")
        head = snap.head(args.limit, columns=cols_arg, view=args.view)
        if getattr(args, "table", False):
            col_names = list(head.keys())
            n_rows = len(head[col_names[0]]) if col_names else 0
            if not col_names or n_rows == 0:
                print("(empty)")
            else:
                import numpy as np

                def _fmt_cell(v: object) -> str:
                    if isinstance(v, np.ndarray):
                        return f"ndarray{tuple(v.shape)}[{v.dtype}]"
                    if isinstance(v, (bytes, bytearray, memoryview)):
                        return f"<{len(v)} bytes>"
                    return " ".join(str(v).split())[:40]

                str_rows = [[_fmt_cell(head[c][i]) for c in col_names] for i in range(n_rows)]
                widths = [max([len(c)] + [len(r[j]) for r in str_rows]) for j, c in enumerate(col_names)]
                header = "  ".join(c.ljust(w) for c, w in zip(col_names, widths))
                sep = "  ".join("-" * w for w in widths)
                print(header)
                print(sep)
                for r in str_rows:
                    print("  ".join(v.ljust(w) for v, w in zip(r, widths)))
        else:
            print(json.dumps({k: [str(v)[:80] for v in vs] for k, vs in head.items()}, indent=2))
    elif args.command == "compact":
        from litdata.ldv2._ingest import parse_byte_size

        s = repo.branch(args.branch).compact(
            target_chunk_bytes=parse_byte_size(args.target_chunk_bytes),
            chunk_size=args.chunk_size,
            fold_sidecars=args.fold_sidecars,
            view=args.view,
            message=args.message,
        )
        print(
            json.dumps(
                {
                    "snapshot_id": s.id,
                    "seq": s.seq,
                    "total_rows": s.total_rows,
                    "total_chunks": s.total_chunks,
                    "sidecar_layers": s.sidecar_layers,
                    "views": s.views,
                    "message": s.message,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
