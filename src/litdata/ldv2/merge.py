# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Three-way snapshot merge engine for LDV2 (keyed by column_uuid and layer_name)."""

from __future__ import annotations

import json
from typing import Any

from litdata.ldv2._helpers import _ZERO_HASH, _uuid_list_to_hex
from litdata.ldv2.exceptions import MergeConflictError
from litdata.ldv2.types import (
    COL_SCHEMA_FLAG_HAS_DEFAULT,
    COL_SCHEMA_FLAG_NULLABLE,
    COL_SCHEMA_FLAG_TOMBSTONED,
    COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL,
    COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST,
)


def _compute_three_way_merge(
    lca: dict[str, Any],
    dst: dict[str, Any],
    src: dict[str, Any],
) -> dict[str, Any]:
    if dst["meta"]["snapshot_id"] == lca["meta"]["snapshot_id"]:
        # Destination has not diverged from LCA: adopt source state directly (covers CoW
        # update/delete/upsert/compact on feature branches) while Branch.merge() still
        # writes a 2-parent merge commit so first-parent rollback (~1) stays intact.
        return json.loads(json.dumps(src))

    merged = json.loads(json.dumps(dst))

    # 1. Base page appends: check whether both sides only appended pages after LCA
    lca_pages = [bytes(h).hex() for h in lca["base_pages"]["page_hashes"]]
    dst_pages = [bytes(h).hex() for h in dst["base_pages"]["page_hashes"]]
    src_pages = [bytes(h).hex() for h in src["base_pages"]["page_hashes"]]

    same_non_append_pages = dst_pages[: len(lca_pages)] != lca_pages or src_pages[: len(lca_pages)] != lca_pages
    if same_non_append_pages:
        if dst_pages != src_pages:
            raise MergeConflictError("Conflicting CoW page modifications across branches")
        src_added_pages: list[list[int]] = []
        src_added_page_rows: list[int] = []
        src_added_page_chunks: list[int] = []
    else:
        src_added_pages = src["base_pages"]["page_hashes"][len(lca_pages) :]
        src_prefix = [int(x) for x in src["base_pages"]["page_row_prefix"]]
        src_added_page_rows = [src_prefix[i + 1] - src_prefix[i] for i in range(len(lca_pages), len(src_pages))]
        src_chunk_prefix = [int(x) for x in src["base_pages"].get("page_chunk_prefix") or []]
        if len(src_chunk_prefix) == len(src_pages) + 1:
            src_added_page_chunks = [
                src_chunk_prefix[i + 1] - src_chunk_prefix[i] for i in range(len(lca_pages), len(src_pages))
            ]
        else:
            src_added_page_chunks = []

    if src_added_pages:
        dst_prefix = [int(x) for x in merged["base_pages"]["page_row_prefix"]]
        acc = dst_prefix[-1]
        for r in src_added_page_rows:
            acc += r
            dst_prefix.append(acc)
        merged["base_pages"]["page_row_prefix"] = dst_prefix
        dst_chunk_prefix = [int(x) for x in merged["base_pages"].get("page_chunk_prefix") or []]
        if src_added_page_chunks and len(dst_chunk_prefix) == len(merged["base_pages"]["page_hashes"]) + 1:
            c_acc = dst_chunk_prefix[-1]
            for c_cnt in src_added_page_chunks:
                c_acc += c_cnt
                dst_chunk_prefix.append(c_acc)
            merged["base_pages"]["page_chunk_prefix"] = dst_chunk_prefix
        else:
            merged["base_pages"]["page_chunk_prefix"] = []
        merged["base_pages"]["page_hashes"].extend(src_added_pages)
        merged["meta"]["total_rows"] = int(merged["meta"]["total_rows"]) + sum(src_added_page_rows)
        merged["meta"]["total_chunks"] = int(merged["meta"]["total_chunks"]) + (
            int(src["meta"]["total_chunks"]) - int(lca["meta"]["total_chunks"])
        )
        src_added_bytes = max(
            0, int(src["meta"].get("total_base_bytes", 0)) - int(lca["meta"].get("total_base_bytes", 0))
        )
        merged["meta"]["total_base_bytes"] = int(merged["meta"].get("total_base_bytes", 0)) + src_added_bytes

    total_pages = len(merged["base_pages"]["page_hashes"])

    # 2. Merge sidecar layers strictly by `layer_name`
    lca_layers = {layer["layer_name"]: layer for layer in lca.get("sidecar_layers", [])}
    dst_layers_orig = {
        layer["layer_name"]: list(layer["sidecar_page_hashes"]) for layer in dst.get("sidecar_layers", [])
    }
    dst_layers = {layer["layer_name"]: layer for layer in merged.get("sidecar_layers", [])}
    src_layers = {layer["layer_name"]: layer for layer in src.get("sidecar_layers", [])}

    n_lca = len(lca_pages)
    n_dst_added = 0 if same_non_append_pages else max(0, len(dst_pages) - n_lca)
    n_src_added = 0 if same_non_append_pages else max(0, len(src_pages) - n_lca)

    def _align_src_page_hashes(hashes: list[list[int]]) -> list[list[int]]:
        if same_non_append_pages:
            aligned = list(hashes[:total_pages])
        else:
            aligned = list(hashes[:n_lca])
            aligned.extend([_ZERO_HASH] * n_dst_added)
            aligned.extend(hashes[n_lca:])
        while len(aligned) < total_pages:
            aligned.append(_ZERO_HASH)
        return aligned

    def _hashes_match_lca(branch_hashes: list[list[int]], lca_hashes: list[list[int]]) -> bool:
        if same_non_append_pages:
            return branch_hashes == lca_hashes
        return branch_hashes[:n_lca] == lca_hashes and all(h == _ZERO_HASH for h in branch_hashes[n_lca:])

    next_layer_id = max((int(layer["layer_id"]) for layer in merged.get("sidecar_layers", [])), default=0) + 1
    src_layer_id_remap: dict[int, int] = {0: 0}
    removed_dst_layers: set[str] = set()
    # Handle sidecar layers present in LCA & dst that were removed/rolled back on src:
    for lname, dl in list(dst_layers.items()):
        if lname in lca_layers and lname not in src_layers:
            if not _hashes_match_lca(dst_layers_orig[lname], lca_layers[lname]["sidecar_page_hashes"]):
                raise MergeConflictError(f"Sidecar layer {lname!r} modified on target but removed on source")
            removed_dst_layers.add(lname)
    if removed_dst_layers:
        merged["sidecar_layers"] = [
            layer for layer in merged.get("sidecar_layers", []) if layer["layer_name"] not in removed_dst_layers
        ]
        for lname in removed_dst_layers:
            dst_layers.pop(lname, None)

    for lname, sl in src_layers.items():
        if lname in dst_layers:
            orig_dst_h = dst_layers_orig[lname]
            src_h = sl["sidecar_page_hashes"]
            src_has_appended_pages = (
                not same_non_append_pages
                and n_dst_added > 0
                and len(src_h) > n_lca
                and any(h != _ZERO_HASH for h in src_h[n_lca:])
            )
            if src_h != orig_dst_h or src_has_appended_pages:
                if lname in lca_layers and _hashes_match_lca(orig_dst_h, lca_layers[lname]["sidecar_page_hashes"]):
                    # Only src modified this layer -> fast-forward with dst-added pages aligned!
                    dst_layers[lname]["sidecar_page_hashes"] = _align_src_page_hashes(src_h)
                    dst_layers[lname]["total_bytes"] = int(sl.get("total_bytes", 0))
                    dst_layers[lname]["base_snapshot_id"] = sl.get(
                        "base_snapshot_id", dst_layers[lname].get("base_snapshot_id", "")
                    )
                elif lname not in lca_layers:
                    raise MergeConflictError(f"Both branches created sidecar layer {lname!r}")
                elif not _hashes_match_lca(src_h, lca_layers[lname]["sidecar_page_hashes"]):
                    raise MergeConflictError(f"Both branches modified sidecar layer {lname!r}")
            src_layer_id_remap[int(sl["layer_id"])] = int(dst_layers[lname]["layer_id"])
        else:
            if lname in lca_layers:
                # Layer existed in LCA and was removed on dst: conflict if src modified it, else keep removed.
                if not _hashes_match_lca(sl["sidecar_page_hashes"], lca_layers[lname]["sidecar_page_hashes"]):
                    raise MergeConflictError(f"Sidecar layer {lname!r} removed on target but modified on source")
                continue
            new_l = json.loads(json.dumps(sl))
            new_l["layer_id"] = next_layer_id
            new_l["sidecar_page_hashes"] = _align_src_page_hashes(sl["sidecar_page_hashes"])
            merged["sidecar_layers"].append(new_l)
            src_layer_id_remap[int(sl["layer_id"])] = next_layer_id
            next_layer_id += 1

    # Pad any dst-only or unchanged dst layers to cover src's appended pages
    for dl in merged.get("sidecar_layers", []):
        while len(dl["sidecar_page_hashes"]) < total_pages:
            dl["sidecar_page_hashes"].append(_ZERO_HASH)

    # 3. Merge selection views strictly by `view_name` (including drops and drop-vs-modify conflicts!)
    lca_views = {v["view_name"]: v for v in lca.get("selection_views", [])}
    dst_views_orig_doc = {v["view_name"]: v for v in dst.get("selection_views", [])}
    dst_views_orig = {v["view_name"]: list(v["view_page_hashes"]) for v in dst.get("selection_views", [])}
    dst_views = {v["view_name"]: v for v in merged.get("selection_views", [])}
    src_views = {v["view_name"]: v for v in src.get("selection_views", [])}

    def _view_matches_lca(v_doc: dict[str, Any], lca_doc: dict[str, Any]) -> bool:
        if not _hashes_match_lca(v_doc["view_page_hashes"], lca_doc["view_page_hashes"]):
            return False
        if int(v_doc.get("total_selected_rows", 0)) != int(lca_doc.get("total_selected_rows", 0)):
            return False
        if (v_doc.get("predicate_desc") or "") != (lca_doc.get("predicate_desc") or ""):
            return False
        if (v_doc.get("predicate_expr_json") or "") != (lca_doc.get("predicate_expr_json") or ""):
            return False
        if (v_doc.get("weights_expr_json") or "") != (lca_doc.get("weights_expr_json") or ""):
            return False
        if (v_doc.get("parent_view") or "") != (lca_doc.get("parent_view") or ""):
            return False
        lwp = [float(x) for x in (lca_doc.get("view_page_weight_prefix") or [])]
        vwp = [float(x) for x in (v_doc.get("view_page_weight_prefix") or [])]
        if bool(lwp) != bool(vwp):
            return False
        if lwp and (len(vwp) < len(lwp) or any(abs(vwp[i] - lwp[i]) > 1e-6 for i in range(len(lwp)))):
            return False
        return not (lwp and any(abs(vwp[i] - vwp[len(lwp) - 1]) > 1e-6 for i in range(len(lwp), len(vwp))))

    def _align_src_view_prefix(prefix: list[Any] | None, *, is_float: bool = False) -> list[Any]:
        if not prefix:
            return []
        if same_non_append_pages:
            if len(prefix) != total_pages + 1:
                return []
            return [float(x) if is_float else int(x) for x in prefix]
        if len(prefix) < n_lca + 1:
            return []
        deltas_before = [prefix[i + 1] - prefix[i] for i in range(n_lca)]
        deltas_after = [prefix[i + 1] - prefix[i] for i in range(n_lca, len(prefix) - 1)]
        aligned_deltas = list(deltas_before) + [0.0 if is_float else 0] * n_dst_added + list(deltas_after)
        while len(aligned_deltas) < total_pages:
            aligned_deltas.append(0.0 if is_float else 0)
        out: list[Any] = [0.0 if is_float else 0]
        for d in aligned_deltas:
            out.append(out[-1] + d)
        return out

    dropped_views: set[str] = set()
    for vname in sorted(set(lca_views) | set(dst_views) | set(src_views)):
        in_lca = vname in lca_views
        in_dst = vname in dst_views
        in_src = vname in src_views
        if in_dst and in_src:
            sv = src_views[vname]
            orig_dst_doc = dst_views_orig_doc[vname]
            orig_dst_vh = dst_views_orig[vname]
            src_vh = sv["view_page_hashes"]
            src_has_appended_vpages = (
                not same_non_append_pages
                and n_dst_added > 0
                and len(src_vh) > n_lca
                and any(h != _ZERO_HASH for h in src_vh[n_lca:])
            )
            meta_differs = (
                int(sv.get("total_selected_rows", 0)) != int(orig_dst_doc.get("total_selected_rows", 0))
                or (sv.get("predicate_desc") or "") != (orig_dst_doc.get("predicate_desc") or "")
                or (sv.get("predicate_expr_json") or "") != (orig_dst_doc.get("predicate_expr_json") or "")
                or (sv.get("weights_expr_json") or "") != (orig_dst_doc.get("weights_expr_json") or "")
                or (sv.get("parent_view") or "") != (orig_dst_doc.get("parent_view") or "")
                or list(sv.get("view_page_weight_prefix") or [])
                != list(orig_dst_doc.get("view_page_weight_prefix") or [])
            )
            if src_vh != orig_dst_vh or src_has_appended_vpages or meta_differs:
                if in_lca and _view_matches_lca(orig_dst_doc, lca_views[vname]):
                    dst_views[vname]["view_page_hashes"] = _align_src_page_hashes(src_vh)
                    dst_views[vname]["total_selected_rows"] = sv["total_selected_rows"]
                    dst_views[vname]["predicate_desc"] = sv.get("predicate_desc", "")
                    dst_views[vname]["predicate_expr_json"] = sv.get("predicate_expr_json", "")
                    dst_views[vname]["weights_expr_json"] = sv.get("weights_expr_json", "")
                    dst_views[vname]["stale"] = bool(sv.get("stale", False))
                    dst_views[vname]["parent_view"] = sv.get("parent_view", "")
                    dst_views[vname]["view_page_row_prefix"] = _align_src_view_prefix(
                        sv.get("view_page_row_prefix"), is_float=False
                    )
                    dst_views[vname]["view_page_weight_prefix"] = _align_src_view_prefix(
                        sv.get("view_page_weight_prefix"), is_float=True
                    )
                elif (
                    in_lca
                    and not same_non_append_pages
                    and (lca_views[vname].get("predicate_expr_json") or "")
                    and (orig_dst_doc.get("predicate_expr_json") or "")
                    == (lca_views[vname].get("predicate_expr_json") or "")
                    and (sv.get("predicate_expr_json") or "") == (lca_views[vname].get("predicate_expr_json") or "")
                    and (orig_dst_doc.get("weights_expr_json") or "")
                    == (lca_views[vname].get("weights_expr_json") or "")
                    and (sv.get("weights_expr_json") or "") == (lca_views[vname].get("weights_expr_json") or "")
                    and (orig_dst_doc.get("parent_view") or "") == (lca_views[vname].get("parent_view") or "")
                    and (sv.get("parent_view") or "") == (lca_views[vname].get("parent_view") or "")
                    and orig_dst_vh[:n_lca] == lca_views[vname]["view_page_hashes"][:n_lca]
                    and src_vh[:n_lca] == lca_views[vname]["view_page_hashes"][:n_lca]
                ):
                    # Both branches appended disjoint pages and auto-refreshed the identical declarative view:
                    # concatenate shared LCA prefix + dst appended pages + src appended pages!
                    lca_v = lca_views[vname]
                    dst_tail = list(orig_dst_vh[n_lca : n_lca + n_dst_added])
                    while len(dst_tail) < n_dst_added:
                        dst_tail.append(_ZERO_HASH)
                    src_tail = list(src_vh[n_lca : n_lca + n_src_added])
                    while len(src_tail) < n_src_added:
                        src_tail.append(_ZERO_HASH)
                    dst_views[vname]["view_page_hashes"] = list(lca_v["view_page_hashes"][:n_lca]) + dst_tail + src_tail

                    def _concat_prefix(
                        lca_p: list[Any] | None,
                        dst_p: list[Any] | None,
                        src_p: list[Any] | None,
                        *,
                        is_float: bool,
                    ) -> list[Any]:
                        if not lca_p or not dst_p or not src_p:
                            return []
                        if len(lca_p) < n_lca + 1 or len(dst_p) < n_lca + 1 or len(src_p) < n_lca + 1:
                            return []
                        zero = 0.0 if is_float else 0
                        d_lca = [lca_p[i + 1] - lca_p[i] for i in range(n_lca)]
                        dst_end = min(len(dst_p) - 1, n_lca + n_dst_added)
                        d_dst = [dst_p[i + 1] - dst_p[i] for i in range(n_lca, dst_end)]
                        while len(d_dst) < n_dst_added:
                            d_dst.append(zero)
                        src_end = min(len(src_p) - 1, n_lca + n_src_added)
                        d_src = [src_p[i + 1] - src_p[i] for i in range(n_lca, src_end)]
                        while len(d_src) < n_src_added:
                            d_src.append(zero)
                        out: list[Any] = [zero]
                        for delta in d_lca + d_dst + d_src:
                            out.append(out[-1] + delta)
                        return out

                    cat_rp = _concat_prefix(
                        lca_v.get("view_page_row_prefix"),
                        orig_dst_doc.get("view_page_row_prefix"),
                        sv.get("view_page_row_prefix"),
                        is_float=False,
                    )
                    cat_wp = _concat_prefix(
                        lca_v.get("view_page_weight_prefix"),
                        orig_dst_doc.get("view_page_weight_prefix"),
                        sv.get("view_page_weight_prefix"),
                        is_float=True,
                    )
                    dst_views[vname]["view_page_row_prefix"] = cat_rp
                    dst_views[vname]["view_page_weight_prefix"] = cat_wp
                    if cat_rp:
                        dst_views[vname]["total_selected_rows"] = int(cat_rp[-1])
                    else:
                        dst_views[vname]["total_selected_rows"] = (
                            int(orig_dst_doc.get("total_selected_rows", 0))
                            + int(sv.get("total_selected_rows", 0))
                            - int(lca_v.get("total_selected_rows", 0))
                        )
                    dst_views[vname]["stale"] = bool(orig_dst_doc.get("stale", False)) or bool(sv.get("stale", False))
                elif not in_lca or not _view_matches_lca(sv, lca_views[vname]):
                    raise MergeConflictError(f"Both branches modified selection view {vname!r}")
        elif in_src and not in_dst:
            sv = src_views[vname]
            if in_lca:
                # dst dropped this view since LCA!
                if _view_matches_lca(sv, lca_views[vname]):
                    continue  # Honor dst's drop!
                raise MergeConflictError(f"Concurrent drop vs modify on selection view {vname!r}")
            new_v = json.loads(json.dumps(sv))
            new_v["view_page_hashes"] = _align_src_page_hashes(sv["view_page_hashes"])
            new_v["view_page_row_prefix"] = _align_src_view_prefix(sv.get("view_page_row_prefix"), is_float=False)
            new_v["view_page_weight_prefix"] = _align_src_view_prefix(sv.get("view_page_weight_prefix"), is_float=True)
            merged["selection_views"].append(new_v)
        elif in_dst and not in_src and in_lca:
            # src dropped this view since LCA!
            if _view_matches_lca(dst_views_orig_doc[vname], lca_views[vname]):
                dropped_views.add(vname)
            else:
                raise MergeConflictError(f"Concurrent drop vs modify on selection view {vname!r}")

    if dropped_views:
        merged["selection_views"] = [
            dv for dv in merged.get("selection_views", []) if dv["view_name"] not in dropped_views
        ]

    for dv in merged.get("selection_views", []):
        while len(dv["view_page_hashes"]) < total_pages:
            dv["view_page_hashes"].append(_ZERO_HASH)
        vrp = dv.get("view_page_row_prefix")
        if vrp:
            while len(vrp) < total_pages + 1:
                vrp.append(int(vrp[-1]))
        vwp = dv.get("view_page_weight_prefix")
        if vwp:
            while len(vwp) < total_pages + 1:
                vwp.append(float(vwp[-1]))

    # 3b. Merge deletion vector (LDSM_TLV_DELETION_VECTOR) per base page
    lca_dv = lca.get("deletion_vector")
    dst_dv = dst.get("deletion_vector")
    src_dv = src.get("deletion_vector")
    if lca_dv is not None or dst_dv is not None or src_dv is not None:
        lca_dh = list(lca_dv["del_page_hashes"]) if lca_dv else [_ZERO_HASH] * n_lca
        lca_dp = [int(x) for x in lca_dv["del_page_row_prefix"]] if lca_dv else [0] * (n_lca + 1)
        dst_dh = list(dst_dv["del_page_hashes"]) if dst_dv else [_ZERO_HASH] * len(dst["base_pages"]["page_hashes"])
        dst_dp = (
            [int(x) for x in dst_dv["del_page_row_prefix"]]
            if dst_dv
            else [0] * (len(dst["base_pages"]["page_hashes"]) + 1)
        )
        src_dh_raw = list(src_dv["del_page_hashes"]) if src_dv else [_ZERO_HASH] * len(src["base_pages"]["page_hashes"])
        src_dp_raw = (
            [int(x) for x in src_dv["del_page_row_prefix"]]
            if src_dv
            else [0] * (len(src["base_pages"]["page_hashes"]) + 1)
        )

        aligned_src_dh = _align_src_page_hashes(src_dh_raw)
        aligned_src_dp = _align_src_view_prefix(src_dp_raw, is_float=False)
        if len(aligned_src_dp) != total_pages + 1:
            aligned_src_dp = [0] * (total_pages + 1)

        while len(dst_dh) < total_pages:
            dst_dh.append(_ZERO_HASH)
        while len(dst_dp) < total_pages + 1:
            dst_dp.append(dst_dp[-1])
        while len(lca_dh) < total_pages:
            lca_dh.append(_ZERO_HASH)
        while len(lca_dp) < total_pages + 1:
            lca_dp.append(lca_dp[-1])

        merged_dh: list[list[int]] = []
        merged_dp: list[int] = [0]
        for p in range(total_pages):
            lh = lca_dh[p]
            dh = dst_dh[p]
            sh = aligned_src_dh[p]
            dd = dst_dp[p + 1] - dst_dp[p]
            sd = aligned_src_dp[p + 1] - aligned_src_dp[p]
            if sh == lh:
                merged_dh.append(dh)
                merged_dp.append(merged_dp[-1] + dd)
            elif dh == lh:
                merged_dh.append(sh)
                merged_dp.append(merged_dp[-1] + sd)
            elif dh == sh:
                merged_dh.append(dh)
                merged_dp.append(merged_dp[-1] + dd)
            else:
                raise MergeConflictError(f"Both branches modified deletion vector on base page {p}")

        total_del = merged_dp[-1]
        if total_del > 0:
            merged["deletion_vector"] = {
                "total_deleted_rows": total_del,
                "del_page_hashes": merged_dh,
                "del_page_row_prefix": merged_dp,
            }
            # Guard against view-vs-DV resurrection: if one branch modified DV on page `p`
            # while the other branch created or modified a selection view selecting rows on `p`
            # (or kept a view that never subtracted the other branch's new deletes), raise conflict!
            for mv in merged.get("selection_views", []):
                vname = str(mv["view_name"])
                mvh = mv.get("view_page_hashes") or []
                dvh = dst_views_orig.get(vname, [])
                svh = _align_src_page_hashes(src_views[vname]["view_page_hashes"]) if vname in src_views else []
                for p in range(total_pages):
                    if p >= len(mvh) or mvh[p] == _ZERO_HASH:
                        continue
                    lh = lca_dh[p]
                    dh = dst_dh[p]
                    sh = aligned_src_dh[p]
                    dv_changed_dst = dh != lh
                    dv_changed_src = sh != lh
                    if not (dv_changed_dst or dv_changed_src):
                        continue
                    # Determine which side supplied this view page hash:
                    # - if dst changed DV on `p`, view must not come from src/unchanged-src!
                    # - if src changed DV on `p`, view must not come from dst/unchanged-dst!
                    dst_h = dvh[p] if p < len(dvh) else _ZERO_HASH
                    src_h = svh[p] if p < len(svh) else _ZERO_HASH
                    if dv_changed_dst and mvh[p] != dst_h:
                        raise MergeConflictError(
                            f"Selection view {vname!r} conflicts with concurrent deletion vector on base page {p}"
                        )
                    if dv_changed_src and mvh[p] != src_h:
                        raise MergeConflictError(
                            f"Selection view {vname!r} conflicts with concurrent deletion vector on base page {p}"
                        )
        else:
            merged["deletion_vector"] = None
        merged["meta"]["total_rows"] = int(merged["base_pages"]["page_row_prefix"][-1]) - total_del

    # 4. Merge logical columns strictly by immutable `column_uuid`!
    lca_layer_id_to_name: dict[int, str] = {0: ""}
    for layer in lca.get("sidecar_layers", []):
        lca_layer_id_to_name[int(layer["layer_id"])] = str(layer["layer_name"])
    dst_layer_id_to_name: dict[int, str] = {0: ""}
    for layer in dst.get("sidecar_layers", []):
        dst_layer_id_to_name[int(layer["layer_id"])] = str(layer["layer_name"])
    src_layer_id_to_name: dict[int, str] = {0: ""}
    for layer in src.get("sidecar_layers", []):
        src_layer_id_to_name[int(layer["layer_id"])] = str(layer["layer_name"])

    lca_cols = {_uuid_list_to_hex(c["column_uuid"]): c for c in lca["schema"]["columns"]}
    dst_cols = {_uuid_list_to_hex(c["column_uuid"]): c for c in merged["schema"]["columns"]}
    src_cols = {_uuid_list_to_hex(c["column_uuid"]): c for c in src["schema"]["columns"]}
    lca_res_by_id = {int(r["logical_column_id"]): r for r in lca["resolution"]}
    dst_res_by_id = {int(r["logical_column_id"]): r for r in merged["resolution"]}
    src_res_by_id = {int(r["logical_column_id"]): r for r in src["resolution"]}

    next_cid = max(int(dst["meta"]["next_column_id"]), int(src["meta"]["next_column_id"]))

    for cu, sc in src_cols.items():
        if cu not in dst_cols:
            # New column added on src! Remap logical_column_id cleanly if sidecar, check conflict if base.
            src_is_tomb = (int(sc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0
            sc_lcid = int(sc["logical_column_id"])
            sres = src_res_by_id.get(sc_lcid)
            if src_is_tomb:
                # Preserve tombstoned column entry without requiring an active resolution or sidecar layer.
                new_c = json.loads(json.dumps(sc))
                new_lcid = next_cid
                next_cid += 1
                new_c["logical_column_id"] = new_lcid
                merged["schema"]["columns"].append(new_c)
                if sres is not None and int(sres["layer_id"]) in src_layer_id_remap:
                    new_res = json.loads(json.dumps(sres))
                    new_res["logical_column_id"] = new_lcid
                    new_res["layer_id"] = src_layer_id_remap[int(sres["layer_id"])]
                    fb_lid = int(new_res.get("fallback_layer_id", 0))
                    if fb_lid > 0:
                        if fb_lid in src_layer_id_remap:
                            new_res["fallback_layer_id"] = src_layer_id_remap[fb_lid]
                        else:
                            new_res["fallback_layer_id"] = 0
                            new_res["flags"] = 0
                    merged["resolution"].append(new_res)
                continue
            if sres is None:
                raise MergeConflictError(
                    f"Active column {sc['name']!r} on source branch is missing resolution metadata"
                )
            if int(sres["layer_id"]) not in src_layer_id_remap:
                raise MergeConflictError(
                    f"Active column {sc['name']!r} references missing sidecar layer_id={sres['layer_id']}"
                )
            if int(sres["layer_id"]) == 0:
                # Base column added on src -> conflict if dst also added base columns
                dst_new_base = [
                    u
                    for u in dst_cols
                    if u not in lca_cols
                    and any(
                        int(r["logical_column_id"]) == int(dst_cols[u]["logical_column_id"]) and int(r["layer_id"]) == 0
                        for r in dst["resolution"]
                    )
                ]
                if dst_new_base:
                    raise MergeConflictError("Both branches added new base-chunk columns")
            new_c = json.loads(json.dumps(sc))
            new_lcid = next_cid
            next_cid += 1
            new_c["logical_column_id"] = new_lcid
            merged["schema"]["columns"].append(new_c)
            new_res = json.loads(json.dumps(sres))
            new_res["logical_column_id"] = new_lcid
            new_res["layer_id"] = src_layer_id_remap[int(sres["layer_id"])]
            fb_lid = int(new_res.get("fallback_layer_id", 0))
            if fb_lid > 0:
                if fb_lid not in src_layer_id_remap:
                    raise MergeConflictError(f"Column {sc['name']!r} references missing fallback_layer_id={fb_lid}")
                new_res["fallback_layer_id"] = src_layer_id_remap[fb_lid]
            merged["resolution"].append(new_res)
        else:
            dc = dst_cols[cu]
            lc = lca_cols.get(cu)
            if lc is not None:
                # Check concurrent rename / drop / cast / replace conflicts
                src_tomb = (int(sc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0
                dst_tomb = (int(dc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0
                lca_tomb = (int(lc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0

                src_type = (
                    int(sc["logical_type_id"]),
                    int(sc.get("elem_dtype_id", 0)),
                    int(sc.get("list_depth", 0)),
                    tuple(sc.get("shape", [])),
                )
                dst_type = (
                    int(dc["logical_type_id"]),
                    int(dc.get("elem_dtype_id", 0)),
                    int(dc.get("list_depth", 0)),
                    tuple(dc.get("shape", [])),
                )
                lca_type = (
                    int(lc["logical_type_id"]),
                    int(lc.get("elem_dtype_id", 0)),
                    int(lc.get("list_depth", 0)),
                    tuple(lc.get("shape", [])),
                )

                if src_tomb != dst_tomb:
                    lres_chk = lca_res_by_id.get(int(lc["logical_column_id"]))
                    dres_chk = dst_res_by_id.get(int(dc["logical_column_id"]))
                    sres_chk = src_res_by_id.get(int(sc["logical_column_id"]))
                    if dst_tomb == lca_tomb:
                        # Only src changed tombstone state -> check if dst modified column name/type/data/overlay!
                        dst_layer_changed = False
                        if lres_chk is not None and dres_chk is not None:
                            l_ln = lca_layer_id_to_name.get(int(lres_chk["layer_id"]), "")
                            d_ln = dst_layer_id_to_name.get(int(dres_chk["layer_id"]), "")
                            if d_ln != l_ln or (
                                d_ln
                                and d_ln in dst_layers_orig
                                and d_ln in lca_layers
                                and not _hashes_match_lca(
                                    dst_layers_orig[d_ln], lca_layers[d_ln]["sidecar_page_hashes"]
                                )
                            ):
                                dst_layer_changed = True
                        if dc["name"] != lc["name"] or dst_type != lca_type or dst_layer_changed:
                            raise MergeConflictError(f"Concurrent drop vs modify on column {dc['name']!r}")
                        dc["flags"] = sc["flags"]
                    elif src_tomb == lca_tomb:
                        # Only dst changed tombstone state -> check if src modified column name/type/data/overlay!
                        src_layer_changed = False
                        if lres_chk is not None and sres_chk is not None:
                            l_ln = lca_layer_id_to_name.get(int(lres_chk["layer_id"]), "")
                            s_ln = src_layer_id_to_name.get(int(sres_chk["layer_id"]), "")
                            if s_ln != l_ln or (
                                s_ln
                                and s_ln in src_layers
                                and s_ln in lca_layers
                                and not _hashes_match_lca(
                                    src_layers[s_ln]["sidecar_page_hashes"], lca_layers[s_ln]["sidecar_page_hashes"]
                                )
                            ):
                                src_layer_changed = True
                        if sc["name"] != lc["name"] or src_type != lca_type or src_layer_changed:
                            raise MergeConflictError(f"Concurrent drop vs modify on column {dc['name']!r}")
                    else:
                        raise MergeConflictError(f"Concurrent drop conflict on column {dc['name']!r}")
                # Propagate NULLABLE bit across branches (OR — once nullable on either side, stays nullable!)
                dc["flags"] = int(dc["flags"]) | (int(sc["flags"]) & COL_SCHEMA_FLAG_NULLABLE)

                # Resolve UNRESOLVED_ALL_NULL / UNRESOLVED_EMPTY_LIST flags across branches
                unresolved_mask = COL_SCHEMA_FLAG_UNRESOLVED_ALL_NULL | COL_SCHEMA_FLAG_UNRESOLVED_EMPTY_LIST
                lca_unres = int(lc["flags"]) & unresolved_mask
                dst_unres = int(dc["flags"]) & unresolved_mask
                src_unres = int(sc["flags"]) & unresolved_mask

                # Rename merge
                if sc["name"] != lc["name"] and dc["name"] == lc["name"]:
                    dc["name"] = sc["name"]
                elif sc["name"] != lc["name"] and dc["name"] != lc["name"] and sc["name"] != dc["name"]:
                    raise MergeConflictError(
                        f"Conflicting renames on column_uuid {cu}: {dc['name']!r} vs {sc['name']!r}"
                    )
                # Widening cast / shape / list_depth / unresolved-type resolution merge
                src_type_changed = src_type != lca_type or src_unres != lca_unres
                dst_type_changed = dst_type != lca_type or dst_unres != lca_unres
                if src_type_changed and not dst_type_changed:
                    dc["logical_type_id"] = sc["logical_type_id"]
                    dc["elem_dtype_id"] = sc.get("elem_dtype_id", 0)
                    dc["list_depth"] = sc.get("list_depth", 0)
                    dc["shape"] = list(sc.get("shape", []))
                    dc["flags"] = (int(dc["flags"]) & ~unresolved_mask) | src_unres
                    if (int(sc["flags"]) & COL_SCHEMA_FLAG_HAS_DEFAULT) != 0:
                        dc["flags"] = int(dc["flags"]) | COL_SCHEMA_FLAG_HAS_DEFAULT
                        if "default_value_bytes" in sc:
                            dc["default_value_bytes"] = list(sc["default_value_bytes"])
                    else:
                        dc["flags"] = int(dc["flags"]) & ~COL_SCHEMA_FLAG_HAS_DEFAULT
                        dc["default_value_bytes"] = []
                elif src_type_changed and dst_type_changed and (src_type != dst_type or src_unres != dst_unres):
                    raise MergeConflictError(f"Conflicting dtype casts on column {dc['name']!r}")
                else:
                    # If both sides agreed (or only dst resolved), clear any unresolved flag cleared on either side
                    dc["flags"] = (int(dc["flags"]) & ~unresolved_mask) | (dst_unres & src_unres)

                # Propagate sidecar layer resolution updates (remap fallback_layer_id; handle tombstone transitions!)
                if (int(dc["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0:
                    dc_lcid = int(dc["logical_column_id"])
                    if dc_lcid in dst_res_by_id:
                        merged["resolution"] = [
                            r for r in merged.get("resolution", []) if int(r["logical_column_id"]) != dc_lcid
                        ]
                        dst_res_by_id.pop(dc_lcid, None)
                else:
                    lres = lca_res_by_id.get(int(lc["logical_column_id"]))
                    dres = dst_res_by_id.get(int(dc["logical_column_id"]))
                    sres = src_res_by_id.get(int(sc["logical_column_id"]))
                    if dres is None and sres is not None:
                        # Source un-tombstoned a column that had no resolution entry on dst (e.g. rollback).
                        src_lid = int(sres["layer_id"])
                        if src_lid not in src_layer_id_remap:
                            raise MergeConflictError(
                                f"Column {dc['name']!r} on source branch references missing layer_id={src_lid}"
                            )
                        src_fb_lid = int(sres.get("fallback_layer_id", 0))
                        if src_fb_lid > 0 and src_fb_lid not in src_layer_id_remap:
                            raise MergeConflictError(
                                f"Column {dc['name']!r} on source branch references missing "
                                f"fallback_layer_id={src_fb_lid}"
                            )
                        new_res = json.loads(json.dumps(sres))
                        new_res["logical_column_id"] = int(dc["logical_column_id"])
                        new_res["layer_id"] = src_layer_id_remap[src_lid]
                        new_res["fallback_layer_id"] = src_layer_id_remap[src_fb_lid] if src_fb_lid > 0 else 0
                        merged["resolution"].append(new_res)
                        dst_res_by_id[int(dc["logical_column_id"])] = new_res
                    elif lres is not None and dres is not None and sres is not None:
                        src_lid = int(sres["layer_id"])
                        if src_lid not in src_layer_id_remap:
                            raise MergeConflictError(
                                f"Column {dc['name']!r} on source branch references missing layer_id={src_lid}"
                            )
                        src_fb_lid = int(sres.get("fallback_layer_id", 0))
                        if src_fb_lid > 0 and src_fb_lid not in src_layer_id_remap:
                            raise MergeConflictError(
                                f"Column {dc['name']!r} on source branch references missing "
                                f"fallback_layer_id={src_fb_lid}"
                            )
                        lca_lid = int(lres["layer_id"])
                        lca_fb_lid = int(lres.get("fallback_layer_id", 0))
                        dst_lid = int(dres["layer_id"])
                        dst_fb_lid = int(dres.get("fallback_layer_id", 0))

                        lca_res_sig = (
                            lca_layer_id_to_name.get(lca_lid, f"__missing:{lca_lid}"),
                            int(lres["file_local_column_id"]),
                            int(lres.get("flags", 0)),
                            lca_layer_id_to_name.get(lca_fb_lid, f"__missing:{lca_fb_lid}"),
                            int(lres.get("fallback_file_local_column_id", 0)),
                        )
                        dst_res_sig = (
                            dst_layer_id_to_name.get(dst_lid, f"__missing:{dst_lid}"),
                            int(dres["file_local_column_id"]),
                            int(dres.get("flags", 0)),
                            dst_layer_id_to_name.get(dst_fb_lid, f"__missing:{dst_fb_lid}"),
                            int(dres.get("fallback_file_local_column_id", 0)),
                        )
                        src_res_sig = (
                            src_layer_id_to_name.get(src_lid, f"__missing:{src_lid}"),
                            int(sres["file_local_column_id"]),
                            int(sres.get("flags", 0)),
                            src_layer_id_to_name.get(src_fb_lid, f"__missing:{src_fb_lid}"),
                            int(sres.get("fallback_file_local_column_id", 0)),
                        )
                        if src_res_sig != lca_res_sig:
                            if dst_res_sig == lca_res_sig:
                                dres["layer_id"] = src_layer_id_remap[src_lid]
                                dres["file_local_column_id"] = int(sres["file_local_column_id"])
                                dres["flags"] = int(sres.get("flags", 0))
                                dres["fallback_layer_id"] = src_layer_id_remap[src_fb_lid] if src_fb_lid > 0 else 0
                                dres["fallback_file_local_column_id"] = int(
                                    sres.get("fallback_file_local_column_id", 0)
                                )
                            elif src_res_sig != dst_res_sig:
                                raise MergeConflictError(
                                    f"Conflicting resolution updates on column {dc['name']!r}: "
                                    f"{dst_res_sig!r} vs {src_res_sig!r}"
                                )
            else:
                # Both dst and src contain column_uuid `cu`, but `lca` does not (explicit `base=` or
                # criss-cross merge): verify schema & resolution agree rather than silently dropping src edits.
                src_sig = (
                    sc["name"],
                    int(sc["logical_type_id"]),
                    int(sc.get("elem_dtype_id", 0)),
                    int(sc.get("list_depth", 0)),
                    tuple(sc.get("shape", [])),
                    int(sc["flags"]),
                )
                dst_sig = (
                    dc["name"],
                    int(dc["logical_type_id"]),
                    int(dc.get("elem_dtype_id", 0)),
                    int(dc.get("list_depth", 0)),
                    tuple(dc.get("shape", [])),
                    int(dc["flags"]),
                )
                dres = dst_res_by_id.get(int(dc["logical_column_id"]))
                sres = src_res_by_id.get(int(sc["logical_column_id"]))
                d_rsig = (
                    (
                        dst_layer_id_to_name.get(int(dres["layer_id"]), ""),
                        int(dres["file_local_column_id"]),
                        int(dres.get("flags", 0)),
                        dst_layer_id_to_name.get(int(dres.get("fallback_layer_id", 0)), ""),
                        int(dres.get("fallback_file_local_column_id", 0)),
                    )
                    if dres is not None
                    else None
                )
                s_rsig = (
                    (
                        src_layer_id_to_name.get(int(sres["layer_id"]), ""),
                        int(sres["file_local_column_id"]),
                        int(sres.get("flags", 0)),
                        src_layer_id_to_name.get(int(sres.get("fallback_layer_id", 0)), ""),
                        int(sres.get("fallback_file_local_column_id", 0)),
                    )
                    if sres is not None
                    else None
                )
                if src_sig != dst_sig or d_rsig != s_rsig:
                    raise MergeConflictError(
                        f"Both branches define column {dc['name']!r} (uuid={cu}) absent from LCA with conflicting "
                        f"schema or resolution"
                    )

    # Verify post-merge active column name uniqueness & non-empty base-layer invariants
    seen_active_names: set[str] = set()
    active_lcids: set[int] = set()
    for c in merged["schema"]["columns"]:
        if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) == 0:
            if c["name"] in seen_active_names:
                raise MergeConflictError(f"Post-merge duplicate active column name: {c['name']!r}")
            seen_active_names.add(c["name"])
            active_lcids.add(int(c["logical_column_id"]))
    if merged["schema"]["columns"] and not seen_active_names:
        raise MergeConflictError("Cannot merge: concurrent drop_columns removed all active columns")
    post_res_by_lcid = {int(r["logical_column_id"]): r for r in merged.get("resolution", [])}
    for lcid in active_lcids:
        if lcid not in post_res_by_lcid:
            raise MergeConflictError(f"Post-merge active column logical_column_id={lcid} has no resolution entry")
    if active_lcids and int(merged.get("base_pages", {}).get("total_chunks", 0)) > 0:
        has_base_col = any(
            int(post_res_by_lcid[lcid]["layer_id"]) == 0
            or (
                int(post_res_by_lcid[lcid].get("fallback_layer_id", 0)) == 0
                and int(post_res_by_lcid[lcid].get("fallback_file_local_column_id", 0)) > 0
            )
            for lcid in active_lcids
        )
        if not has_base_col:
            raise MergeConflictError("Cannot merge: concurrent drop_columns removed the last base-layer column")

    # If any sidecar layer has missing (`_ZERO_HASH`) pages after padding/alignment and a column
    # backed by that layer has no fallback layer covering missing pages, mark the column nullable
    # so readers and schema validators agree with the implicit NULLs on uncovered pages.
    sparse_sidecar_layer_ids = {
        int(layer["layer_id"])
        for layer in merged.get("sidecar_layers", [])
        if any(h == _ZERO_HASH for h in layer.get("sidecar_page_hashes", []))
    }
    if sparse_sidecar_layer_ids:
        res_by_lcid = {int(r["logical_column_id"]): r for r in merged.get("resolution", [])}
        for c in merged["schema"]["columns"]:
            if (int(c["flags"]) & COL_SCHEMA_FLAG_TOMBSTONED) != 0:
                continue
            r = res_by_lcid.get(int(c["logical_column_id"]))
            if r is None:
                continue
            lid = int(r["layer_id"])
            fb_lid = int(r.get("fallback_layer_id", 0))
            res_flags = int(r.get("flags", 0))
            # Overlay/fallback columns (`res_flags != 0` or `fb_lid > 0`) fall back to base/fallback.
            if lid in sparse_sidecar_layer_ids and fb_lid == 0 and res_flags == 0:
                c["flags"] = int(c["flags"]) | COL_SCHEMA_FLAG_NULLABLE

    # Reconcile schema-level JSON specs:
    # - pytree_spec_json: structural 3-way merge of per-column codec maps when non-codec fields agree
    # - group_layouts_json: union disjoint schema_fingerprint entries so parallel appends merge cleanly!
    lca_pt = lca["schema"].get("pytree_spec_json", "")
    dst_pt = merged["schema"].get("pytree_spec_json", "")
    src_pt = src["schema"].get("pytree_spec_json", "")
    if src_pt != lca_pt:
        if dst_pt == lca_pt:
            merged["schema"]["pytree_spec_json"] = src_pt
        elif dst_pt != src_pt:
            merged_pt_str: str | None = None
            try:
                lca_d = json.loads(lca_pt) if lca_pt else {}
                dst_d = json.loads(dst_pt) if dst_pt else {}
                src_d = json.loads(src_pt) if src_pt else {}
                if isinstance(lca_d, dict) and isinstance(dst_d, dict) and isinstance(src_d, dict):
                    codec_keys = {"col_codecs", "col_codecs_by_uuid"}
                    dst_base = {k: v for k, v in dst_d.items() if k not in codec_keys}
                    src_base = {k: v for k, v in src_d.items() if k not in codec_keys}
                    lca_base = {k: v for k, v in lca_d.items() if k not in codec_keys}
                    if dst_base in (src_base, lca_base) or src_base == lca_base:
                        out_pt = dict(src_base if dst_base == lca_base else dst_base)
                        for ck in ("col_codecs", "col_codecs_by_uuid"):
                            lm = lca_d.get(ck) or {}
                            dm = dict(dst_d.get(ck) or {})
                            sm = src_d.get(ck) or {}
                            if not isinstance(lm, dict) or not isinstance(dm, dict) or not isinstance(sm, dict):
                                raise MergeConflictError("Both branches modified schema.pytree_spec_json incompatibly")
                            for key in set(lm) | set(dm) | set(sm):
                                lv = lm.get(key)
                                dv = dm.get(key)
                                sv = sm.get(key)
                                if sv != lv:
                                    if dv == lv:
                                        if sv is None:
                                            dm.pop(key, None)
                                        else:
                                            dm[key] = sv
                                    elif dv != sv:
                                        raise MergeConflictError(f"Conflicting pytree_spec_json {ck} entry for {key!r}")
                            if dm:
                                out_pt[ck] = dm
                        merged_pt_str = json.dumps(out_pt, separators=(",", ":"), sort_keys=True) if out_pt else "{}"
            except MergeConflictError:
                raise
            except Exception:
                merged_pt_str = None
            if merged_pt_str is None:
                raise MergeConflictError("Both branches modified schema.pytree_spec_json incompatibly")
            merged["schema"]["pytree_spec_json"] = merged_pt_str

    lca_gl_raw = lca["schema"].get("group_layouts_json", "{}") or "{}"
    dst_gl_raw = merged["schema"].get("group_layouts_json", "{}") or "{}"
    src_gl_raw = src["schema"].get("group_layouts_json", "{}") or "{}"
    if src_gl_raw != lca_gl_raw:
        if dst_gl_raw == lca_gl_raw:
            merged["schema"]["group_layouts_json"] = src_gl_raw
        elif dst_gl_raw != src_gl_raw:
            try:
                dst_gl = json.loads(dst_gl_raw)
                src_gl = json.loads(src_gl_raw)
                if isinstance(dst_gl, dict) and isinstance(src_gl, dict):
                    for fp_k, layout_v in src_gl.items():
                        if fp_k in dst_gl and dst_gl[fp_k] != layout_v:
                            raise MergeConflictError(f"Conflicting group_layouts_json for fingerprint {fp_k}")
                        dst_gl[fp_k] = layout_v
                    merged["schema"]["group_layouts_json"] = json.dumps(dst_gl, separators=(",", ":"), sort_keys=True)
                else:
                    raise MergeConflictError("Both branches modified schema.group_layouts_json incompatibly")
            except MergeConflictError:
                raise
            except Exception as exc:
                raise MergeConflictError("Both branches modified schema.group_layouts_json incompatibly") from exc

    # Storage namespaces conflict check
    dst_ns = {int(n["ns_id"]): (n["uri_prefix"], n["credential_scope"]) for n in merged.get("storage_namespaces", [])}
    for sn in src.get("storage_namespaces", []):
        nid = int(sn["ns_id"])
        val = (sn["uri_prefix"], sn["credential_scope"])
        if nid in dst_ns and dst_ns[nid] != val:
            raise MergeConflictError(f"Conflicting STORAGE_NAMESPACES ns_id={nid}")
        if nid not in dst_ns:
            merged.setdefault("storage_namespaces", []).append(sn)

    merged["meta"]["next_column_id"] = next_cid
    return merged
