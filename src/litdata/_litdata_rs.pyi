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

"""PEP 484 type stubs for the compiled ``litdata._litdata_rs`` PyO3 extension module."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

_PytreeColumn = (
    tuple[Literal["int", "float", "bool", "bytes", "raw", "str", "ragged_tensor", "ragged_numpy"], Any]
    | tuple[Literal["uniform_tensor", "uniform_numpy"], int, tuple[int, ...], bytearray]
)

class Ldv2CasConflictError(Exception): ...

class Ldv2DlpackView:
    shape: tuple[int, ...]
    dtype_id: int
    byte_offset: int
    nbytes: int
    readonly: bool
    def __len__(self) -> int: ...
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

class Ldv2BufferSlice:
    def __len__(self) -> int: ...
    def __getitem__(self, key: int) -> int: ...
    def tobytes(self) -> bytes: ...
    def view(
        self,
        dtype_id: int,
        shape: Sequence[int],
        byte_offset: int = 0,
    ) -> Ldv2DlpackView: ...
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

class Ldv2OwnedBuffer:
    def __len__(self) -> int: ...
    def tobytes(self) -> bytes: ...
    def view(
        self,
        dtype_id: int,
        shape: Sequence[int],
        byte_offset: int = 0,
        readonly: bool = False,
    ) -> Ldv2DlpackView: ...
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

class ChunkReader:
    def __init__(
        self,
        max_chunks: int = 128,
        max_frame_entries: int = 64,
        max_frame_bytes: int = 134217728,
    ) -> None: ...
    def clear(self) -> None: ...
    def evict(self, path: str) -> None: ...
    def inspect_chunk(self, path: str) -> dict[str, Any]: ...
    def read_tokens_batch(
        self,
        path: str,
        header_offset: int,
        block_bytes: int,
        rel_indices: Sequence[int],
    ) -> bytearray: ...
    def read_tokens_batch_into(
        self,
        path: str,
        header_offset: int,
        block_bytes: int,
        rel_indices: Sequence[int],
        dst_buf: Any,
        dst_row_offset: int = 0,
    ) -> int: ...
    def read_pytree_items(
        self,
        path: str,
        item_indices: Sequence[int],
        field_specs: Sequence[str],
        sample_zstd: bool = False,
        expect_framed: bool = False,
        expected_num_items: int | None = None,
    ) -> list[_PytreeColumn] | None: ...
    def read_pytree_batch_into(
        self,
        path: str,
        item_indices: Sequence[int],
        field_specs: Sequence[str],
        expected_dtypes: Sequence[int],
        expected_shapes: Sequence[Sequence[int]],
        row_bytes: Sequence[int],
        dst_buffers: Sequence[Any],
        start_row: int = 0,
        sample_zstd: bool = False,
        expect_framed: bool = False,
        expected_num_items: int | None = None,
    ) -> bool: ...

class ChunkReaderV2:
    @staticmethod
    def open_file(
        path: str,
        dek_map: dict[int, bytes] | None = None,
        require_encryption: bool = False,
        sequential: bool = False,
    ) -> ChunkReaderV2: ...
    @staticmethod
    def from_bytes(
        data: bytes,
        dek_map: dict[int, bytes] | None = None,
        require_encryption: bool = False,
    ) -> ChunkReaderV2: ...
    def num_rows(self) -> int: ...
    def chunk_uuid_hex(self) -> str: ...
    def footer_auth_or_blake3_hex(self) -> str: ...
    def verify_manifest_identity(
        self,
        expected_chunk_uuid_hex: str,
        expected_footer_auth_or_blake3_hex: str,
    ) -> None: ...
    def group_layouts_json(self) -> str: ...
    def schema_fingerprint(self) -> int: ...
    def column_names(self) -> list[str]: ...
    def column_id_to_name(self) -> dict[int, str]: ...
    def schema_json(self) -> str: ...
    def pytree_spec_json(self) -> str | None: ...
    def verify(self, deep: bool) -> None: ...
    def read_column(self, name: str) -> dict[str, Any]: ...
    def read_columns(self, names: Sequence[str], fast_py: bool = False) -> list[dict[str, Any]]: ...
    def read_columns_dlpack(
        self,
        names: Sequence[str],
        readonly: bool | None = None,
        expected_ltypes: Sequence[int] | None = None,
    ) -> list[Any]: ...
    def read_columns_arrow_buffers(self, names: Sequence[str]) -> list[dict[str, Any]]: ...
    def is_sparse_patch(self) -> bool: ...
    def sidecar_provenance_json(self) -> str | None: ...
    def sparse_row_indices(self) -> list[int] | None: ...
    def take_column_rows(self, name: str, row_indices: Any, fast_py: bool = False) -> dict[str, Any]: ...
    def take_columns_rows(
        self, names: Sequence[str], row_indices: Any, fast_py: bool = False
    ) -> list[dict[str, Any]]: ...
    def take_fixed_bytes_batch(self, name: str, row_indices: Any) -> bytearray | None: ...
    def take_fixed_bytes_into(
        self,
        name: str,
        row_indices: Any,
        dst_buf: Any,
        dst_row_offset: int = 0,
        expected_row_bytes: int | None = None,
    ) -> bool: ...
    def take_fixed_columns_into(
        self,
        col_names: Sequence[str],
        row_indices: Any,
        dst_bufs: Sequence[Any],
        dst_row_offset: int = 0,
        expected_row_bytes: Sequence[int] | None = None,
    ) -> bool: ...
    def column_total_elements(self, name: str) -> int | None: ...
    def column_rows_elements(self, name: str, row_indices: Any) -> int | None: ...
    def take_bytes_slices(self, name: str, row_indices: Any) -> list[Ldv2BufferSlice] | None: ...
    def take_bytes_slices_and_i32(
        self,
        bytes_col: str,
        i32_col: str,
        row_indices: Any,
    ) -> tuple[list[Ldv2BufferSlice], list[int]] | None: ...
    def take_bytes_views_and_i64(
        self,
        bytes_col: str,
        i32_col: str,
        row_indices: Any,
        copy_bytes: bool = False,
        chunk_mv: memoryview | None = None,
    ) -> tuple[list[memoryview | bytes], list[int]] | None: ...
    def take_bytes_and_i64_into(
        self,
        bytes_col: str,
        i32_col: str,
        row_indices: Any,
        dst_lbl_buf: Any,
        dst_row_offset: int = 0,
        label_itemsize: int = 8,
    ) -> list[bytes] | None: ...
    def take_bytes_slices_and_i32_into(
        self,
        bytes_col: str,
        i32_col: str,
        row_indices: Any,
        dst_lbl_buf: Any,
        dst_row_offset: int = 0,
        label_itemsize: int = 8,
    ) -> list[Ldv2BufferSlice] | None: ...
    def take_bytes_ptrs_and_i32_into(
        self,
        bytes_col: str,
        i32_col: str,
        row_indices: Any,
        dst_ptrs_buf: Any,
        dst_lens_buf: Any,
        dst_lbl_buf: Any,
        dst_row_offset: int = 0,
        label_itemsize: int = 8,
    ) -> Ldv2BufferSlice | None: ...
    def take_bytes_ptrs_into(
        self,
        bytes_col: str,
        row_indices: Any,
        dst_ptrs_buf: Any,
        dst_lens_buf: Any,
    ) -> Ldv2BufferSlice | None: ...
    def take_varlen_columns_batch(
        self,
        col_names: Sequence[str],
        row_indices: Any,
    ) -> list[list[Any]] | None: ...
    def raw_mmap_memoryview(self) -> memoryview | None: ...
    def take_vlm_batch_fast(
        self,
        id_col: str,
        text_col: str,
        images_col: str,
        row_indices: Any,
        copy_bytes: bool = False,
        chunk_mv: memoryview | None = None,
    ) -> list[dict[str, Any]] | None: ...
    def take_text_meta_batch(
        self,
        str_cols: Sequence[str],
        i64_cols: Sequence[str],
        row_indices: Any,
    ) -> list[dict[str, Any]] | None: ...

class Ldv2Store:
    def __init__(
        self,
        uri: str,
        storage_options: dict[str, str] | None = None,
        allow_unsafe_local_fs: bool = False,
        cache_dir: str | None = None,
        cache_block_size: int | None = None,
        cache_max_bytes: int | None = None,
    ) -> None: ...
    def uri(self) -> str: ...
    def is_local(self) -> bool: ...
    def check_write_safety(self) -> None: ...
    def get(self, rel_path: str) -> tuple[bytes, str]: ...
    def get_immutable_cached(self, rel_path: str, cache_key: str) -> bytes: ...
    def get_immutable_cached_blake3(self, rel_path: str, cache_key: str, expected_blake3_hex: str) -> bytes: ...
    def open_chunk_reader_remote_verified(
        self,
        rel_path: str,
        cache_key: str,
        dek_map: dict[int, bytes] | None = None,
        require_encryption: bool = False,
        expected_uuid_hex: str | None = None,
        expected_footer_auth_hex: str | None = None,
    ) -> ChunkReaderV2: ...
    def read_chunk_columns_remote(
        self,
        rel_path: str,
        cache_key: str,
        chunk_bytes: int,
        col_flids: Sequence[int],
        fallback_names: Sequence[str],
        row_indices: Sequence[int] | None = None,
        dek_map: dict[int, bytes] | None = None,
        require_encryption: bool = False,
        dir_spans_json: str | None = None,
        footer_off: int = 0,
        footer_len: int = 0,
        expected_uuid_hex: str | None = None,
        expected_footer_auth_hex: str | None = None,
    ) -> tuple[list[dict[str, Any]], int, int]: ...
    def read_chunk_columns_zero_footer(
        self,
        rel_path: str,
        cache_key: str,
        chunk_meta_json: str,
        dir_spans_json: str,
        col_specs_json: str,
        row_indices: Sequence[int] | None = None,
        dek_map: dict[int, bytes] | None = None,
        require_encryption: bool = False,
        fast_py: bool = False,
    ) -> tuple[list[dict[str, Any]], int, int]: ...
    def get_range(self, rel_path: str, start: int, end: int) -> bytes: ...
    def get_ranges_planned(
        self,
        rel_path: str,
        ranges: Sequence[tuple[int, int]],
        chunk_bytes: int,
        coalesce_gap: int = 262144,
        max_merged_range: int = 16777216,
        collapse_threshold: float = 0.70,
        min_range_chunk_bytes: int = 0,
    ) -> tuple[list[bytes], bool, int]: ...
    def head(self, rel_path: str) -> str: ...
    def head_many(
        self,
        rel_paths: Sequence[str],
        concurrency: int = 32,
    ) -> str: ...
    def put(self, rel_path: str, data: bytes, no_cache: bool = False) -> str: ...
    def put_if_not_exists(self, rel_path: str, data: bytes, no_cache: bool = True) -> str: ...
    def put_if_match(
        self,
        rel_path: str,
        data: bytes,
        expected_etag: str | None = None,
        expected_version: str | None = None,
        no_cache: bool = True,
    ) -> str: ...
    def put_many(
        self,
        items: Sequence[tuple[str, bytes, bool]],
        concurrency: int = 32,
    ) -> int: ...
    def get_many(
        self,
        rel_paths: Sequence[str],
        concurrency: int = 32,
    ) -> list[bytes]: ...
    def delete(self, rel_path: str) -> None: ...
    def delete_many(
        self,
        rel_paths: Sequence[str],
        concurrency: int = 32,
    ) -> None: ...
    def write_and_put_chunk(
        self,
        rel_path: str,
        columns: list[dict[str, Any]],
        opts_json: str,
        dek: bytes | None = None,
        async_upload: bool = False,
    ) -> str: ...
    def sync_paths(self, rel_paths: Sequence[str]) -> None: ...
    def flush_uploads(self) -> None: ...
    def list_prefix(self, prefix: str) -> str: ...
    def server_time_unix_ms(self) -> int: ...
    def verify_cas_support(self) -> None: ...
    def cache_stats_json(self) -> str | None: ...
    def evict_cache(self, target_bytes: int | None = None) -> int: ...

class Ldv2Prefetcher:
    def __init__(
        self,
        store: Ldv2Store,
        max_inflight: int = 3,
        dek_map: dict[int, bytes] | None = None,
        require_encryption: bool = False,
    ) -> None: ...
    def schedule(self, key: int, rel_path: str, cache_key: str) -> bool: ...
    def take_reader(self, key: int) -> ChunkReaderV2 | None: ...
    def open_now(self, rel_path: str, cache_key: str) -> ChunkReaderV2: ...
    def cancel_all(self) -> None: ...

class Ldv2LdsvPage:
    has_weights: bool
    total_rows: int
    @staticmethod
    def decode(
        bytes: bytes,
        base_chunk_rows: dict[str, int] | None = None,
    ) -> Ldv2LdsvPage: ...
    def chunk_uuids(self) -> list[str]: ...
    def contains_chunk(self, uuid_hex: str) -> bool: ...
    def chunk_count(self, uuid_hex: str) -> int: ...
    def chunk_weight_sum(self, uuid_hex: str) -> float: ...
    def chunk_bitmap_rows_u32(self, uuid_hex: str) -> Ldv2OwnedBuffer | None: ...
    def chunk_view_rows_and_weights(self, uuid_hex: str) -> tuple[Ldv2OwnedBuffer, Ldv2OwnedBuffer | None] | None: ...
    def chunk_surviving_rows_u32(self, uuid_hex: str, num_rows: int) -> Ldv2OwnedBuffer | None: ...
    def select_surviving_indices(self, uuid_hex: str, num_rows: int, logical_indices: Any) -> Ldv2OwnedBuffer: ...

class RustSequencePacker:
    seq_len: int
    def __init__(
        self,
        seq_len: int,
        *,
        strategy: str = "wrap",
        pad_token_id: int = 0,
        eos_token_id: int | None = None,
        num_bins: int = 16,
        drop_remainder: bool = False,
        truncate_long: bool = False,
        homogeneity: str = "none",
    ) -> None: ...
    def active_tags(self) -> list[int]: ...
    def clear(self) -> None: ...
    def flush_lane(self, lane_id: int = 0, *, is_lane_end: bool = True) -> list[Any]: ...
    def from_state(self, state: Any, *, lane_id: int = 0) -> None: ...
    def push(self, tokens: Any, *, lane_id: int = 0, source_id: int = 0, tag: int = 0) -> list[Any]: ...
    def push_batch(
        self,
        tokens_concat: Any,
        doc_offsets: Any,
        *,
        source_ids: Any = None,
        lane_ids: Any = None,
        tags: Any = None,
        include_weights: bool = True,
    ) -> dict[str, Any]: ...
    def to_state(self, lane_id: int = 0) -> Any: ...

def version() -> str: ...
def rayon_num_threads() -> int: ...
def clear_chunk_cache() -> None: ...
def evict_chunk(path: str) -> None: ...
def read_tokens_batch(path: str, header_offset: int, block_bytes: int, rel_indices: Sequence[int]) -> bytearray: ...
def read_tokens_batch_into(
    path: str,
    header_offset: int,
    block_bytes: int,
    rel_indices: Sequence[int],
    dst_buf: Any,
    dst_row_offset: int = 0,
) -> int: ...
def read_pytree_items(
    path: str,
    item_indices: Sequence[int],
    field_specs: Sequence[str],
    sample_zstd: bool = False,
    expect_framed: bool = False,
    expected_num_items: int | None = None,
) -> list[_PytreeColumn] | None: ...
def read_pytree_batch_into(
    path: str,
    item_indices: Sequence[int],
    field_specs: Sequence[str],
    expected_dtypes: Sequence[int],
    expected_shapes: Sequence[Sequence[int]],
    row_bytes: Sequence[int],
    dst_buffers: Sequence[Any],
    start_row: int = 0,
    sample_zstd: bool = False,
    expect_framed: bool = False,
    expected_num_items: int | None = None,
) -> bool: ...
def feistel_permute(idx: int, n: int, seed: int) -> int: ...
def feistel_permute_inverse(val: int, n: int, seed: int) -> int: ...
def feistel_permute_batch(
    indices: Any, n: int, seed: int, out: Any = None, inverse: bool = False
) -> bytearray | None: ...
def feistel_permute_range(
    start: int, count: int, n: int, seed: int, out: Any = None, inverse: bool = False
) -> bytearray | None: ...
def read_tar_entries_parallel(tar_paths: Sequence[str]) -> list[tuple[str, bytes]]: ...
def write_chunks_from_files(
    file_paths: Sequence[str],
    output_dir: str,
    *,
    keys: Sequence[str] | None = None,
    chunk_bytes: int = 67108864,
    chunk_size: int | None = None,
    compression: str | None = None,
    compression_batch_size: int = 256,
    schema: str = "key_bytes",
    rank: int = 0,
) -> dict[str, Any]: ...
def write_chunks_from_tar(
    tar_paths: Sequence[str],
    output_dir: str,
    *,
    chunk_bytes: int = 67108864,
    chunk_size: int | None = None,
    compression: str | None = None,
    compression_batch_size: int = 256,
    schema: str = "key_bytes",
    rank: int = 0,
) -> dict[str, Any]: ...
def ldv2_write_chunk(
    columns: list[dict[str, Any]],
    options_json: str,
    dek: bytes | None = None,
) -> tuple[bytes, str]: ...
def ldv2_write_chunk_file(
    path: str,
    columns: list[dict[str, Any]],
    options_json: str,
    dek: bytes | None = None,
) -> str: ...
def ldv2_find_non_jpeg_indices(paths: Sequence[str], max_concurrency: int = 64) -> list[int]: ...
def ldv2_ingest_image_files(
    paths: Sequence[str],
    labels: Sequence[int],
    repo_root: str,
    target_shard_bytes: int = 67108864,
    max_concurrency: int = 48,
    key_id: int | None = None,
    dek: bytes | None = None,
    enable_stripe_crcs: bool = True,
    overrides: dict[int, bytes] | None = None,
    sync_files: bool = False,
) -> str: ...
def ldv2_encode_ldsm(
    snapshot_json: str,
    auth_key_id: int | None = None,
    auth_dek: bytes | None = None,
) -> bytes: ...
def ldv2_decode_ldsm(
    bytes: bytes,
    dek_map: dict[int, bytes] | None = None,
    require_encryption: bool = False,
) -> str: ...
def ldv2_encode_base_dir_page(entries_json: str, omit_spans: bool = False) -> tuple[bytes, str]: ...
def ldv2_encode_sidecar_dir_page(slots_json: str, omit_spans: bool = False) -> tuple[bytes, str]: ...
def ldv2_decode_dir_page(bytes: bytes) -> tuple[str, str]: ...
def ldv2_encode_ldsv_page(chunks_json: str, has_weights: bool, weights_codec: int = 0) -> tuple[bytes, str]: ...
def ldv2_decode_ldsv_page(bytes: bytes, base_chunk_rows: dict[str, int] | None = None) -> str: ...
def ldv2_plan_ranges(
    ranges: Sequence[tuple[int, int]],
    chunk_bytes: int,
    coalesce_gap: int = 262144,
    max_merged_range: int = 16777216,
    collapse_threshold: float = 0.70,
    min_range_chunk_bytes: int = 0,
) -> tuple[list[tuple[int, int]], bool, float]: ...
def ldv2_compute_chunks_per_page(chunk_entry_bytes: int) -> int: ...
def ldv2_blake3_256_hex(bytes: bytes) -> str: ...
def ldv2_crc32c(data: bytes) -> int: ...
def ldv2_zone_map_can_prune(
    physical_type_id: int,
    zm_flags: int,
    min_bytes: bytes,
    max_bytes: bytes,
    op: str,
    value: int | float | None,
    negated: bool,
) -> bool: ...
def ldv2_read_column_with_sparse_overlay(
    base_reader: ChunkReaderV2,
    base_col_id: int,
    sparse_reader: ChunkReaderV2,
    sparse_col_id: int,
    row_indices: Any | None = None,
    fast_py: bool = True,
) -> dict[str, Any]: ...
def ldv2_crud_overlay_update(
    store: Ldv2Store,
    plan_json: str,
    dek_map: dict[int, bytes] | None = None,
    require_encryption: bool = False,
) -> str: ...
def ldv2_crud_delete_dv(
    store: Ldv2Store,
    plan_json: str,
    dek_map: dict[int, bytes] | None = None,
    require_encryption: bool = False,
) -> str: ...
def ldv2_crud_transform_chunks(
    store: Ldv2Store,
    plan_json: str,
    dek_map: dict[int, bytes] | None = None,
    require_encryption: bool = False,
) -> str: ...
def ldv2_crud_find_keys(
    store: Ldv2Store,
    plan_json: str,
    dek_map: dict[int, bytes] | None = None,
    require_encryption: bool = False,
) -> str: ...
def ldv2_crud_compact(
    store: Ldv2Store,
    plan_json: str,
    dek_map: dict[int, bytes] | None = None,
    require_encryption: bool = False,
) -> str: ...
def nested_dumps(obj: Any) -> bytes: ...
def nested_loads(data: Any) -> Any: ...
def nested_dumps_batch(items: list[Any]) -> list[bytes]: ...
def nested_loads_batch(items: list[Any]) -> list[Any]: ...
def jpeg_has_exif_app1(data: Any) -> bool: ...
def jpeg_exif_orientation(data: Any) -> int: ...
def estimate_jpeg_quality(data: Any) -> int | None: ...
def decode_jpeg_chw(data: Any) -> tuple[bytearray, int, int]: ...
def decode_jpeg_hwc(data: Any) -> tuple[bytearray, int, int]: ...
def decode_jpeg_array_chw(data: Any) -> list[tuple[bytearray, int, int]]: ...
def decode_jpeg_batch_chw(items: list[Any]) -> list[tuple[bytearray, int, int]]: ...
def graph_pack_v3(fields: Sequence[tuple[str, int, Any]]) -> bytes: ...
def graph_unpack(data: Any) -> list[tuple[str, int, bytes]]: ...
def parse_tensor_header(data: Any) -> tuple[int, list[int], int]: ...
def pack_tensor_header(dtype_idx: int, shape: Sequence[int], payload: Any) -> bytes: ...
def parse_numpy_header(data: Any) -> tuple[int, list[int], int]: ...
def pack_numpy_header(dtype_idx: int, shape: Sequence[int], payload: Any) -> bytes: ...
