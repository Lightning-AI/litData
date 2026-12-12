# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Independent pure-Python Contract 1 & Contract 2 wire conformance verifier + golden fixtures.

Deliberately avoids `_litdata_rs` on the decoding path so any divergence between the Rust writer
and the normative binary wire specification (RFC 0001 / Contract 1 Rev 10 / Contract 2 Rev 10) is
caught independently!
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from litdata._rust import get_rust_module

rs = get_rust_module()
if rs is None:
    if os.environ.get("LITDATA_USE_RUST", "").strip().lower() in ("0", "false", "no", "off"):
        pytest.skip(
            "LDV2 conformance tests skipped because LITDATA_USE_RUST explicitly disables litdata._litdata_rs",
            allow_module_level=True,
        )
    raise RuntimeError(
        "litdata._litdata_rs extension is not available; LDV2 conformance tests require the compiled Rust extension "
        "(set LITDATA_USE_RUST=0 to explicitly skip LDV2 conformance tests)."
    )

GOLDEN_DIR = Path(__file__).parent / "golden"

# Contract 1 Rev 10 wire struct formats (normative little-endian #[repr(C)])
CHUNK_MAGIC = b"LDV2"
TRAILER_MAGIC = b"2VDL"
FORMAT_VERSION_U16 = 0x0100  # ((major=1 << 8) | minor=0)
FILE_HEADER_FMT = "<4sHHHHI16sII20sI"  # 64 bytes
FILE_TRAILER_FMT = "<III4s"  # 16 bytes

# Contract 2 Rev 10 wire struct formats
LDSM_MAGIC = b"LDSM"
LDPG_MAGIC = b"LDPG"
LDSM_HEADER_FMT = "<4sHHHHI III 16s 16s I".replace(" ", "")  # 64 bytes
LDPG_HEADER_FMT = "<4sHHHHI QQQQ 12s I".replace(" ", "")  # 64 bytes


def _crc32c(data: bytes) -> int:
    """Pure-Python Castagnoli CRC-32C (no Rust dependency) for independent wire verification."""
    poly = 0x82F63B78
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF


def _hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    """Pure-Python RFC 5869 HKDF-SHA256."""
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    out = bytearray()
    t = b""
    counter = 1
    while len(out) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        out.extend(t)
        counter += 1
    return bytes(out[:length])


def parse_ld2_independently(raw: bytes, *, dek: bytes | None = None) -> dict[str, Any]:
    """Independently parses and validates a Contract 1 Rev 10 `.ld2` / `.col.ld2` file in pure Python."""
    assert struct.calcsize(FILE_HEADER_FMT) == 64
    assert struct.calcsize(FILE_TRAILER_FMT) == 16
    assert len(raw) >= 80, f"file too short: {len(raw)}"

    (
        magic,
        ver_maj,
        ver_min,
        min_reader_ver,
        flags,
        key_id,
        chunk_uuid,
        num_rows,
        file_kind,
        reserved,
        header_crc,
    ) = struct.unpack_from(FILE_HEADER_FMT, raw, 0)
    assert magic == CHUNK_MAGIC, f"bad header magic {magic!r}"
    assert ver_maj == 1
    assert ver_min == 0
    assert min_reader_ver == FORMAT_VERSION_U16
    assert reserved == b"\x00" * 20
    assert _crc32c(raw[0:60]) == header_crc, "FileHeader CRC32C mismatch!"

    footer_len, footer_crc, trailer_flags, t_magic = struct.unpack_from(FILE_TRAILER_FMT, raw, len(raw) - 16)
    assert t_magic == TRAILER_MAGIC, f"bad trailer magic {t_magic!r}"
    has_auth_tag = (trailer_flags & 1) != 0
    auth_len = 32 if has_auth_tag else 0
    footer_off = len(raw) - 16 - auth_len - footer_len
    assert footer_off >= 64
    assert footer_off % 64 == 0, f"footer_off {footer_off} not 64B aligned"

    footer_bytes = raw[footer_off : footer_off + footer_len]
    assert _crc32c(footer_bytes) == footer_crc, "Footer CRC32C mismatch!"

    if has_auth_tag:
        assert dek is not None, "authenticated/encrypted chunk requires DEK"
        auth_tag = raw[footer_off + footer_len : footer_off + footer_len + 32]
        # Contract 1 §4.2: HKDF-SHA256(ikm=DEK, salt=chunk_uuid, info=b"ldv2-keys-v1", L=76) -> [44..76]
        okm = _hkdf_sha256(dek, chunk_uuid, b"ldv2-keys-v1", 76)
        k_mac = okm[44:76]
        mac = hmac.new(k_mac, digestmod=hashlib.sha256)
        mac.update(raw[0:60])
        mac.update(footer_bytes)
        mac.update(struct.pack("<II", footer_len, trailer_flags))
        assert hmac.compare_digest(mac.digest(), auth_tag), "FooterAuthTag HMAC-SHA256 mismatch!"

    # Parse FooterHeader (16 bytes): u32 tlv_count, u16 footer_version, u16 reserved, u64 schema_fingerprint
    tlv_count, footer_ver, res0, schema_fp = struct.unpack_from("<IHHQ", footer_bytes, 0)
    assert footer_ver == 1
    assert res0 == 0

    pos = 16
    tlvs: dict[int, bytes] = {}
    last_tag = -1
    for _ in range(tlv_count):
        tag, tflags, length = struct.unpack_from("<HHI", footer_bytes, pos)
        assert tag > last_tag, "Footer TLV tags must be strictly ascending"
        last_tag = tag
        pos += 8
        payload = footer_bytes[pos : pos + length]
        pos += length
        pad = (8 - (length % 8)) % 8
        assert footer_bytes[pos : pos + pad] == b"\x00" * pad, "non-zero TLV padding!"
        pos += pad
        tlvs[tag] = payload
    assert pos == len(footer_bytes), "trailing bytes after final TLV"

    # Verify STRING_TABLE (0x0001) and COLUMN_DESCRIPTORS (0x0004) exist
    assert 0x0001 in tlvs
    assert 0x0004 in tlvs
    return {
        "file_size": len(raw),
        "file_kind": file_kind,
        "chunk_uuid_hex": chunk_uuid.hex(),
        "num_rows": num_rows,
        "schema_fp": schema_fp,
        "key_id": key_id,
        "has_auth_tag": has_auth_tag,
        "footer_off": footer_off,
        "footer_len": footer_len,
        "string_table": tlvs[0x0001],
        "tlv_tags": sorted(tlvs.keys()),
    }


def parse_ldsm_independently(raw: bytes, *, dek: bytes | None = None) -> dict[str, Any]:
    """Independently parses a Contract 2 Rev 10 `LDSM` snapshot root in pure Python."""
    assert struct.calcsize(LDSM_HEADER_FMT) == 64
    (
        magic,
        ver_maj,
        ver_min,
        min_reader_ver,
        flags,
        key_id,
        tlv_count,
        payload_len,
        payload_crc,
        tx_id,
        reserved,
        header_crc,
    ) = struct.unpack_from(LDSM_HEADER_FMT, raw, 0)
    assert magic == LDSM_MAGIC
    assert ver_maj == 1
    assert ver_min == 0
    assert min_reader_ver == FORMAT_VERSION_U16
    assert reserved == b"\x00" * 16
    assert _crc32c(raw[0:60]) == header_crc, "LdsmHeader CRC32C mismatch!"

    has_auth = (flags & 1) != 0
    expected_len = 64 + payload_len + (32 if has_auth else 0)
    assert len(raw) == expected_len, f"LDSM len {len(raw)} != expected {expected_len}"
    payload = raw[64 : 64 + payload_len]
    assert _crc32c(payload) == payload_crc, "LDSM payload CRC32C mismatch!"

    if has_auth:
        assert dek is not None
        stored_tag = raw[64 + payload_len :]
        mac_key = _hkdf_sha256(dek, tx_id, b"ldv2-ldsm-mac-v1", 32)
        mac = hmac.new(mac_key, raw[0:60] + payload, hashlib.sha256).digest()
        assert hmac.compare_digest(mac, stored_tag), "LDSMAuthTag HMAC-SHA256 mismatch!"

    pos = 0
    tags = []
    last_tag = -1
    for _ in range(tlv_count):
        tag, tflags, tlen = struct.unpack_from("<HHI", payload, pos)
        assert tag > last_tag, "LDSM TLV tags must be strictly ascending"
        last_tag = tag
        pos += 8
        pos += tlen
        pad = (8 - (tlen % 8)) % 8
        assert payload[pos : pos + pad] == b"\x00" * pad
        pos += pad
        tags.append(tag)
    assert pos == payload_len
    return {"tx_id_hex": tx_id.hex(), "has_auth": has_auth, "tlv_tags": tags}


def parse_ldpg_independently(raw: bytes) -> dict[str, Any]:
    """Independently parses a Contract 2 Rev 10 `LDPG` directory page in pure Python."""
    assert struct.calcsize(LDPG_HEADER_FMT) == 64
    (
        magic,
        ver_maj,
        ver_min,
        min_reader_ver,
        flags,
        chunk_count,
        total_rows,
        entry_offsets_off,
        entries_off,
        trailing_tlv_off,
        reserved1,
        header_crc,
    ) = struct.unpack_from(LDPG_HEADER_FMT, raw, 0)
    assert magic == LDPG_MAGIC
    assert ver_maj == 1
    assert ver_min == 0
    assert min_reader_ver == FORMAT_VERSION_U16
    assert reserved1 == b"\x00" * 12
    assert _crc32c(raw[0:60]) == header_crc, "DirPageHeader CRC32C mismatch!"
    assert entry_offsets_off == 64
    assert entries_off >= entry_offsets_off + 4 * (chunk_count + 1)
    # Verify trailing 4-byte page CRC32C
    assert len(raw) >= entries_off + 4
    stored_page_crc = struct.unpack_from("<I", raw, len(raw) - 4)[0]
    assert _crc32c(raw[:-4]) == stored_page_crc, "LDPG trailing page_crc32c mismatch!"
    return {
        "is_sidecar": (flags & 1) != 0,
        "omits_spans": (flags & 2) != 0,
        "chunk_count": chunk_count,
        "total_rows": total_rows,
        "trailing_tlv_off": trailing_tlv_off,
        "byte_len": len(raw),
    }


# =============================================================================
# Conformance & Golden Fixture Tests
# =============================================================================


def test_contract1_exact_1008b_worked_example_and_golden() -> None:
    """Validates Contract 1 Rev 10 §5 exact 1008-byte worked example independently in pure Python AND golden file."""
    cols = [
        {
            "column_id": 0,
            "name": "label",
            "kind": "scalar",
            "logical_type_id": 4,  # I32
            "data": struct.pack("<3i", 10, 20, 30),
            "codec_id": 0,
            "codec_param": 0,
        },
        {
            "column_id": 1,
            "name": "score",
            "kind": "scalar",
            "logical_type_id": 12,  # F32
            "data": struct.pack("<3f", 0.5, 1.5, 2.5),
            "codec_id": 0,
            "codec_param": 0,
        },
        {
            "column_id": 2,
            "name": "caption",
            "kind": "varlen",
            "is_utf8": True,
            "offsets": [0, 3, 3, 3],
            "data": b"cat",
            "validity": bytes([0x05]),  # bits 0 & 2 valid; row 1 NULL
            "codec_id": 0,
            "codec_param": 0,
        },
    ]
    opts = json.dumps({"num_rows": 3, "chunk_uuid_hex": "42" * 16, "enable_stripe_crcs": False})
    chunk_bytes, dir_json = rs.ldv2_write_chunk(cols, opts, None)
    assert len(chunk_bytes) == 1008, f"Expected exact 1008-byte Contract 1 Rev 10 §5 file, got {len(chunk_bytes)}"

    # Check against checked-in golden fixture
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    golden_1008 = GOLDEN_DIR / "contract1_worked_1008b.ld2"
    if os.environ.get("LITDATA_UPDATE_GOLDENS") == "1":
        golden_1008.write_bytes(chunk_bytes)
    assert golden_1008.exists(), (
        f"Missing golden fixture {golden_1008}. Run with LITDATA_UPDATE_GOLDENS=1 to regenerate."
    )
    assert golden_1008.read_bytes() == chunk_bytes, "Golden 1008-byte .ld2 fixture diverged!"

    # Independent pure-Python verification!
    parsed = parse_ld2_independently(chunk_bytes)
    assert parsed["file_size"] == 1008
    assert parsed["num_rows"] == 3
    assert parsed["chunk_uuid_hex"] == "42" * 16
    assert parsed["footer_off"] == 320
    assert parsed["footer_len"] == 672
    assert not parsed["has_auth_tag"]
    assert parsed["string_table"] == b"labelscorecaption"

    de = json.loads(dir_json)
    assert de["num_rows"] == 3
    assert de["chunk_bytes"] == 1008


def test_contract1_encrypted_chunk_independent_hmac_and_golden() -> None:
    """Verifies Contract 1 Rev 10 §4.2 HKDF-SHA256 + FooterAuthTag independently in pure Python."""
    dek = bytes(range(32))
    cols = [
        {
            "column_id": 0,
            "name": "secret_id",
            "kind": "scalar",
            "logical_type_id": 5,  # I64
            "data": struct.pack("<3q", 101, 202, 303),
            "codec_id": 2,  # LZ4
            "codec_param": 0,
        }
    ]
    opts = json.dumps({"num_rows": 3, "chunk_uuid_hex": "22" * 16, "key_id": 7})
    chunk_bytes, _ = rs.ldv2_write_chunk(cols, opts, dek)

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    golden_enc = GOLDEN_DIR / "contract1_encrypted_k7.ld2"
    if os.environ.get("LITDATA_UPDATE_GOLDENS") == "1":
        golden_enc.write_bytes(chunk_bytes)
    assert golden_enc.exists(), f"Missing golden fixture {golden_enc}. Run with LITDATA_UPDATE_GOLDENS=1 to regenerate."
    assert golden_enc.read_bytes() == chunk_bytes

    # Pure-Python HKDF + HMAC-SHA256 verification of FooterAuthTag!
    parsed = parse_ld2_independently(chunk_bytes, dek=dek)
    assert parsed["has_auth_tag"] is True
    assert parsed["key_id"] == 7
    assert parsed["num_rows"] == 3

    # Wrong DEK fails BOTH pure-Python & Rust reader
    wrong_dek = bytes([x ^ 0xFF for x in dek])
    with pytest.raises(AssertionError, match="FooterAuthTag"):
        parse_ld2_independently(chunk_bytes, dek=wrong_dek)
    with pytest.raises(ValueError, match="FooterAuthTag|crypto|authentication"):
        rs.ChunkReaderV2.from_bytes(chunk_bytes, {7: wrong_dek})

    # Flipping 1 byte in header fails FooterAuthTag / Header CRC BEFORE parsing!
    tampered = bytearray(chunk_bytes)
    tampered[20] ^= 0x01
    with pytest.raises(ValueError, match="CRC|FooterAuthTag|invalid|corrupt|crypto"):
        rs.ChunkReaderV2.from_bytes(bytes(tampered), {7: dek})


def test_contract1_malformed_and_dos_rejection() -> None:
    """Verifies anti-DoS bounds and corruption rejection on malformed `.ld2` inputs."""
    with pytest.raises(ValueError, match="InvalidFormat|too small"):
        rs.ChunkReaderV2.from_bytes(b"LDV2" + b"\x00" * 10, None)
    with pytest.raises(ValueError, match="InvalidFormat|magic"):
        rs.ChunkReaderV2.from_bytes(b"NOPE" + b"\x00" * 120, None)

    valid = (GOLDEN_DIR / "contract1_worked_1008b.ld2").read_bytes()

    # Flip a byte inside footer -> CRC32C failure
    bad_crc = bytearray(valid)
    bad_crc[-40] ^= 0x80
    with pytest.raises(ValueError, match="Corruption|CRC"):
        rs.ChunkReaderV2.from_bytes(bytes(bad_crc), None)

    # Corrupt trailer magic
    bad_tmagic = bytearray(valid)
    bad_tmagic[-1] ^= 0x01
    with pytest.raises(ValueError, match="InvalidFormat|trailer|magic"):
        rs.ChunkReaderV2.from_bytes(bytes(bad_tmagic), None)

    # Corrupt footer_len so footer_off is unaligned / out of bounds
    bad_len = bytearray(valid)
    struct.pack_into("<I", bad_len, len(bad_len) - 16, 673)
    with pytest.raises(ValueError, match="InvalidFormat|Corruption|footer|CRC"):
        rs.ChunkReaderV2.from_bytes(bytes(bad_len), None)


def test_contract2_ldsm_and_ldpg_independent_verification() -> None:
    """Independently parses Rust-encoded Rev 10 `LDSM` (plain + authenticated) and `LDPG` pages."""
    dek = bytes(reversed(range(32)))
    root_doc = {
        "tx_id": [0x33] * 16,
        "meta": {
            "snapshot_id": "v00000001-" + "33" * 16,
            "seq": 1,
            "parent_snapshot_ids": [],
            "rollback_of_snapshot_id": None,
            "created_at_unix_ms": 1700000000000,
            "total_rows": 3,
            "total_chunks": 1,
            "total_base_bytes": 1008,
            "next_column_id": 1,
        },
        "schema": {
            "columns": [
                {
                    "logical_column_id": 0,
                    "column_uuid": [0x44] * 16,
                    "name": "label",
                    "logical_type_id": 4,
                    "elem_dtype_id": 0,
                    "flags": 0,
                    "list_depth": 0,
                    "shape": [],
                    "default_value_bytes": [],
                }
            ],
            "group_layouts_json": "{}",
            "pytree_spec_json": "{}",
        },
        "resolution": [
            {
                "logical_column_id": 0,
                "layer_id": 0,
                "file_local_column_id": 0,
                "flags": 0,
                "fallback_layer_id": 0,
                "fallback_file_local_column_id": 0,
            }
        ],
        "base_pages": {
            "page_row_prefix": [0, 3],
            "page_chunk_prefix": [0, 1],
            "page_hashes": [[0xAA] * 32],
        },
        "sidecar_layers": [],
        "selection_views": [],
        "storage_namespaces": [],
        "commit_meta": {"message": "golden ldsm", "author": "conformance-bot", "metadata": [["suite", "conformance"]]},
    }

    # Unencrypted LDSM
    raw_plain = rs.ldv2_encode_ldsm(json.dumps(root_doc), None, None)
    parsed_plain = parse_ldsm_independently(raw_plain)
    assert parsed_plain["tx_id_hex"] == "33" * 16
    assert parsed_plain["has_auth"] is False
    assert parsed_plain["tlv_tags"][:4] == [1, 2, 3, 4]

    # Authenticated LDSM (independent pure-Python HKDF + HMAC-SHA256!)
    raw_auth = rs.ldv2_encode_ldsm(json.dumps(root_doc), 9, dek)
    parsed_auth = parse_ldsm_independently(raw_auth, dek=dek)
    assert parsed_auth["has_auth"] is True
    assert parsed_auth["tx_id_hex"] == "33" * 16

    # Encode a base LDPG page and verify independently (Rev 10 BLAKE3-256 = 64 hex chars)
    _, dir_json = rs.ldv2_write_chunk(
        [
            {
                "column_id": 0,
                "name": "x",
                "kind": "scalar",
                "logical_type_id": 4,
                "data": struct.pack("<4i", 1, 2, 3, 4),
                "codec_id": 0,
                "codec_param": 0,
            }
        ],
        json.dumps({"num_rows": 4, "chunk_uuid_hex": "55" * 16}),
        None,
    )
    page_bytes, page_hash_hex = rs.ldv2_encode_base_dir_page(json.dumps([json.loads(dir_json)]))
    parsed_pg = parse_ldpg_independently(page_bytes)
    assert parsed_pg["is_sidecar"] is False
    assert parsed_pg["omits_spans"] is False
    assert parsed_pg["chunk_count"] == 1
    assert parsed_pg["total_rows"] == 4
    assert parsed_pg["trailing_tlv_off"] == 0
    assert len(page_hash_hex) == 64
