//! Comprehensive Rust unit & conformance tests for LDV2 Contracts 1, 2, and 3 (Rev 9).

use std::collections::HashMap;

use roaring::RoaringBitmap;

use crate::ldv2::codecs::{
    bitpack_decode, bitpack_encode, choose_bitpack_param, zone_map_can_prune, BitpackParam,
    SimpleZoneOp, ZoneMapStats, ZonePredicate,
};
use crate::ldv2::crypto::KeyRing;
use crate::ldv2::format::*;
use crate::ldv2::manifest::*;
use crate::ldv2::planner::*;
use crate::ldv2::reader::{ChunkReaderV2, DecodedValues};
use crate::ldv2::writer::*;

fn i32s_to_bytes(vals: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn varlen_from_slices(items: &[&[u8]], is_utf8: bool) -> ColumnPayload {
    let mut offsets = Vec::with_capacity(items.len() + 1);
    let mut data = Vec::new();
    offsets.push(0u64);
    for s in items {
        data.extend_from_slice(s);
        offsets.push(data.len() as u64);
    }
    ColumnPayload::VarLen {
        is_utf8,
        offsets,
        data,
    }
}

#[test]
fn test_exact_896_byte_worked_example_contract1_sec5() {
    let cols = vec![
        ColumnInput::scalar(0, "label", TYPE_I32, i32s_to_bytes(&[10, 20, 30])),
        ColumnInput::scalar(1, "score", TYPE_F32, f32s_to_bytes(&[0.5, 1.5, 2.5])),
        ColumnInput {
            column_id: 2,
            name: "caption".into(),
            payload: varlen_from_slices(&[b"cat", b"", b""], true),
            validity: Some(vec![0x05]), // bits 0 and 2 valid; row 1 NULL
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
        },
    ];

    let opts = ChunkWriteOptions {
        chunk_uuid: Some([0x42; 16]),
        enable_stripe_crcs: false,
        ..Default::default()
    };
    let written = write_chunk_to_vec(3, cols, &opts).expect("write worked example");

    // Exact byte-for-byte Contract 1 §5 verification!
    assert_eq!(written.bytes.len(), 896, "exact 896B worked example size");
    assert_eq!(written.footer_off, 320);
    assert_eq!(written.footer_len, 560);
    assert_eq!(&written.bytes[0..4], b"LDV2");
    assert_eq!(&written.bytes[892..896], b"2VDL");

    assert_eq!(written.groups.len(), 1);
    let g0 = &written.groups[0];
    assert_eq!(g0.region_off, 64);
    assert_eq!(g0.region_len, 24);
    assert_eq!(g0.row_stride, 8);
    assert_eq!(g0.member_count, 2);

    let caption = &written.columns[2];
    assert_eq!(caption.region_off, 128);
    assert_eq!(caption.validity_off, 128);
    assert_eq!(caption.validity_len, 1);
    assert_eq!(written.bytes[128], 0x05);
    assert_eq!(caption.offsets_off, 192);
    assert_eq!(caption.offsets_len, 32);
    assert_eq!(caption.data_off, 256);
    assert_eq!(caption.data_len, 3);
    assert_eq!(caption.region_len, 131);
    assert_eq!(&written.bytes[256..259], b"cat");

    // Verify STRING_TABLE bytes at 336..368 (8B hdr + 17B "labelscorecaption" + 7B zero pad)
    assert_eq!(&written.bytes[344..361], b"labelscorecaption");
    assert_eq!(&written.bytes[361..368], &[0u8; 7]);

    // Roundtrip via ChunkReaderV2 + verify(deep=true)
    let reader = ChunkReaderV2::open_bytes(written.bytes.clone(), None).expect("open 896B chunk");
    reader.verify(true).expect("deep verify 896B chunk");
    assert_eq!(reader.header.num_rows, 3);

    let label = reader.read_column("label").unwrap();
    assert!(label.validity.is_none());
    match label.values {
        DecodedValues::Fixed { data, .. } => assert_eq!(data, i32s_to_bytes(&[10, 20, 30])),
        _ => panic!("wrong variant"),
    }

    let cap = reader.read_column("caption").unwrap();
    assert_eq!(cap.validity, Some(vec![1, 0, 1]));
    match cap.values {
        DecodedValues::VarLen { offsets, data, .. } => {
            assert_eq!(offsets, vec![0, 3, 3, 3]);
            assert_eq!(data, b"cat");
        }
        _ => panic!("wrong variant"),
    }

    // Targeted random take
    let taken = reader.take_column_rows("caption", &[2, 0, 1]).unwrap();
    assert_eq!(taken.validity, Some(vec![1, 1, 0]));
    match taken.values {
        DecodedValues::VarLen { offsets, data, .. } => {
            assert_eq!(offsets, vec![0, 0, 3, 3]);
            assert_eq!(data, b"cat");
        }
        _ => panic!("wrong variant"),
    }
}

#[test]
fn test_all_types_codecs_and_zero_row_plain_and_encrypted() {
    let mut dek = [0u8; 32];
    for (i, b) in dek.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(7).wrapping_add(13);
    }
    let mut kr = KeyRing::new();
    kr.insert(7, dek).unwrap();

    // 1. num_rows == 0 (plaintext AND encrypted!)
    for encrypted in [false, true] {
        let cols = vec![
            ColumnInput::scalar(0, "x", TYPE_I32, Vec::new()),
            ColumnInput {
                column_id: 1,
                name: "s".into(),
                payload: ColumnPayload::VarLen {
                    is_utf8: true,
                    offsets: vec![0],
                    data: Vec::new(),
                },
                validity: Some(Vec::new()),
                codec_id: CODEC_ZSTD,
                codec_param: 3,
                force_standalone: true,
                explicit_group_id: None,
            },
        ];
        let mut opts = ChunkWriteOptions::default();
        if encrypted {
            opts.encryption = Some((7, dek));
        }
        let w = write_chunk_to_vec(0, cols, &opts).expect("0-row chunk write");
        let r = ChunkReaderV2::open_bytes(w.bytes, if encrypted { Some(&kr) } else { None })
            .expect("0-row chunk open");
        r.verify(true).expect("0-row deep verify");
        assert_eq!(r.header.num_rows, 0);
        let s = r.read_column("s").unwrap();
        assert_eq!(s.num_rows, 0);
        assert_eq!(s.validity, Some(Vec::new()));
    }

    // 2. All-empty VARLEN rows (num_rows > 0, data_len == 0) + LZ4/ZSTD + BITPACK + AES-256-GCM
    let nrows = 37usize; // intentionally not a multiple of 8!
    let mut bp_vals = Vec::with_capacity(nrows * 4);
    for i in 0..nrows {
        let v: i32 = if i % 2 == 0 {
            -(i as i32) * 3
        } else {
            (i as i32) * 5
        };
        bp_vals.extend_from_slice(&v.to_le_bytes());
    }
    let bp_param = choose_bitpack_param(TYPE_I32, &bp_vals)
        .unwrap()
        .expect("bitpackable");

    // Validity bitmap for 37 rows (5 bytes)
    let mut bp_val_bmp = vec![0u8; bitmap_bytes(nrows as u32)];
    for i in 0..nrows {
        if i % 7 != 0 {
            bp_val_bmp[i >> 3] |= 1 << (i & 7);
        }
    }

    // FixedTensor FP8_E4M3FN [2, 3]
    let fp8_data: Vec<u8> = (0..(nrows * 6)).map(|i| (i & 0x7E) as u8).collect();

    // VarTensor: shape_dims = [0, 2], elem_dtype = F16
    let mut vt_offsets = vec![0u64];
    let mut vt_shapes = Vec::new();
    let mut vt_data = Vec::new();
    for i in 0..nrows {
        let h = ((i % 4) + 1) as u32;
        let w = 2u32;
        vt_shapes.push(h);
        vt_shapes.push(w);
        let elems = (h * w) as u64;
        vt_offsets.push(*vt_offsets.last().unwrap() + elems);
        vt_data.extend(vec![i as u8; (elems * 2) as usize]);
    }

    // TemporalArray: clips of variable frame counts
    let mut clip_offs = vec![0u64];
    let mut frame_offs = vec![0u64];
    let mut temp_data = Vec::new();
    for i in 0..nrows {
        let frames = (i % 3) + 1;
        clip_offs.push(*clip_offs.last().unwrap() + frames as u64);
        for f in 0..frames {
            let payload = format!("clip{i}_f{f}").into_bytes();
            temp_data.extend_from_slice(&payload);
            frame_offs.push(temp_data.len() as u64);
        }
    }

    // ListVarLen: list<i32>, depth 1
    let mut list_offs = vec![0u64];
    let mut list_data = Vec::new();
    for i in 0..nrows {
        let n = (i % 5) as i32;
        for k in 0..n {
            list_data.extend_from_slice(&k.to_le_bytes());
        }
        list_offs.push(*list_offs.last().unwrap() + n as u64);
    }

    let tables = BlobRefTables {
        ns_table: vec![(0, "s3://bucket/prefix/".into())],
        uri_table: vec![(0, "vid0.mp4".into()), (0, "vid1.mp4".into())],
        version_id_table: vec![],
        init_segment_table: vec![InitSegmentEntry {
            uri_id: 0,
            version_id_idx: 0,
            etag_hint64: compute_etag_hint64("\"abc123\""),
            ftyp_off: 0,
            ftyp_len: 32,
            moov_off: 32,
            moov_len: 512,
            extradata: vec![0x01, 0x02, 0x03],
        }],
    };
    let blob_rows: Vec<BlobRefRow> = (0..nrows)
        .map(|i| BlobRefRow {
            uri_id: (i % 2) as u32,
            version_id_idx: 0,
            byte_off: (i as u64) * 4096,
            byte_len: 1024,
            etag_hint64: compute_etag_hint64("\"abc123\""),
        })
        .collect();
    let vid_rows: Vec<VideoSegmentRow> = blob_rows
        .iter()
        .enumerate()
        .map(|(i, b)| VideoSegmentRow {
            uri_id: b.uri_id,
            init_segment_id: 0,
            media_byte_off: b.byte_off,
            media_byte_len: b.byte_len as u32,
            flags: 0,
            reserved16: 0,
            decode_start_dts_us: (i as i64) * 1_000_000,
            requested_pts_start_us: (i as i64) * 1_000_000,
            requested_pts_end_us: ((i as i64) + 1) * 1_000_000,
            codec_fourcc: *b"avc1",
            reserved32: 0,
        })
        .collect();

    for encrypted in [false, true] {
        let cols = vec![
            ColumnInput::scalar(
                0,
                "id",
                TYPE_I32,
                i32s_to_bytes(&(0..nrows as i32).collect::<Vec<_>>()),
            ),
            ColumnInput::scalar(1, "bp_signed", TYPE_I32, bp_vals.clone())
                .with_validity(bp_val_bmp.clone())
                .with_codec(CODEC_BITPACK, bp_param.to_wire())
                .standalone(),
            ColumnInput {
                column_id: 2,
                name: "empty_strings".into(),
                payload: ColumnPayload::VarLen {
                    is_utf8: true,
                    offsets: vec![0u64; nrows + 1],
                    data: Vec::new(),
                },
                validity: None,
                codec_id: CODEC_LZ4,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
            },
            ColumnInput {
                column_id: 3,
                name: "fp8_tensor".into(),
                payload: ColumnPayload::FixedTensor {
                    elem_dtype_id: TYPE_FP8_E4M3FN,
                    shape: vec![2, 3],
                    data: fp8_data.clone(),
                },
                validity: None,
                codec_id: CODEC_ZSTD,
                codec_param: 1,
                force_standalone: true,
                explicit_group_id: None,
            },
            ColumnInput {
                column_id: 4,
                name: "vt".into(),
                payload: ColumnPayload::VarTensor {
                    elem_dtype_id: TYPE_F16,
                    shape_dims: vec![0, 2],
                    row_offsets: vt_offsets.clone(),
                    row_shapes: vt_shapes.clone(),
                    data: vt_data.clone(),
                },
                validity: None,
                codec_id: CODEC_LZ4,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
            },
            ColumnInput {
                column_id: 5,
                name: "temp".into(),
                payload: ColumnPayload::TemporalArray {
                    clip_offsets: clip_offs.clone(),
                    frame_offsets: frame_offs.clone(),
                    data: temp_data.clone(),
                },
                validity: None,
                codec_id: CODEC_NONE,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
            },
            ColumnInput {
                column_id: 6,
                name: "toks".into(),
                payload: ColumnPayload::ListVarLen {
                    elem_dtype_id: TYPE_I32,
                    list_depth: 1,
                    offset_levels: vec![list_offs.clone()],
                    data: list_data.clone(),
                },
                validity: None,
                codec_id: CODEC_ZSTD,
                codec_param: 3,
                force_standalone: true,
                explicit_group_id: None,
            },
            ColumnInput {
                column_id: 7,
                name: "blob".into(),
                payload: ColumnPayload::BlobRef {
                    rows: blob_rows.clone(),
                },
                validity: None,
                codec_id: CODEC_NONE,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
            },
            ColumnInput {
                column_id: 8,
                name: "vid".into(),
                payload: ColumnPayload::VideoSegment {
                    rows: vid_rows.clone(),
                },
                validity: None,
                codec_id: CODEC_NONE,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
            },
            ColumnInput {
                column_id: 9,
                name: "arrow".into(),
                payload: ColumnPayload::ArrowPassthrough {
                    frames: vec![(nrows as u32, b"ARROW_FAKE_IPC_BYTES".to_vec())],
                },
                validity: None,
                codec_id: CODEC_NONE,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
            },
        ];

        let opts = ChunkWriteOptions {
            align_4k: true,
            enable_stripe_crcs: !encrypted,
            max_frame_rows: 12,
            group_codecs: vec![(0, CODEC_LZ4, 0)],
            pytree_spec: Some(r#"{"kind":"dict"}"#.into()),
            blob_ref_tables: Some(tables.clone()),
            extra_tlvs: vec![(0x9999, 0, b"future-optional".to_vec())],
            encryption: if encrypted { Some((7, dek)) } else { None },
            ..Default::default()
        };

        let w = write_chunk_to_vec(nrows as u32, cols, &opts).expect("write rich chunk");
        let r =
            ChunkReaderV2::open_bytes(w.bytes.clone(), if encrypted { Some(&kr) } else { None })
                .expect("open rich chunk");
        r.verify(true).expect("deep verify rich chunk");

        match r.read_column("bp_signed").unwrap().values {
            DecodedValues::Fixed { data, .. } => assert_eq!(data, bp_vals),
            _ => panic!("wrong variant"),
        }
        match r.read_column("fp8_tensor").unwrap().values {
            DecodedValues::Fixed { data, shape, .. } => {
                assert_eq!(shape, vec![2, 3]);
                assert_eq!(data, fp8_data);
            }
            _ => panic!("wrong variant"),
        }
        match r.read_column("vt").unwrap().values {
            DecodedValues::VarTensor {
                row_offsets,
                row_shapes,
                data,
                ..
            } => {
                assert_eq!(row_offsets, vt_offsets);
                assert_eq!(row_shapes, vt_shapes);
                assert_eq!(data, vt_data);
            }
            _ => panic!("wrong variant"),
        }
        match r.read_column("temp").unwrap().values {
            DecodedValues::TemporalArray {
                clip_offsets,
                frame_offsets,
                data,
            } => {
                assert_eq!(clip_offsets, clip_offs);
                assert_eq!(frame_offsets, frame_offs);
                assert_eq!(data, temp_data);
            }
            _ => panic!("wrong variant"),
        }
        match r.read_column("toks").unwrap().values {
            DecodedValues::ListVarLen {
                offset_levels,
                data,
                ..
            } => {
                assert_eq!(offset_levels, vec![list_offs.clone()]);
                assert_eq!(data, list_data);
            }
            _ => panic!("wrong variant"),
        }
        match r.read_column("vid").unwrap().values {
            DecodedValues::VideoSegment(rows) => assert_eq!(rows, vid_rows),
            _ => panic!("wrong variant"),
        }
        match r.read_column("arrow").unwrap().values {
            DecodedValues::ArrowPassthrough(frames) => {
                assert_eq!(
                    frames,
                    vec![(nrows as u32, b"ARROW_FAKE_IPC_BYTES".to_vec())]
                );
            }
            _ => panic!("wrong variant"),
        }

        // Verify corruption detection: flip a byte in Footer -> must fail!
        let mut tampered = w.bytes.clone();
        let footer_mid = (w.footer_off as usize) + 20;
        tampered[footer_mid] ^= 0x01;
        assert!(
            ChunkReaderV2::open_bytes(tampered, if encrypted { Some(&kr) } else { None }).is_err(),
            "tampered footer must fail"
        );
    }
}

#[test]
fn test_bitpack_all_widths_and_i32_min_zigzag() {
    for zigzag in [false, true] {
        let dtype_id = if zigzag { TYPE_I32 } else { TYPE_U32 };
        for bit_width in 1u8..=32u8 {
            let param = BitpackParam { bit_width, zigzag };
            for count in [1usize, 7, 8, 9, 15, 16, 23] {
                let mask: u32 = if bit_width == 32 {
                    u32::MAX
                } else {
                    (1u32 << bit_width) - 1
                };
                let mut raw = Vec::with_capacity(count * 4);
                for i in 0..count {
                    let u: u32 = if bit_width == 32 && zigzag && i == 0 {
                        // i32::MIN -> ZigZag = 0xFFFF_FFFF (bit_width = 32)
                        u32::MAX
                    } else {
                        ((i as u32).wrapping_mul(2654435761)) & mask
                    };
                    let val_u32 = if zigzag {
                        ((u >> 1) ^ (0u32.wrapping_sub(u & 1))) as i32 as u32
                    } else {
                        u
                    };
                    raw.extend_from_slice(&val_u32.to_le_bytes());
                }
                let encoded = bitpack_encode(dtype_id, param, &raw).expect("encode");
                let decoded = bitpack_decode(dtype_id, param, &encoded, count).expect("decode");
                assert_eq!(
                    decoded, raw,
                    "mismatch w={bit_width} zigzag={zigzag} n={count}"
                );
            }
        }
    }
    // Verify i32::MIN selects bit_width == 32 (ZigZag = 0xFFFF_FFFF)
    let min_bytes = i32::MIN.to_le_bytes();
    assert_eq!(
        choose_bitpack_param(TYPE_I32, &min_bytes).unwrap(),
        Some(BitpackParam {
            bit_width: 32,
            zigzag: true,
        })
    );
    // And an i64 outside i32 range returns None (falls back to NONE/LZ4)
    let big_i64 = ((i32::MIN as i64) - 1).to_le_bytes();
    assert!(choose_bitpack_param(TYPE_I64, &big_i64).unwrap().is_none());
}

#[test]
fn test_zone_map_ieee_neg_zero_nan_and_u64_precision_guard() {
    // 1. -0.0 == +0.0 equivalence: min=-0.0, max=-0.0 must NOT prune x == +0.0
    let mut min_b = [0u8; 8];
    min_b[..4].copy_from_slice(&(-0.0f32).to_le_bytes());
    let zm = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP,
        min: min_b,
        max: min_b,
    };
    assert!(!zone_map_can_prune(TYPE_F32, &zm, ZonePredicate::Eq(0.0)));
    assert!(zone_map_can_prune(TYPE_F32, &zm, ZonePredicate::Gt(1.0)));

    // 2. Negated predicate with HAS_NAN must NEVER prune
    let zm_nan = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP | COL_FLAG_ZONE_HAS_NAN,
        ..zm
    };
    assert!(!zone_map_can_prune(
        TYPE_F32,
        &zm_nan,
        ZonePredicate::Not(SimpleZoneOp::Gt(100.0))
    ));

    // 3. U64 > 2^53 must NOT prune via f64 comparison (precision loss guard)
    let big: u64 = (1u64 << 53) + 7;
    let zm_u64 = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP,
        min: big.to_le_bytes(),
        max: big.to_le_bytes(),
    };
    assert!(!zone_map_can_prune(
        TYPE_U64,
        &zm_u64,
        ZonePredicate::Eq((big + 1) as f64)
    ));
}

#[test]
fn test_contract2_ldsm_ldpg_590_chunks_and_ldsv() {
    // 1. Verify exact Contract 2 §4.2 page sizing math: 440 B/chunk -> 590 chunks -> 262,036 B!
    assert_eq!(compute_chunks_per_page(440), 590);
    let mut entries = Vec::with_capacity(590);
    for i in 0..590u32 {
        let mut uuid = [0u8; 16];
        uuid[0..4].copy_from_slice(&i.to_le_bytes());
        entries.push(BaseChunkDirEntry {
            header: ChunkDirHeader {
                chunk_uuid: uuid,
                schema_fingerprint: 0xDEAD_BEEF,
                chunk_bytes: 64 * 1024 * 1024,
                footer_off: 64 * 1024 * 1024 - 1024,
                num_rows: 1000,
                key_id: 0,
                footer_len: 1008,
                span_count: 6,
                zone_map_count: 4,
            },
            spans: vec![DirSpanEntry::default(); 6],
            zone_maps: vec![ZoneMapEntry::default(); 4],
        });
    }
    let (page_bytes, page_hash) = encode_base_dir_page(&entries).expect("encode 590-chunk LDPG");
    assert_eq!(
        page_bytes.len(),
        262_036,
        "exact Contract 2 §4.2 verified 262,036 B page size!"
    );
    assert!(page_bytes.len() <= TARGET_DIR_PAGE_BYTES);
    match decode_dir_page(&page_bytes).expect("decode LDPG") {
        DecodedDirPage::Base { header, entries: d } => {
            assert_eq!(header.chunk_count, 590);
            assert_eq!(header.total_rows, 590_000);
            assert_eq!(d.len(), 590);
        }
        _ => panic!("expected base dir page"),
    }

    // 2. Verify non-zero inter-gap padding in LDPG is rejected!
    let mut bad_pad = page_bytes.clone();
    // 64 + 591*4 = 2428 -> align8 = 2432 -> bytes [2428..2432] are inter-gap pad!
    bad_pad[2429] = 0xFF;
    let new_crc = crc32c::crc32c(&bad_pad[..bad_pad.len() - 4]);
    let len = bad_pad.len();
    bad_pad[len - 4..].copy_from_slice(&new_crc.to_le_bytes());
    assert!(
        decode_dir_page(&bad_pad).is_err(),
        "non-zero LDPG pad must fail"
    );

    // 3. Authenticated LDSM roundtrip + verify-before-parse tamper rejection + require_encryption
    let dek = [0xAB; 32];
    let mut kr = KeyRing::new();
    kr.insert(1, dek).unwrap();

    let snap = SnapshotRoot {
        tx_id: [0x11; 16],
        meta: SnapshotMeta {
            snapshot_id: "v000001-a1b2c3d4".into(),
            seq: 1,
            parent_snapshot_ids: vec![],
            rollback_of_snapshot_id: None,
            created_at_unix_ms: 1_700_000_000_000,
            total_rows: 590_000,
            total_chunks: 590,
            next_column_id: 9,
        },
        schema: LogicalSchema {
            columns: vec![LogicalColumn {
                column_uuid: [0x22; 16],
                logical_column_id: 0,
                name: "id".into(),
                logical_type_id: TYPE_I64,
                elem_dtype_id: 0,
                flags: 0,
                list_depth: 0,
                shape: vec![],
                default_value_bytes: vec![],
            }],
            group_layouts_json: "{}".into(),
            pytree_spec_json: "{}".into(),
        },
        resolution: vec![ColumnResolution {
            logical_column_id: 0,
            layer_id: 0,
            file_local_column_id: 0,
            flags: 0,
            fallback_layer_id: 0,
            fallback_file_local_column_id: 0,
        }],
        base_pages: BasePageTable {
            page_row_prefix: vec![0, 590_000],
            page_hashes: vec![page_hash],
        },
        sidecar_layers: vec![],
        selection_views: vec![],
        storage_namespaces: vec![],
        commit_meta: Some(CommitMeta {
            message: "initial commit".into(),
            author: "tester".into(),
            metadata: vec![("env".into(), "ci".into())],
        }),
    };

    let ldsm_auth = encode_ldsm(&snap, Some((1, &dek))).expect("encode auth LDSM");
    let (_, decoded) = decode_ldsm(&ldsm_auth, Some(&kr), true).expect("decode auth LDSM");
    assert_eq!(decoded, snap);

    // Unauthenticated LDSM must fail when require_encryption=true
    let ldsm_plain = encode_ldsm(&snap, None).expect("encode plain LDSM");
    assert!(decode_ldsm(&ldsm_plain, Some(&kr), true).is_err());
    assert!(decode_ldsm(&ldsm_plain, None, false).is_ok());

    // Tampered auth tag must fail
    let mut tampered = ldsm_auth.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x80;
    assert!(decode_ldsm(&tampered, Some(&kr), true).is_err());

    // 4. LDSV roundtrip with weights + 0-row chunk omission + bounds validation
    let mut bm0 = RoaringBitmap::new();
    bm0.insert(0);
    bm0.insert(5);
    bm0.insert(9);
    let empty_bm = RoaringBitmap::new();
    let (ldsv_bytes, _) = encode_ldsv_page(
        &[
            ChunkSelectionInput {
                chunk_uuid: [0x01; 16],
                bitmap: bm0.clone(),
                weights: Some(vec![1.0, 2.5, 0.5]),
            },
            ChunkSelectionInput {
                chunk_uuid: [0x02; 16],
                bitmap: empty_bm,
                weights: Some(vec![]),
            },
        ],
        true,
    )
    .expect("encode LDSV");

    let mut base_rows = HashMap::new();
    base_rows.insert([0x01; 16], 10u32);
    let dec_ldsv = decode_ldsv_page(&ldsv_bytes, Some(&base_rows)).expect("decode LDSV");
    assert_eq!(dec_ldsv.chunks.len(), 1); // 0-row chunk omitted!
    assert_eq!(dec_ldsv.chunks[0].bitmap, bm0);

    // Out-of-bounds base_chunk.num_rows must reject!
    base_rows.insert([0x01; 16], 9u32);
    assert!(decode_ldsv_page(&ldsv_bytes, Some(&base_rows)).is_err());
}

#[test]
fn test_contract3_range_planner_coalesce_and_multi_range_collapse() {
    let cfg = RangePlannerConfig::default();

    // 1. Single contiguous range covering 85% of chunk -> MUST NOT collapse to whole GET!
    let single = plan_ranges(&[ByteRange::new(0, 850_000)], 1_000_000, cfg);
    assert!(!single.collapsed_to_full_object);
    assert_eq!(single.ranges, vec![ByteRange::new(0, 850_000)]);

    // 2. Two ranges separated by > 64 KiB, totaling 75% of chunk -> MUST collapse to [0..chunk_bytes]
    let multi_collapse = plan_ranges(
        &[ByteRange::new(0, 400_000), ByteRange::new(500_000, 850_000)],
        1_000_000,
        cfg,
    );
    assert!(multi_collapse.collapsed_to_full_object);
    assert_eq!(multi_collapse.ranges, vec![ByteRange::new(0, 1_000_000)]);

    // 3. Two ranges separated by <= 64 KiB -> coalesced into 1 range, stays single range (not collapsed!)
    let coalesced = plan_ranges(
        &[
            ByteRange::new(100_000, 200_000),
            ByteRange::new(250_000, 350_000), // gap = 50_000 <= 65_536
        ],
        1_000_000,
        cfg,
    );
    assert!(!coalesced.collapsed_to_full_object);
    assert_eq!(coalesced.ranges, vec![ByteRange::new(100_000, 350_000)]);
}

#[test]
fn test_ldv2_store_local_posix_and_cloud_memory_cas_and_ranges() {
    use crate::ldv2::store::Ldv2Store;
    let empty_opts = HashMap::new();

    // 1. Test both LocalPosixStore AND Rust object_store (memory://) identically!
    let tmp = tempfile::tempdir().unwrap();
    let uris = vec![
        tmp.path().to_string_lossy().to_string(),
        "memory://test-bucket/dataset".to_string(),
    ];

    for uri in uris {
        let store = Ldv2Store::open(&uri, &empty_opts, false, None).expect("open store");
        // Dual startup CAS probe (proves If-None-Match + If-Match work!)
        store.verify_cas_support().expect("dual CAS probe");

        // Write ref via CAS Create -> duplicate Create fails -> Update with valid ETag succeeds -> stale ETag fails
        let r1 = store
            .put_if_not_exists("refs/branches/main", b"v1".to_vec(), true)
            .expect("create main");
        assert!(matches!(
            store.put_if_not_exists("refs/branches/main", b"v1-dup".to_vec(), true),
            Err(Ldv2Error::CasConflict(_))
        ));
        let r2 = store
            .put_if_match(
                "refs/branches/main",
                b"v2".to_vec(),
                r1.e_tag.clone(),
                r1.version.clone(),
                true,
            )
            .expect("CAS update main");
        assert!(matches!(
            store.put_if_match(
                "refs/branches/main",
                b"v3-stale".to_vec(),
                r1.e_tag,
                r1.version,
                true
            ),
            Err(Ldv2Error::CasConflict(_))
        ));
        assert_eq!(store.get("refs/branches/main").unwrap().data, b"v2");
        assert!(r2.e_tag.is_some());

        // Range planner over store (coalesced multi-range fetch)
        let payload: Vec<u8> = (0..10_000u32).map(|i| (i & 0xFF) as u8).collect();
        store
            .put("chunks/aa/test.ld2", payload.clone(), false)
            .expect("put chunk");
        let (slices, collapsed, http_reqs) = store
            .get_ranges_planned(
                "chunks/aa/test.ld2",
                &[ByteRange::new(100, 250), ByteRange::new(300, 500)],
                payload.len() as u64,
                RangePlannerConfig::default(),
            )
            .expect("planned ranges");
        assert!(!collapsed);
        assert_eq!(http_reqs, 1, "50B gap coalesces into 1 GET!");
        assert_eq!(slices[0], payload[100..250]);
        assert_eq!(slices[1], payload[300..500]);

        // List prefix + server_time + delete
        let listed = store.list_prefix("refs/").unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].path, "refs/branches/main");
        assert!(store.server_time_unix_ms().unwrap() > 1_700_000_000_000);
        store.delete("refs/branches/main").unwrap();
        assert!(matches!(
            store.get("refs/branches/main"),
            Err(Ldv2Error::NotFound(_))
        ));
    }
}

#[test]
fn test_node_cache_integrity_footer_corruption_evict_and_blocks() {
    use crate::ldv2::cache::NodeCache;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = tempfile::tempdir().unwrap();
    let cache = NodeCache::open(tmp.path(), "s3://bucket/ds", 4096, 1024 * 1024).unwrap();

    // 1. Exact fetch + hit + corrupt footer auto-eviction & single-retry re-fetch
    let calls = AtomicUsize::new(0);
    let data = cache
        .get_or_fetch_exact("ldsm:v1", || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(b"immutable-manifest-bytes".to_vec())
        })
        .unwrap();
    assert_eq!(data, b"immutable-manifest-bytes");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Second read hits cache (0 remote calls)
    let hit = cache
        .get_or_fetch_exact("ldsm:v1", || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(b"should-not-call".to_vec())
        })
        .unwrap();
    assert_eq!(hit, b"immutable-manifest-bytes");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Corrupt a payload byte inside the cached .ldcb file -> must auto-evict & re-fetch cleanly!
    for shard in std::fs::read_dir(cache.root()).unwrap() {
        let p = shard.unwrap().path();
        if p.is_dir() {
            for ent in std::fs::read_dir(p).unwrap() {
                let fp = ent.unwrap().path();
                if fp.extension().is_some_and(|e| e == "ldcb") {
                    let mut raw = std::fs::read(&fp).unwrap();
                    raw[0] ^= 0xFF;
                    std::fs::write(&fp, raw).unwrap();
                }
            }
        }
    }
    let healed = cache
        .get_or_fetch_exact("ldsm:v1", || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(b"immutable-manifest-bytes".to_vec())
        })
        .unwrap();
    assert_eq!(healed, b"immutable-manifest-bytes");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(cache.stats.snapshot().cache_corrupt_evictions, 1);

    // 2. Multi-block fetch with coalescing & ascending stripe order
    let backing: Vec<u8> = (0..12_000u32).map(|i| (i % 251) as u8).collect();
    let mut remote_calls = 0usize;
    let slice = cache
        .get_or_fetch_blocks("chunk-abc", 3000, 9000, backing.len() as u64, |s, e| {
            remote_calls += 1;
            Ok(backing[s as usize..e as usize].to_vec())
        })
        .unwrap();
    assert_eq!(slice, backing[3000..9000]);
    assert_eq!(
        remote_calls, 1,
        "3 contiguous missing blocks coalesced into 1 remote GET"
    );

    // Re-read overlapping subrange -> 0 remote calls!
    let slice2 = cache
        .get_or_fetch_blocks("chunk-abc", 4096, 8192, backing.len() as u64, |_, _| {
            remote_calls += 1;
            Ok(Vec::new())
        })
        .unwrap();
    assert_eq!(slice2, backing[4096..8192]);
    assert_eq!(remote_calls, 1);

    // Evict down to 0 bytes -> evicts all cached .ldcb files cleanly
    let evicted = cache.evict(Some(0)).unwrap();
    assert!(evicted > 0);
}

#[test]
fn test_phase0_and_phase1_security_wire_and_store_hardening() {
    use crate::ldv2::cache::NodeCache;
    use crate::ldv2::store::Ldv2Store;

    // 1. P0-07: TYPE_BOOL zone-map pruning (min=1, max=1 -> Eq(0.0) MUST prune, Eq(1.0) MUST keep)
    let mut min_b = [0u8; 8];
    let mut max_b = [0u8; 8];
    min_b[0] = 1;
    max_b[0] = 1;
    let bool_stats = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP,
        min: min_b,
        max: max_b,
    };
    assert!(zone_map_can_prune(
        TYPE_BOOL,
        &bool_stats,
        ZonePredicate::Eq(0.0)
    ));
    assert!(!zone_map_can_prune(
        TYPE_BOOL,
        &bool_stats,
        ZonePredicate::Eq(1.0)
    ));

    // 2. P0-05 + P1-03: KeyRing Debug redacts secret bytes, and require_encryption rejects plaintext .ld2
    let secret = [0xABu8; 32];
    let mut kr = KeyRing::new();
    kr.insert(7, secret).unwrap();
    let dbg = format!("{kr:?}");
    assert!(
        !dbg.contains("171"),
        "KeyRing Debug leaked raw secret bytes: {dbg}"
    );
    assert!(dbg.contains("7"));

    let plain_cols = vec![
        ColumnInput::scalar(10, "a", TYPE_I32, i32s_to_bytes(&[1, 2, 3])),
        ColumnInput::scalar(25, "b", TYPE_I32, i32s_to_bytes(&[10, 20, 30])),
    ];
    let plain_written = write_chunk_to_vec(3, plain_cols, &ChunkWriteOptions::default()).unwrap();
    let err = ChunkReaderV2::open_bytes_with_options(plain_written.bytes.clone(), Some(&kr), true);
    assert!(
        matches!(err, Err(Ldv2Error::Crypto(_))),
        "require_encryption=true must reject unencrypted .ld2"
    );

    // 3. P0-04: Non-contiguous column_ids (10, 25) resolve properly via read_chunk_columns_remote
    let tmp = tempfile::tempdir().unwrap();
    let store = Ldv2Store::open(tmp.path().to_str().unwrap(), &HashMap::new(), true, None).unwrap();
    store
        .put("chunks/noncontig.ld2", plain_written.bytes.clone(), false)
        .unwrap();
    let (decoded, _, _) = store
        .read_chunk_columns_remote(
            "chunks/noncontig.ld2",
            "k1",
            plain_written.bytes.len() as u64,
            &[25],
            &["b".to_string()],
            None,
            None,
            false,
        )
        .unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].name, "b");
    assert_eq!(decoded[0].column_id, 25);

    // require_encryption=true on remote read rejects plaintext chunk
    let enc_err = store.read_chunk_columns_remote(
        "chunks/noncontig.ld2",
        "k1",
        plain_written.bytes.len() as u64,
        &[25],
        &["b".to_string()],
        None,
        Some(&kr),
        true,
    );
    assert!(matches!(enc_err, Err(Ldv2Error::Crypto(_))));

    // 4. P0-09: LocalPosixStore rejects path traversal & missing expected_etag on put_if_match
    assert!(store.get("../escape").is_err());
    assert!(store.get("a\\..\\b").is_err());
    assert!(store.list_prefix("../escape").is_err());
    assert!(store
        .put_if_match("chunks/noncontig.ld2", b"x".to_vec(), None, None, true)
        .is_err());

    // 5. P2-02: Shared named memory:// store registry shares state across two handles
    let shared_uri = format!(
        "memory://shared-bucket-{}",
        uuid_to_hex(&generate_uuid_v4().unwrap())
    );
    let m1 = Ldv2Store::open(&shared_uri, &HashMap::new(), true, None).unwrap();
    let m2 = Ldv2Store::open(&shared_uri, &HashMap::new(), true, None).unwrap();
    m1.put("refs/main", b"tx1".to_vec(), true).unwrap();
    assert_eq!(m2.get("refs/main").unwrap().data, b"tx1");

    // 6. Writer rejects 0-column chunks and out-of-bounds explicit_group_id
    assert!(write_chunk_to_vec(3, vec![], &ChunkWriteOptions::default()).is_err());
    let bad_gid = vec![ColumnInput {
        column_id: 0,
        name: "x".into(),
        payload: ColumnPayload::Scalar {
            logical_type_id: TYPE_I32,
            data: i32s_to_bytes(&[1, 2, 3]),
        },
        validity: None,
        codec_id: CODEC_NONE,
        codec_param: 0,
        force_standalone: false,
        explicit_group_id: Some(9999),
    }];
    assert!(write_chunk_to_vec(3, bad_gid, &ChunkWriteOptions::default()).is_err());

    // 7. ArrowPassthrough rejects non-identity take_column_rows slicing
    let arrow_col = vec![ColumnInput {
        column_id: 0,
        name: "arrow".into(),
        payload: ColumnPayload::ArrowPassthrough {
            frames: vec![(3, b"fake-arrow-ipc-frame".to_vec())],
        },
        validity: None,
        codec_id: CODEC_NONE,
        codec_param: 0,
        force_standalone: true,
        explicit_group_id: None,
    }];
    let aw = write_chunk_to_vec(3, arrow_col, &ChunkWriteOptions::default()).unwrap();
    let ar = ChunkReaderV2::open_bytes(aw.bytes, None).unwrap();
    assert!(ar.take_column_rows("arrow", &[0, 2]).is_err());
    assert!(ar.take_column_rows("arrow", &[0, 1, 2]).is_ok());

    // 8. NodeCache auto-eviction enforces max_bytes automatically on writes
    let cdir = tempfile::tempdir().unwrap();
    let small_cache = NodeCache::open(cdir.path(), "s3://auto-evict/ds", 4096, 128).unwrap();
    for i in 0..8 {
        let payload = vec![i as u8; 64];
        small_cache
            .get_or_fetch_exact(&format!("k-{i}"), || Ok(payload))
            .unwrap();
    }
    assert!(
        small_cache.stats.snapshot().eviction_bytes > 0,
        "NodeCache must automatically evict when max_bytes is exceeded"
    );

    // 9. LDSV rejects unknown base chunk UUID when base_chunk_rows map is provided
    let mut bm = RoaringBitmap::new();
    bm.insert(0);
    let (ldsv_bytes, _) = encode_ldsv_page(
        &[ChunkSelectionInput {
            chunk_uuid: [0x11; 16],
            bitmap: bm,
            weights: None,
        }],
        false,
    )
    .unwrap();
    let mut known_chunks = HashMap::new();
    known_chunks.insert([0x22; 16], 10u32);
    assert!(decode_ldsv_page(&ldsv_bytes, Some(&known_chunks)).is_err());
}

#[test]
fn test_audit_regressions_rust_core_and_store() {
    use crate::ldv2::cache::NodeCache;
    use crate::ldv2::store::Ldv2Store;

    // 1. ZonePredicate::Not MUST NOT prune chunks that contain NULLs or all-NULLs (SQL 3-valued logic)
    let all_null_zm = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL,
        min: [0u8; 8],
        max: [0u8; 8],
    };
    let not_eq5 = ZonePredicate::Not(SimpleZoneOp::Eq(5.0));
    assert!(
        zone_map_can_prune(TYPE_I64, &all_null_zm, ZonePredicate::Eq(5.0)),
        "Eq on all-null chunk can prune"
    );
    assert!(
        !zone_map_can_prune(TYPE_I64, &all_null_zm, not_eq5),
        "NOT(Eq) on all-null chunk must NOT prune"
    );
    let some_null_zm = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP | COL_FLAG_ZONE_HAS_NULLS,
        min: 5i64.to_le_bytes(),
        max: 5i64.to_le_bytes(),
    };
    assert!(
        !zone_map_can_prune(TYPE_I64, &some_null_zm, not_eq5),
        "NOT(Eq(5)) on [5, NULL] chunk must NOT prune"
    );
    let no_null_zm = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP,
        min: 5i64.to_le_bytes(),
        max: 5i64.to_le_bytes(),
    };
    assert!(
        zone_map_can_prune(TYPE_I64, &no_null_zm, not_eq5),
        "NOT(Eq(5)) on non-null [5, 5] chunk CAN prune"
    );

    // 2. Unframed CODEC_BITPACK on FixedTensor passes validate_all_regions + multi-tensor shape_off / 4
    let t1_vals: Vec<u16> = (0..64).map(|i| (i % 16) as u16).collect();
    let t1_bytes: Vec<u8> = t1_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let t2_vals: Vec<f32> = (0..48).map(|i| i as f32).collect();
    let t2_bytes: Vec<u8> = t2_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cols = vec![
        ColumnInput {
            column_id: 0,
            name: "t1".into(),
            payload: ColumnPayload::FixedTensor {
                elem_dtype_id: TYPE_U16,
                shape: vec![2, 4, 2], // 16 elems/row, 4 rows = 64 elems
                data: t1_bytes,
            },
            validity: None,
            codec_id: CODEC_BITPACK,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
        },
        ColumnInput {
            column_id: 1,
            name: "t2".into(),
            payload: ColumnPayload::FixedTensor {
                elem_dtype_id: TYPE_F32,
                shape: vec![3, 4], // 12 elems/row, 4 rows = 48 elems
                data: t2_bytes,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
        },
    ];
    let w = write_chunk_to_vec(4, cols, &ChunkWriteOptions::default()).unwrap();
    let r = ChunkReaderV2::open_bytes(w.bytes, None).unwrap();
    let descs = &r.columns;
    assert_eq!(r.column_shape_slice(&descs[0]), &[2, 4, 2]);
    assert_eq!(r.column_shape_slice(&descs[1]), &[3, 4]);

    // 3. CloudObjectStore::list_prefix handles partial filename prefixes like "gc/tombstone-"
    let uri = format!(
        "memory://list-prefix-{}",
        uuid_to_hex(&generate_uuid_v4().unwrap())
    );
    let mstore = Ldv2Store::open(&uri, &HashMap::new(), true, None).unwrap();
    mstore
        .put("gc/tombstone-aaa", b"1".to_vec(), false)
        .unwrap();
    mstore
        .put("gc/tombstone-bbb", b"2".to_vec(), false)
        .unwrap();
    mstore.put("gc/lock", b"3".to_vec(), false).unwrap();
    let tombs = mstore.list_prefix("gc/tombstone-").unwrap();
    let paths: Vec<String> = tombs.into_iter().map(|s| s.path).collect();
    assert_eq!(paths, vec!["gc/tombstone-aaa", "gc/tombstone-bbb"]);

    // 4. LocalPosixStore unified ETag across put/head/get/list_prefix + symlink escape rejection
    let root_dir = tempfile::tempdir().unwrap();
    let outside_dir = tempfile::tempdir().unwrap();
    std::fs::write(outside_dir.path().join("secret.txt"), b"outside").unwrap();
    let lstore = Ldv2Store::open(
        root_dir.path().to_str().unwrap(),
        &HashMap::new(),
        true,
        None,
    )
    .unwrap();
    let put_meta = lstore.put("refs/main", b"hello".to_vec(), false).unwrap();
    let head_meta = lstore.head("refs/main").unwrap();
    let get_res = lstore.get("refs/main").unwrap();
    let list_res = lstore.list_prefix("refs/").unwrap();
    assert_eq!(put_meta.e_tag, head_meta.e_tag);
    assert_eq!(put_meta.e_tag, get_res.meta.e_tag);
    assert_eq!(put_meta.e_tag, list_res[0].e_tag);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside_dir.path(), root_dir.path().join("escape")).unwrap();
        assert!(
            lstore.get("escape/secret.txt").is_err(),
            "LocalPosixStore must reject symlink escapes outside root"
        );
    }

    // 5. NodeCache skips caching oversized entries (> max_bytes)
    let cdir = tempfile::tempdir().unwrap();
    let nc = NodeCache::open(cdir.path(), "memory://cache-test", 4096, 64).unwrap();
    let big = nc
        .get_or_fetch_exact("oversized", || Ok(vec![0xAB; 128]))
        .unwrap();
    assert_eq!(big.len(), 128);
    assert_eq!(nc.stats.snapshot().cache_hit_bytes, 0);

    // 6. read_chunk_columns_remote rejects corrupt remote chunk bytes and does not cache them
    let bad_uri = format!(
        "memory://corrupt-remote-{}",
        uuid_to_hex(&generate_uuid_v4().unwrap())
    );
    let bstore = Ldv2Store::open(&bad_uri, &HashMap::new(), true, None).unwrap();
    bstore
        .put("chunks/aa/corrupt.ld2", vec![0xDE; 128], false)
        .unwrap();
    assert!(bstore
        .read_chunk_columns_remote(
            "chunks/aa/corrupt.ld2",
            "corrupt-key",
            128,
            &[0],
            &["x".to_string()],
            None,
            None,
            false,
        )
        .is_err());
}

#[test]
fn test_wave2_parallel_frame_encode_decode_plain_and_encrypted() {
    let n = 4096u32;
    let mut fixed_bytes = Vec::with_capacity((n as usize) * 64);
    let mut var_offsets = Vec::with_capacity((n as usize) + 1);
    let mut var_data = Vec::new();
    var_offsets.push(0u64);
    for i in 0..n {
        for j in 0..16u32 {
            fixed_bytes.extend_from_slice(&(i.wrapping_mul(31).wrapping_add(j)).to_le_bytes());
        }
        let s = format!("row-{i:06}-payload-{}", "abcde".repeat(8));
        var_data.extend_from_slice(s.as_bytes());
        var_offsets.push(var_data.len() as u64);
    }

    for encrypted in [false, true] {
        let mut cols = vec![
            ColumnInput {
                column_id: 0,
                name: "emb".into(),
                payload: ColumnPayload::FixedTensor {
                    elem_dtype_id: TYPE_U32,
                    shape: vec![16],
                    data: fixed_bytes.clone(),
                },
                validity: None,
                codec_id: CODEC_ZSTD,
                codec_param: 1,
                explicit_group_id: None,
                force_standalone: true,
            },
            ColumnInput {
                column_id: 1,
                name: "text".into(),
                payload: ColumnPayload::VarLen {
                    is_utf8: true,
                    offsets: var_offsets.clone(),
                    data: var_data.clone(),
                },
                validity: None,
                codec_id: CODEC_ZSTD,
                codec_param: 1,
                explicit_group_id: None,
                force_standalone: true,
            },
        ];
        // Also exercise a multi-frame ColumnGroup
        let mut lbl_a = Vec::with_capacity((n as usize) * 8);
        let mut lbl_b = Vec::with_capacity((n as usize) * 8);
        for i in 0..n {
            lbl_a.extend_from_slice(&(i as i64).to_le_bytes());
            lbl_b.extend_from_slice(&((i as i64) * -3).to_le_bytes());
        }
        cols.push(ColumnInput {
            column_id: 2,
            name: "a".into(),
            payload: ColumnPayload::Scalar {
                logical_type_id: TYPE_I64,
                data: lbl_a,
            },
            validity: None,
            codec_id: CODEC_ZSTD,
            codec_param: 1,
            explicit_group_id: Some(0),
            force_standalone: false,
        });
        cols.push(ColumnInput {
            column_id: 3,
            name: "b".into(),
            payload: ColumnPayload::Scalar {
                logical_type_id: TYPE_I64,
                data: lbl_b,
            },
            validity: None,
            codec_id: CODEC_ZSTD,
            codec_param: 1,
            explicit_group_id: Some(0),
            force_standalone: false,
        });

        let dek = [0x42u8; 32];
        let opts = ChunkWriteOptions {
            max_frame_rows: 512,
            max_frame_uncompressed_bytes: 32 * 1024,
            encryption: if encrypted { Some((7, dek)) } else { None },
            ..ChunkWriteOptions::default()
        };
        let written = write_chunk_to_vec(n, cols, &opts).unwrap();
        let kr = if encrypted {
            let mut ring = KeyRing::new();
            ring.insert(7u32, dek).unwrap();
            Some(ring)
        } else {
            None
        };
        let reader =
            ChunkReaderV2::open_bytes_with_options(written.bytes, kr.as_ref(), encrypted).unwrap();
        let emb = reader.read_column("emb").unwrap();
        let text = reader.read_column("text").unwrap();
        let col_a = reader.read_column("a").unwrap();
        let col_b = reader.read_column("b").unwrap();
        match emb.values {
            DecodedValues::Fixed { data, .. } => assert_eq!(data, fixed_bytes),
            other => panic!("expected fixed emb, got {other:?}"),
        }
        match text.values {
            DecodedValues::VarLen { offsets, data, .. } => {
                assert_eq!(offsets, var_offsets);
                assert_eq!(data, var_data);
            }
            other => panic!("expected varlen text, got {other:?}"),
        }
        match col_a.values {
            DecodedValues::Fixed { data, .. } => {
                assert_eq!(data.len(), (n as usize) * 8);
                assert_eq!(i64::from_le_bytes(data[0..8].try_into().unwrap()), 0);
                let last = ((n as usize) - 1) * 8;
                assert_eq!(
                    i64::from_le_bytes(data[last..last + 8].try_into().unwrap()),
                    (n - 1) as i64
                );
            }
            other => panic!("expected fixed col_a, got {other:?}"),
        }
        match col_b.values {
            DecodedValues::Fixed { data, .. } => {
                let last = ((n as usize) - 1) * 8;
                assert_eq!(
                    i64::from_le_bytes(data[last..last + 8].try_into().unwrap()),
                    ((n - 1) as i64) * -3
                );
            }
            other => panic!("expected fixed col_b, got {other:?}"),
        }
    }
}

#[cfg(feature = "cloud")]
#[test]
fn test_wave2_cloud_1rtt_prefetch_mmap_cache_and_bulk_ops() {
    use std::sync::Arc;

    use crate::ldv2::cache::NodeCache;
    use crate::ldv2::manifest::build_base_chunk_dir_entry;
    use crate::ldv2::store::{Ldv2AsyncUploader, Ldv2Prefetcher, Ldv2Store};

    let n = 1024u32;
    // 5 MiB big column so chunk_bytes > cloud_default().min_range_chunk_bytes (4 MiB).
    let mut big_payload = Vec::with_capacity((n as usize) * 5120);
    let mut small_labels = Vec::with_capacity((n as usize) * 4);
    for i in 0..n {
        big_payload.extend(std::iter::repeat_n((i & 0xFF) as u8, 5120));
        small_labels.extend_from_slice(&(i as i32 * 5).to_le_bytes());
    }
    let cols = vec![
        ColumnInput {
            column_id: 0,
            name: "big".into(),
            payload: ColumnPayload::FixedTensor {
                elem_dtype_id: TYPE_U8,
                shape: vec![5120],
                data: big_payload,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            explicit_group_id: None,
            force_standalone: true,
        },
        ColumnInput {
            column_id: 1,
            name: "label".into(),
            payload: ColumnPayload::Scalar {
                logical_type_id: TYPE_I32,
                data: small_labels.clone(),
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            explicit_group_id: None,
            force_standalone: true,
        },
    ];
    let written = write_chunk_to_vec(n, cols, &ChunkWriteOptions::default()).unwrap();
    let chunk_bytes = written.bytes.len() as u64;
    let dir_entry = build_base_chunk_dir_entry(&written).unwrap();
    assert!(!dir_entry.spans.is_empty());

    let uri = format!(
        "memory://wave2-cloud-{}",
        uuid_to_hex(&generate_uuid_v4().unwrap())
    );
    let cdir = tempfile::tempdir().unwrap();
    let cache = Arc::new(NodeCache::open(cdir.path(), &uri, 256 * 1024, 32 * 1024 * 1024).unwrap());
    let store =
        Arc::new(Ldv2Store::open(&uri, &HashMap::new(), true, Some(cache.clone())).unwrap());

    // Async uploader + flush
    let uploader = Ldv2AsyncUploader::new(Arc::clone(&store), 2);
    uploader
        .submit("chunks/aa/c1.ld2".into(), written.bytes.clone(), false)
        .unwrap();
    uploader.flush().unwrap();

    // 1. 1-RTT DirSpanEntry projection: projecting only "label" should execute in 1 single parallel RTT
    //    with coalesced (label+footer) + header (<= 2 range GETs vs 3 in 2 RTTs) and fetch < 1% of bytes!
    let (decoded, bytes_fetched, http_reqs) = store
        .read_chunk_columns_remote_with_spans(
            "chunks/aa/c1.ld2",
            "c1-span-test",
            chunk_bytes,
            &[1],
            &["label".to_string()],
            None,
            Some(&dir_entry.spans),
            dir_entry.header.footer_off,
            dir_entry.header.footer_len,
            None,
            false,
        )
        .unwrap();
    assert!(
        http_reqs <= 2,
        "DirSpanEntry 1-RTT projection with adjacent span+footer must coalesce to <=2 range GETs (got {http_reqs})"
    );
    assert!(
        bytes_fetched < chunk_bytes / 100,
        "1-RTT projection should skip the 5 MiB 'big' column (fetched={bytes_fetched}, total={chunk_bytes})"
    );
    match &decoded[0].values {
        DecodedValues::Fixed { data, .. } => assert_eq!(data, &small_labels),
        other => panic!("expected fixed label, got {other:?}"),
    }

    // 2. Ldv2Prefetcher + zero-copy mmap NodeCache hit + tamper recovery
    let prefetcher = Ldv2Prefetcher::new(Arc::clone(&store), None, false, 2);
    assert!(prefetcher
        .schedule(0, "chunks/aa/c1.ld2".into(), "c1-full".into())
        .unwrap());
    let r1 = prefetcher
        .take_reader(0)
        .unwrap()
        .expect("prefetched reader");
    assert_eq!(r1.header.num_rows, n);
    // Second open hits zero-copy mmap cache (0 extra remote fetches)
    let r2 = store
        .open_chunk_reader_remote("chunks/aa/c1.ld2", "c1-full", None, false)
        .unwrap();
    assert_eq!(r2.header.num_rows, n);
    // Corrupt the cached .ldcb file on disk -> open_chunk_reader_remote must auto-evict and recover from remote!
    for entry in walkdir_ldcb(cdir.path()) {
        let mut raw = std::fs::read(&entry).unwrap();
        if raw.len() > 32 {
            raw[20] ^= 0xFF;
            std::fs::write(&entry, &raw).unwrap();
        }
    }
    let r3 = store
        .open_chunk_reader_remote("chunks/aa/c1.ld2", "c1-full", None, false)
        .unwrap();
    assert_eq!(r3.header.num_rows, n);
    prefetcher.cancel_all();

    // 3. put_many / get_many / delete_many roundtrip
    let bulk_items: Vec<(String, bytes::Bytes, bool)> = (0..8)
        .map(|i| {
            (
                format!("pages/p{i}.ldpg"),
                bytes::Bytes::from(format!("page-payload-{i}")),
                false,
            )
        })
        .collect();
    let paths: Vec<String> = bulk_items.iter().map(|(p, _, _)| p.clone()).collect();
    let metas = store.put_many(bulk_items, 4).unwrap();
    assert_eq!(metas.len(), 8);
    let fetched = store.get_many(&paths, 4).unwrap();
    for (i, b) in fetched.iter().enumerate() {
        assert_eq!(b.as_ref(), format!("page-payload-{i}").as_bytes());
    }
    store.delete_many(&paths, 4).unwrap();
    assert!(store.get(&paths[0]).is_err());
}

#[test]
fn test_wave3_swar_bitpack_and_direct_row_slicing() {
    use crate::ldv2::codecs::{bitpack_decode_into, bitpack_encode_into};

    // 1. SWAR BITPACK exhaustive width sweep (1..=32) with partial final blocks + padding rejection
    for w in 1u8..=32 {
        let param = BitpackParam {
            bit_width: w,
            zigzag: false,
        };
        let mask = if w == 32 { u32::MAX } else { (1u32 << w) - 1 };
        for count in [1usize, 7, 8, 9, 15, 16, 17, 63, 64, 131] {
            let mut raw = Vec::with_capacity(count * 4);
            for i in 0..count {
                let v = ((i as u32).wrapping_mul(2654435761) ^ (w as u32 * 97)) & mask;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let enc_len = crate::ldv2::codecs::bitpack_encoded_len(count, w);
            let mut packed = vec![0u8; enc_len];
            bitpack_encode_into(TYPE_U32, param, &raw, &mut packed).unwrap();
            let mut decoded = vec![0u8; raw.len()];
            bitpack_decode_into(TYPE_U32, param, &packed, count, &mut decoded).unwrap();
            assert_eq!(
                decoded, raw,
                "SWAR BITPACK mismatch at w={w}, count={count}"
            );

            // Corrupt trailing padding on partial block must be rejected
            if count % 8 != 0 {
                let mut bad = packed.clone();
                *bad.last_mut().unwrap() |= 0x80;
                if bad != packed {
                    assert!(
                        bitpack_decode_into(TYPE_U32, param, &bad, count, &mut decoded).is_err(),
                        "non-zero trailing padding must be rejected at w={w}, count={count}"
                    );
                }
            }
        }
    }

    // 2. Direct row-indexed slicing in take_column_rows for:
    //    - framed FIXED_WIDTH (ZSTD + BOOL)
    //    - unframed BITPACK FIXED_TENSOR (width 17 = LLM tokens)
    //    - unframed depth-1 LIST_VARLEN
    //    - unframed VAR_TENSOR
    //    - unframed TEMPORAL_ARRAY
    let n = 64u32;
    let mut fixed_f = Vec::with_capacity((n as usize) * 8);
    let mut bool_f = Vec::with_capacity(n as usize);
    let mut bp_tokens = Vec::with_capacity((n as usize) * 16 * 4);
    let mut list_offs = vec![0u64];
    let mut list_data = Vec::new();
    let mut vt_offs = vec![0u64];
    let mut vt_shapes = Vec::new();
    let mut vt_data = Vec::new();
    let mut clip_offs = vec![0u64];
    let mut frame_offs = vec![0u64];
    let mut temporal_data = Vec::new();

    for i in 0..n {
        fixed_f.extend_from_slice(&(i as i64 * 13).to_le_bytes());
        bool_f.push((i & 1) as u8);
        for t in 0..16u32 {
            let tok = (i * 1000 + t) & ((1 << 17) - 1);
            bp_tokens.extend_from_slice(&tok.to_le_bytes());
        }
        let cnt = (i % 5) + 1;
        for j in 0..cnt {
            list_data.extend_from_slice(&((i * 10 + j) as i32).to_le_bytes());
        }
        list_offs.push((list_data.len() / 4) as u64);

        let rows_d = (i % 3) + 1;
        vt_shapes.push(rows_d);
        vt_shapes.push(2);
        for j in 0..(rows_d * 2) {
            vt_data.extend_from_slice(&((i as f32) + (j as f32) * 0.25).to_le_bytes());
        }
        vt_offs.push((vt_data.len() / 4) as u64);

        let nf = (i % 4) + 1;
        for f in 0..nf {
            let payload = format!("clip{i}_f{f}");
            temporal_data.extend_from_slice(payload.as_bytes());
            frame_offs.push(temporal_data.len() as u64);
        }
        clip_offs.push((frame_offs.len() - 1) as u64);
    }

    let cols = vec![
        ColumnInput {
            column_id: 0,
            name: "framed_i64".into(),
            payload: ColumnPayload::Scalar {
                logical_type_id: TYPE_I64,
                data: fixed_f,
            },
            validity: None,
            codec_id: CODEC_ZSTD,
            codec_param: 1,
            explicit_group_id: None,
            force_standalone: true,
        },
        ColumnInput {
            column_id: 1,
            name: "framed_bool".into(),
            payload: ColumnPayload::Scalar {
                logical_type_id: TYPE_BOOL,
                data: bool_f,
            },
            validity: None,
            codec_id: CODEC_ZSTD,
            codec_param: 1,
            explicit_group_id: None,
            force_standalone: true,
        },
        ColumnInput {
            column_id: 2,
            name: "bp_toks".into(),
            payload: ColumnPayload::FixedTensor {
                elem_dtype_id: TYPE_U32,
                shape: vec![16],
                data: bp_tokens,
            },
            validity: None,
            codec_id: CODEC_BITPACK,
            codec_param: BitpackParam {
                bit_width: 17,
                zigzag: false,
            }
            .to_wire(),
            explicit_group_id: None,
            force_standalone: true,
        },
        ColumnInput {
            column_id: 3,
            name: "list_i32".into(),
            payload: ColumnPayload::ListVarLen {
                elem_dtype_id: TYPE_I32,
                list_depth: 1,
                offset_levels: vec![list_offs],
                data: list_data,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            explicit_group_id: None,
            force_standalone: true,
        },
        ColumnInput {
            column_id: 4,
            name: "vt_f32".into(),
            payload: ColumnPayload::VarTensor {
                elem_dtype_id: TYPE_F32,
                shape_dims: vec![0, 2],
                row_offsets: vt_offs,
                row_shapes: vt_shapes,
                data: vt_data,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            explicit_group_id: None,
            force_standalone: true,
        },
        ColumnInput {
            column_id: 5,
            name: "clip".into(),
            payload: ColumnPayload::TemporalArray {
                clip_offsets: clip_offs,
                frame_offsets: frame_offs,
                data: temporal_data,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            explicit_group_id: None,
            force_standalone: true,
        },
    ];

    let opts = ChunkWriteOptions {
        max_frame_rows: 8,
        ..ChunkWriteOptions::default()
    };
    let written = write_chunk_to_vec(n, cols, &opts).unwrap();
    let reader = ChunkReaderV2::open_bytes(written.bytes, None).unwrap();
    let pick = [63u32, 0, 17, 9, 42];
    for cname in [
        "framed_i64",
        "framed_bool",
        "bp_toks",
        "list_i32",
        "vt_f32",
        "clip",
    ] {
        let taken1 = reader.take_column_rows(cname, &pick).unwrap();
        // Second call hits cached offsets CRC verification!
        let taken2 = reader.take_column_rows(cname, &pick).unwrap();
        assert_eq!(taken1, taken2);
        let full = reader.read_column(cname).unwrap();
        // Verify exact row parity against single-row takes
        for (pos, &r) in pick.iter().enumerate() {
            let single = reader.take_column_rows(cname, &[r]).unwrap();
            assert_eq!(single.num_rows, 1);
            match (&taken1.values, &single.values) {
                (
                    DecodedValues::Fixed {
                        row_byte_width: w,
                        data: d_all,
                        ..
                    },
                    DecodedValues::Fixed { data: d_one, .. },
                ) => {
                    assert_eq!(&d_all[pos * *w..(pos + 1) * *w], d_one.as_slice());
                }
                (
                    DecodedValues::ListVarLen {
                        offset_levels: l_all,
                        data: d_all,
                        ..
                    },
                    DecodedValues::ListVarLen {
                        offset_levels: l_one,
                        data: d_one,
                        ..
                    },
                ) => {
                    let s = l_all[0][pos] as usize * 4;
                    let e = l_all[0][pos + 1] as usize * 4;
                    assert_eq!(&d_all[s..e], d_one.as_slice());
                    assert_eq!(l_one[0][1] - l_one[0][0], l_all[0][pos + 1] - l_all[0][pos]);
                }
                (
                    DecodedValues::VarTensor {
                        row_offsets: o_all,
                        row_shapes: sh_all,
                        data: d_all,
                        ..
                    },
                    DecodedValues::VarTensor {
                        row_shapes: sh_one,
                        data: d_one,
                        ..
                    },
                ) => {
                    let s = o_all[pos] as usize * 4;
                    let e = o_all[pos + 1] as usize * 4;
                    assert_eq!(&d_all[s..e], d_one.as_slice());
                    assert_eq!(&sh_all[pos * 2..(pos + 1) * 2], sh_one.as_slice());
                }
                (
                    DecodedValues::TemporalArray {
                        clip_offsets: c_all,
                        frame_offsets: f_all,
                        data: d_all,
                    },
                    DecodedValues::TemporalArray {
                        clip_offsets: c_one,
                        frame_offsets: f_one,
                        data: d_one,
                    },
                ) => {
                    let fc_s = c_all[pos] as usize;
                    let fc_e = c_all[pos + 1] as usize;
                    assert_eq!(fc_e - fc_s, c_one[1] as usize);
                    let b_s = f_all[fc_s] as usize;
                    let b_e = f_all[fc_e] as usize;
                    assert_eq!(&d_all[b_s..b_e], d_one.as_slice());
                    assert_eq!(f_one.len() - 1, fc_e - fc_s);
                }
                _ => panic!("mismatched decoded variants for {cname}"),
            }
        }
        assert_eq!(full.num_rows, n as usize);
    }
}

#[cfg(feature = "cloud")]
fn walkdir_ldcb(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|s| s.to_str()) == Some("ldcb") {
                    out.push(p);
                }
            }
        }
    }
    out
}
