//! Comprehensive Rust unit & conformance tests for LDV2 Contracts 1, 2, and 3 (Rev 10).

use std::collections::HashMap;

use roaring::RoaringBitmap;

use crate::ldv2::codecs::{
    bitpack_decode, bitpack_encode, choose_bitpack_param, zone_map_can_prune, BitpackParam,
    SimpleZoneOp, ZoneMapStats, ZonePredicate, ZoneValue,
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
fn test_exact_1056_byte_worked_example_contract1_sec5() {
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
            align_4k: false,
        },
    ];

    let mut opts = ChunkWriteOptions::default();
    opts.chunk_uuid = Some([0x42; 16]);
    opts.enable_stripe_crcs = false;
    let written = write_chunk_to_vec(3, cols, &opts).expect("write worked example");

    // Exact byte-for-byte Contract 1 §5 Rev 10 verification!
    // Header(64) + Group0(64) + Caption[val(64)+offs(64)+data(64)] = 320B;
    // Footer = 672B (64B hdr + 32B strtab + 1*80B group + 3*176B cols - 32B overlap);
    // Trailer = 16B -> Total = 1008B.
    assert_eq!(
        written.bytes.len(),
        1008,
        "exact 1008B Rev 10 worked example size"
    );
    assert_eq!(written.footer_off, 320);
    assert_eq!(written.footer_len, 672);
    assert_eq!(&written.bytes[0..4], b"LDV2");
    assert_eq!(&written.bytes[1004..1008], b"2VDL");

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
                align_4k: false,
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
            width: 1920,
            height: 1080,
            timescale: 90_000,
            track_id: 1,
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
            content_type_id: 1,
            media_flags: 0,
            reserved_u32: 0,
            blake3_64: 0x0102_0304_0506_0708,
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
            version_id_idx: b.version_id_idx,
            etag_hint64: b.etag_hint64,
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
                align_4k: false,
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
                align_4k: false,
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
                align_4k: false,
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
                align_4k: false,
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
                align_4k: false,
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
                align_4k: false,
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
                align_4k: false,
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
                align_4k: false,
            },
        ];

        let mut opts = ChunkWriteOptions::default();
        opts.align_4k = true;
        opts.enable_stripe_crcs = !encrypted;
        opts.max_frame_rows = 12;
        opts.group_codecs = vec![(0, CODEC_LZ4, 0)];
        opts.pytree_spec = Some(r#"{"kind":"dict"}"#.into());
        opts.blob_ref_tables = Some(tables.clone());
        opts.extra_tlvs = vec![(0x9999, 0, b"future-optional".to_vec())];
        opts.encryption = if encrypted { Some((7, dek)) } else { None };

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
            let param = BitpackParam {
                bit_width,
                zigzag,
                for_mode: false,
            };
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
    // Verify i32::MIN selects constant/FOR or bit_width == 32 for 2-element full-span range
    let min_bytes = i32::MIN.to_le_bytes();
    assert_eq!(
        choose_bitpack_param(TYPE_I32, &min_bytes).unwrap(),
        Some(BitpackParam {
            bit_width: 0,
            zigzag: false,
            for_mode: true,
        })
    );
    let full_span_i32 = [i32::MIN.to_le_bytes(), i32::MAX.to_le_bytes()].concat();
    assert_eq!(
        choose_bitpack_param(TYPE_I32, &full_span_i32).unwrap(),
        Some(BitpackParam {
            bit_width: 32,
            zigzag: true,
            for_mode: false,
        })
    );
    // A 2-element i64 spanning >= 2^63 returns None (falls back to NONE/LZ4)
    let big_i64 = [i64::MIN.to_le_bytes(), i64::MAX.to_le_bytes()].concat();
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
    assert!(!zone_map_can_prune(
        TYPE_F32,
        &zm,
        ZonePredicate::Eq(ZoneValue::F64(0.0))
    ));
    assert!(zone_map_can_prune(
        TYPE_F32,
        &zm,
        ZonePredicate::Gt(ZoneValue::F64(1.0))
    ));

    // 2. Negated predicate with HAS_NAN must NEVER prune
    let zm_nan = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP | COL_FLAG_ZONE_HAS_NAN,
        ..zm
    };
    assert!(!zone_map_can_prune(
        TYPE_F32,
        &zm_nan,
        ZonePredicate::Not(SimpleZoneOp::Gt(ZoneValue::F64(100.0)))
    ));

    // 3. U64 > 2^53: f64 predicate MUST NOT prune (precision guard), whereas typed ZoneValue::U64 DOES prune losslessly!
    let big: u64 = (1u64 << 53) + 7;
    let zm_u64 = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP,
        min: big.to_le_bytes(),
        max: big.to_le_bytes(),
    };
    assert!(!zone_map_can_prune(
        TYPE_U64,
        &zm_u64,
        ZonePredicate::Eq(ZoneValue::F64((big + 1) as f64))
    ));
    assert!(zone_map_can_prune(
        TYPE_U64,
        &zm_u64,
        ZonePredicate::Eq(ZoneValue::U64(big + 1))
    ));
    assert!(!zone_map_can_prune(
        TYPE_U64,
        &zm_u64,
        ZonePredicate::Eq(ZoneValue::U64(big))
    ));
}

#[test]
fn test_contract2_ldsm_ldpg_299_chunks_and_ldsv() {
    // 1. Verify exact Contract 2 §4.2 Rev 10 page sizing math:
    //    104B ChunkDirHeader + 6*112B DirSpanEntry + 4*24B ZoneMapEntry = 872 B/chunk -> 299 chunks -> 261,996 B!
    assert_eq!(compute_chunks_per_page(872), 299);
    let mut entries = Vec::with_capacity(299);
    for i in 0..299u32 {
        let mut uuid = [0u8; 16];
        uuid[0..4].copy_from_slice(&i.to_le_bytes());
        entries.push(BaseChunkDirEntry {
            header: ChunkDirHeader {
                chunk_uuid: uuid,
                footer_auth_or_blake3: [0x55; 32],
                schema_fingerprint: 0xDEAD_BEEF,
                chunk_bytes: 64 * 1024 * 1024,
                footer_off: 64 * 1024 * 1024 - 1024,
                num_rows: 1000,
                key_id: 0,
                footer_len: 1008,
                footer_crc32c: 0x1234_5678,
                span_count: 6,
                zone_map_count: 4,
                format_major: FORMAT_MAJOR,
                file_flags: 0,
                reserved: 0,
            },
            spans: vec![DirSpanEntry::default(); 6],
            zone_maps: vec![ZoneMapEntry::default(); 4],
        });
    }
    let (page_bytes, page_hash) = encode_base_dir_page(&entries).expect("encode 299-chunk LDPG");
    assert_eq!(
        page_bytes.len(),
        261_996,
        "exact Contract 2 §4.2 Rev 10 verified 261,996 B page size!"
    );
    assert!(page_bytes.len() <= TARGET_DIR_PAGE_BYTES);
    match decode_dir_page(&page_bytes).expect("decode LDPG") {
        DecodedDirPage::Base { header, entries: d } => {
            assert_eq!(header.chunk_count, 299);
            assert_eq!(header.total_rows, 299_000);
            assert_eq!(d.len(), 299);
        }
        _ => panic!("expected base dir page"),
    }

    // 2. Verify non-zero inter-gap padding in LDPG is rejected!
    // Use 2 entries: 64 + 3*4 = 76 -> align8 = 80 -> bytes [76..80] are inter-gap pad!
    let (small_page, _) = encode_base_dir_page(&entries[..2]).expect("encode 2-chunk LDPG");
    let mut bad_pad = small_page.clone();
    bad_pad[77] = 0xFF;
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
            total_rows: 299_000,
            total_chunks: 299,
            next_column_id: 9,
            total_base_bytes: 299u64 * 64 * 1024 * 1024,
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
            page_row_prefix: vec![0, 299_000],
            page_chunk_prefix: vec![0, 299],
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
        deletion_vector: None,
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
        ZonePredicate::Eq(ZoneValue::I64(0))
    ));
    assert!(!zone_map_can_prune(
        TYPE_BOOL,
        &bool_stats,
        ZonePredicate::Eq(ZoneValue::I64(1))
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
        align_4k: false,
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
        align_4k: false,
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
    let not_eq5 = ZonePredicate::Not(SimpleZoneOp::Eq(ZoneValue::I64(5)));
    assert!(
        zone_map_can_prune(TYPE_I64, &all_null_zm, ZonePredicate::Eq(ZoneValue::I64(5))),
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
            align_4k: false,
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
            align_4k: false,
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
                align_4k: false,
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
                align_4k: false,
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
            codec_id: CODEC_NONE,
            codec_param: 0,
            explicit_group_id: Some(0),
            force_standalone: false,
            align_4k: false,
        });
        cols.push(ColumnInput {
            column_id: 3,
            name: "b".into(),
            payload: ColumnPayload::Scalar {
                logical_type_id: TYPE_I64,
                data: lbl_b,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            explicit_group_id: Some(0),
            force_standalone: false,
            align_4k: false,
        });

        let dek = [0x42u8; 32];
        let mut opts = ChunkWriteOptions::default();
        opts.max_frame_rows = 512;
        opts.max_frame_uncompressed_bytes = 32 * 1024;
        opts.group_codecs = vec![(0, CODEC_ZSTD, 1)];
        opts.encryption = if encrypted { Some((7, dek)) } else { None };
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
            align_4k: false,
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
            align_4k: false,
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
            for_mode: false,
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
            align_4k: false,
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
            align_4k: false,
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
                for_mode: false,
            }
            .to_wire(),
            explicit_group_id: None,
            force_standalone: true,
            align_4k: false,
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
            align_4k: false,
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
            align_4k: false,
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
            align_4k: false,
        },
    ];

    let mut opts = ChunkWriteOptions::default();
    opts.max_frame_rows = 8;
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

#[test]
fn test_rev10_forward_compat_and_incompat_flags() {
    // 1. Contract 1 (.ld2): v1.0 strict rejects non-zero reserved bytes; v1.1 tolerates
    //    unknown compat flags & reserved bytes when min_reader_ver <= 0x0100, and rejects
    //    unknown incompat flags or min_reader_ver > 0x0100.
    let cols = vec![ColumnInput::scalar(
        0,
        "x",
        TYPE_I32,
        i32s_to_bytes(&[1, 2, 3, 4]),
    )];
    let w = write_chunk_to_vec(4, cols, &ChunkWriteOptions::default()).unwrap();

    // Strict v1.0: non-zero reserved byte in header (offset 40..60) must FAIL.
    let mut strict_bad = w.bytes.clone();
    strict_bad[52] = 0xAA;
    let crc = crc32c::crc32c(&strict_bad[0..60]);
    strict_bad[60..64].copy_from_slice(&crc.to_le_bytes());
    assert!(
        ChunkReaderV2::open_bytes(strict_bad, None).is_err(),
        "v1.0 strict must reject non-zero header reserved byte"
    );

    // v1.1 (format_minor = 1, min_reader_ver = 0x0100): unknown compat flag (bit 12 in u16 flags at [10..12])
    // + non-zero reserved byte in header MUST BE ACCEPTED!
    let mut v11_ok = w.bytes.clone();
    v11_ok[6..8].copy_from_slice(&1u16.to_le_bytes()); // format_minor = 1
    let mut flags = u16::from_le_bytes(v11_ok[10..12].try_into().unwrap());
    flags |= 1u16 << 12; // unknown compat flag in bits 8..15
    v11_ok[10..12].copy_from_slice(&flags.to_le_bytes());
    v11_ok[52] = 0xAA; // v1.1 extension byte in previously reserved slot
    let crc = crc32c::crc32c(&v11_ok[0..60]);
    v11_ok[60..64].copy_from_slice(&crc.to_le_bytes());
    let r = ChunkReaderV2::open_bytes(v11_ok, None)
        .expect("v1.1 compat flag + reserved byte must be tolerated by v1.0 reader");
    assert_eq!(r.header.format_minor, 1);

    // v1.1 with unknown INCOMPAT flag (bit 7 in u16 flags at [10..12]) MUST FAIL!
    let mut v11_incompat = w.bytes.clone();
    v11_incompat[6..8].copy_from_slice(&1u16.to_le_bytes());
    let mut flags = u16::from_le_bytes(v11_incompat[10..12].try_into().unwrap());
    flags |= 1u16 << 7; // unknown incompat bit in bits 0..7
    v11_incompat[10..12].copy_from_slice(&flags.to_le_bytes());
    let crc = crc32c::crc32c(&v11_incompat[0..60]);
    v11_incompat[60..64].copy_from_slice(&crc.to_le_bytes());
    assert!(
        ChunkReaderV2::open_bytes(v11_incompat, None).is_err(),
        "unknown incompat flag must be rejected"
    );

    // min_reader_ver = 0x0101 (v1.1 required, at [8..10]) MUST FAIL on v1.0 reader!
    let mut v11_req = w.bytes.clone();
    v11_req[6..8].copy_from_slice(&1u16.to_le_bytes());
    v11_req[8..10].copy_from_slice(&0x0101u16.to_le_bytes()); // min_reader_ver = 1.1
    let crc = crc32c::crc32c(&v11_req[0..60]);
    v11_req[60..64].copy_from_slice(&crc.to_le_bytes());
    assert!(
        ChunkReaderV2::open_bytes(v11_req, None).is_err(),
        "min_reader_ver > 0x0100 must be rejected"
    );

    // 2. Contract 2 (LDPG): forward-compat v1.1 with compat flag tolerated; min_reader_ver > 0x0100 rejected
    let entry = build_base_chunk_dir_entry(&w).unwrap();
    let (ldpg, _) = encode_base_dir_page(&[entry]).unwrap();
    let mut ldpg_v11 = ldpg.clone();
    ldpg_v11[6..8].copy_from_slice(&1u16.to_le_bytes()); // format_minor = 1
    let mut pflags = u16::from_le_bytes(ldpg_v11[10..12].try_into().unwrap());
    pflags |= 1u16 << 12; // unknown compat flag in bits 8..15
    ldpg_v11[10..12].copy_from_slice(&pflags.to_le_bytes());
    let hcrc = crc32c::crc32c(&ldpg_v11[0..60]);
    ldpg_v11[60..64].copy_from_slice(&hcrc.to_le_bytes());
    let plen = ldpg_v11.len();
    let pcrc = crc32c::crc32c(&ldpg_v11[..plen - 4]);
    ldpg_v11[plen - 4..].copy_from_slice(&pcrc.to_le_bytes());
    assert!(decode_dir_page(&ldpg_v11).is_ok());

    let mut ldpg_incompat = ldpg.clone();
    ldpg_incompat[8..10].copy_from_slice(&0x0102u16.to_le_bytes()); // min_reader_ver = 1.2
    let hcrc2 = crc32c::crc32c(&ldpg_incompat[0..60]);
    ldpg_incompat[60..64].copy_from_slice(&hcrc2.to_le_bytes());
    let pcrc2 = crc32c::crc32c(&ldpg_incompat[..plen - 4]);
    ldpg_incompat[plen - 4..].copy_from_slice(&pcrc2.to_le_bytes());
    assert!(decode_dir_page(&ldpg_incompat).is_err());
}

#[test]
fn test_rev10_bitpack_for_constant_63bit_and_adaptive_codec() {
    // 1. Frame-of-Reference (FOR) on nanosecond timestamps (huge base, small deltas)
    let base_ns: i64 = 1_775_000_000_000_000_000;
    let count = 300usize; // crosses multiple 128-element SIMD-BP128 blocks + tail
    let mut ts_raw = Vec::with_capacity(count * 8);
    for i in 0..count {
        let v = base_ns + (i as i64) * 1_000 + ((i * 7) % 13) as i64;
        ts_raw.extend_from_slice(&v.to_le_bytes());
    }
    let ts_param = choose_bitpack_param(TYPE_TIMESTAMP_NS, &ts_raw)
        .unwrap()
        .expect("timestamp should select FOR bitpack");
    assert!(ts_param.for_mode, "timestamps must use FOR mode");
    assert!(
        ts_param.bit_width <= 20,
        "delta width must be small, got {}",
        ts_param.bit_width
    );
    let ts_enc = bitpack_encode(TYPE_TIMESTAMP_NS, ts_param, &ts_raw).unwrap();
    assert!(
        ts_enc.len() < ts_raw.len() / 2,
        "FOR should compress timestamps >2x"
    );
    let ts_dec = bitpack_decode(TYPE_TIMESTAMP_NS, ts_param, &ts_enc, count).unwrap();
    assert_eq!(ts_dec, ts_raw);

    // 2. w=0 Constant mode (FOR with bit_width = 0 -> 8 bytes for 1000 rows!)
    let const_raw: Vec<u8> = std::iter::repeat_n((-42_000_000_000i64).to_le_bytes(), 1000)
        .flatten()
        .collect();
    let const_param = choose_bitpack_param(TYPE_I64, &const_raw)
        .unwrap()
        .expect("constant i64 should bitpack");
    assert_eq!(
        const_param,
        BitpackParam {
            bit_width: 0,
            zigzag: false,
            for_mode: true
        }
    );
    let const_enc = bitpack_encode(TYPE_I64, const_param, &const_raw).unwrap();
    assert_eq!(
        const_enc.len(),
        8,
        "w=0 FOR constant mode must be 8 bytes total"
    );
    let const_dec = bitpack_decode(TYPE_I64, const_param, &const_enc, 1000).unwrap();
    assert_eq!(const_dec, const_raw);

    // 3. Large 48-bit & 63-bit unsigned FOR deltas across SIMD-BP128 blocks
    let mut wide_raw = Vec::with_capacity(259 * 8);
    let wide_base = 1u64 << 60;
    for i in 0..259u64 {
        let v = wide_base + (i * ((1u64 << 40) + 17));
        wide_raw.extend_from_slice(&v.to_le_bytes());
    }
    let wide_param = choose_bitpack_param(TYPE_U64, &wide_raw)
        .unwrap()
        .expect("48-bit FOR must be chosen");
    assert!(wide_param.for_mode);
    assert!(wide_param.bit_width > 32 && wide_param.bit_width <= 63);
    let wide_enc = bitpack_encode(TYPE_U64, wide_param, &wide_raw).unwrap();
    let wide_dec = bitpack_decode(TYPE_U64, wide_param, &wide_enc, 259).unwrap();
    assert_eq!(wide_dec, wide_raw);

    // 4. CODEC_ADAPTIVE end-to-end in writer + reader
    let rep_strings: Vec<Vec<u8>> = (0..128)
        .map(|i| {
            format!(
                "highly-repetitive-text-prefix-{:04}-{}",
                i,
                "abcdef".repeat(32)
            )
            .into_bytes()
        })
        .collect();
    let mut offsets = vec![0u64];
    let mut data = Vec::new();
    for s in &rep_strings {
        data.extend_from_slice(s);
        offsets.push(data.len() as u64);
    }
    let cols = vec![
        ColumnInput::scalar(0, "ts", TYPE_TIMESTAMP_NS, ts_raw[..128 * 8].to_vec())
            .with_codec(CODEC_ADAPTIVE, 0)
            .standalone(),
        ColumnInput {
            column_id: 1,
            name: "rep_txt".into(),
            payload: ColumnPayload::VarLen {
                is_utf8: true,
                offsets,
                data: data.clone(),
            },
            validity: None,
            codec_id: CODEC_ADAPTIVE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
    ];
    let w = write_chunk_to_vec(128, cols, &ChunkWriteOptions::default()).unwrap();
    assert_eq!(w.columns[0].codec_id, CODEC_ADAPTIVE);
    assert_eq!(w.columns[1].codec_id, CODEC_ADAPTIVE);
    assert!(
        w.columns[0].data_len < (128 * 8) / 2,
        "adaptive BITPACK FOR should compress timestamps >2x (data_len={})",
        w.columns[0].data_len
    );
    assert!(
        w.columns[1].data_len < (data.len() as u64) / 4,
        "adaptive ZSTD should compress repetitive text >4x (data_len={}, raw={})",
        w.columns[1].data_len,
        data.len()
    );
    let r = ChunkReaderV2::open_bytes(w.bytes, None).unwrap();
    r.verify(true).unwrap();
    match r.read_column("ts").unwrap().values {
        DecodedValues::Fixed { data: d, .. } => assert_eq!(d, &ts_raw[..128 * 8]),
        _ => panic!("wrong variant"),
    }
    match r.read_column("rep_txt").unwrap().values {
        DecodedValues::VarLen { data: d, .. } => assert_eq!(d, data),
        _ => panic!("wrong variant"),
    }
}

#[test]
fn test_rev10_subbyte_4bit_and_2026_ai_dtypes_and_fp8_zonemaps() {
    let n = 16u32;
    // Odd-element FixedTensor: shape [3, 5] = 15 FP4 elements/row -> ceil(15/2) = 8 bytes/row
    assert_eq!(tensor_row_byte_width(TYPE_FP4_E2M1, 15), Some(8));
    assert_eq!(tensor_row_byte_width(TYPE_INT4, 16), Some(8));
    assert_eq!(tensor_row_byte_width(TYPE_UINT4, 1), Some(1));
    assert_eq!(tensor_row_byte_width(TYPE_FP8_E8M0, 4), Some(4));
    assert_eq!(tensor_row_byte_width(TYPE_COMPLEX64, 4), Some(32));
    assert_eq!(tensor_row_byte_width(TYPE_COMPLEX128, 4), Some(64));

    let fp4_fixed_data: Vec<u8> = (0..(n as usize * 8)).map(|i| (i * 17) as u8).collect();
    // VarTensor with FP4_E2M1: even element counts per row (packed contiguous across rows: byte_off = elem_off / 2)
    let mut vt_offs = vec![0u64];
    let mut vt_shapes = Vec::new();
    let mut vt_data = Vec::new();
    for i in 0..n {
        let len = ((i % 4) + 1) * 2; // 2, 4, 6, 8 elements -> 1, 2, 3, 4 bytes
        vt_shapes.push(len);
        let row_bytes = (len as usize) / 2;
        vt_offs.push(*vt_offs.last().unwrap() + len as u64);
        vt_data.extend(std::iter::repeat_n((i as u8) ^ 0x5A, row_bytes));
    }

    // FP8_E4M3FN scalar column: 0x38 = +1.0, 0x40 = +2.0 in IEEE/OCP FP8 E4M3FN
    let fp8_scalars: Vec<u8> = (0..n)
        .map(|i| if i % 2 == 0 { 0x38 } else { 0x40 })
        .collect();
    let c64_data: Vec<u8> = (0..(n as usize * 8)).map(|i| (i & 0xFF) as u8).collect();

    let cols = vec![
        ColumnInput {
            column_id: 0,
            name: "fp4_weights".into(),
            payload: ColumnPayload::FixedTensor {
                elem_dtype_id: TYPE_FP4_E2M1,
                shape: vec![3, 5],
                data: fp4_fixed_data.clone(),
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: true,
        },
        ColumnInput {
            column_id: 1,
            name: "fp4_var".into(),
            payload: ColumnPayload::VarTensor {
                elem_dtype_id: TYPE_FP4_E2M1,
                shape_dims: vec![0],
                row_offsets: vt_offs.clone(),
                row_shapes: vt_shapes.clone(),
                data: vt_data.clone(),
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
        ColumnInput::scalar(2, "fp8_val", TYPE_FP8_E4M3FN, fp8_scalars.clone()).standalone(),
        ColumnInput::scalar(3, "c64_val", TYPE_COMPLEX64, c64_data.clone()).standalone(),
    ];

    let mut opts = ChunkWriteOptions::default();
    opts.stripe_shift = Some(0); // inline single whole-region CRC32C!
    opts.enable_stripe_crcs = true;
    let w = write_chunk_to_vec(n, cols, &opts).unwrap();
    // Verify per-column align_4k honored!
    assert_eq!(
        w.columns[0].region_off % 4096,
        0,
        "align_4k column must be 4096B-aligned"
    );
    assert_ne!(w.columns[0].flags & COL_FLAG_ALIGN_4K, 0);
    // Verify total_elements & uncompressed_bytes metadata populated!
    assert_eq!(w.columns[0].total_elements, (n as u64) * 15);
    assert_eq!(w.columns[0].uncompressed_bytes, (n as u64) * 8);
    assert_eq!(w.columns[1].total_elements, *vt_offs.last().unwrap());
    assert_eq!(w.columns[1].uncompressed_bytes, vt_data.len() as u64);
    assert_eq!(w.columns[0].stripe_shift, 0);

    // Verify FP8 ZoneMap populated & prunes cleanly!
    let fp8_desc = &w.columns[2];
    assert_ne!(fp8_desc.flags & COL_FLAG_HAS_ZONE_MAP, 0);
    let fp8_zm = ZoneMapStats {
        flags: fp8_desc.flags,
        min: fp8_desc.zone_min,
        max: fp8_desc.zone_max,
    };
    assert!(zone_map_can_prune(
        TYPE_FP8_E4M3FN,
        &fp8_zm,
        ZonePredicate::Gt(ZoneValue::F64(5.0))
    ));
    assert!(!zone_map_can_prune(
        TYPE_FP8_E4M3FN,
        &fp8_zm,
        ZonePredicate::Eq(ZoneValue::F64(1.0))
    ));

    let r = ChunkReaderV2::open_bytes(w.bytes, None).unwrap();
    r.verify(true).unwrap();
    match r.read_column("fp4_weights").unwrap().values {
        DecodedValues::Fixed {
            data,
            row_byte_width,
            ..
        } => {
            assert_eq!(row_byte_width, 8);
            assert_eq!(data, fp4_fixed_data);
        }
        _ => panic!("wrong variant"),
    }
    match r.read_column("fp4_var").unwrap().values {
        DecodedValues::VarTensor {
            row_offsets,
            row_shapes,
            data,
            ..
        } => {
            assert_eq!(row_offsets, vt_offs);
            assert_eq!(row_shapes, vt_shapes);
            assert_eq!(data, vt_data);
        }
        _ => panic!("wrong variant"),
    }
    let taken = r.take_column_rows("fp4_var", &[15, 0, 3]).unwrap();
    match taken.values {
        DecodedValues::VarTensor { row_shapes, .. } => {
            assert_eq!(row_shapes, vec![vt_shapes[15], vt_shapes[0], vt_shapes[3]]);
        }
        _ => panic!("wrong variant"),
    }
}

#[cfg(feature = "cloud")]
#[test]
fn test_rev10_zero_footer_1rtt_2rtt_and_merkle_identity_and_omit_spans() {
    use crate::ldv2::store::Ldv2Store;

    let n = 128u32;
    let mut img_offs = vec![0u64];
    let mut img_data = Vec::new();
    let mut labels = Vec::with_capacity((n as usize) * 4);
    let mut scores = Vec::with_capacity((n as usize) * 4);
    // Make chunk > 4 MiB (128 * 40 KiB = 5.12 MiB) so range planner stays in sparse range mode
    // instead of collapsing small chunks to a single whole-object GET.
    for i in 0..n {
        let payload = vec![(i & 0xFF) as u8; 40_960];
        img_data.extend_from_slice(&payload);
        img_offs.push(img_data.len() as u64);
        labels.extend_from_slice(&(i as i32 * 3).to_le_bytes());
        scores.extend_from_slice(&(i as f32 * 0.5).to_le_bytes());
    }
    let cols = vec![
        ColumnInput::scalar(0, "label", TYPE_I32, labels.clone()),
        ColumnInput::scalar(1, "score", TYPE_F32, scores.clone()),
        ColumnInput {
            column_id: 2,
            name: "image".into(),
            payload: ColumnPayload::VarLen {
                is_utf8: false,
                offsets: img_offs.clone(),
                data: img_data.clone(),
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
    ];
    let w = write_chunk_to_vec(n, cols, &ChunkWriteOptions::default()).unwrap();
    let entry = build_base_chunk_dir_entry(&w).unwrap();

    let uri = format!(
        "memory://rev10-zero-footer-{}",
        uuid_to_hex(&generate_uuid_v4().unwrap())
    );
    let store = Ldv2Store::open(&uri, &HashMap::new(), true, None).unwrap();
    store
        .put("chunks/aa/c0.ld2", w.bytes.clone(), false)
        .unwrap();

    let meta = crate::ldv2::reader::DirChunkMeta::from(&entry.header);
    let specs = vec![
        crate::ldv2::reader::DirColumnSpec {
            file_local_column_id: 0,
            name: "label".into(),
            logical_type_id: TYPE_I32,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: Some(w.columns[0].group_id as u32),
            group_field_off: w.columns[0].group_field_off,
            byte_width: 4,
        },
        crate::ldv2::reader::DirColumnSpec {
            file_local_column_id: 2,
            name: "image".into(),
            logical_type_id: TYPE_BINARY,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 0,
        },
    ];

    // 1. Full column zero-Footer read (fetches only spans, 0 Footer bytes!)
    let (full_cols, full_bytes, _reqs) = store
        .read_chunk_columns_zero_footer(
            "chunks/aa/c0.ld2",
            "c0-zf-full",
            &meta,
            &entry.spans,
            &specs[..1], // only "label" -> skips 512 KiB image column AND Footer!
            None,
            None,
            false,
        )
        .unwrap();
    assert!(
        full_bytes < 4096,
        "zero-footer label-only read should fetch <4 KiB (got {full_bytes})"
    );
    match &full_cols[0].values {
        DecodedValues::Fixed { data, .. } => assert_eq!(data, &labels),
        _ => panic!("wrong variant"),
    }

    // 2. Sparse random row take (2 RTTs, zero Footer!) on VarLen "image" + packed "label"
    let pick = [127u32, 3, 64];
    let (sparse_cols, sparse_bytes, _reqs2) = store
        .read_chunk_columns_zero_footer(
            "chunks/aa/c0.ld2",
            "c0-zf-sparse",
            &meta,
            &entry.spans,
            &specs,
            Some(&pick),
            None,
            false,
        )
        .unwrap();
    assert!(
        sparse_bytes < 1024 * 1024,
        "2-RTT striped sparse take of 3 x 40 KiB images (3 x 256 KiB stripes) should fetch < 1 MiB vs 5.1 MiB chunk (got {sparse_bytes})"
    );
    match &sparse_cols[1].values {
        DecodedValues::VarLen { offsets, data, .. } => {
            assert_eq!(offsets, &[0, 40_960, 81_920, 122_880]);
            assert_eq!(data[0], 127);
            assert_eq!(data[40_960], 3);
            assert_eq!(data[81_920], 64);
        }
        _ => panic!("wrong variant"),
    }

    // 3. Merkle identity verification (D12): valid passes, mismatched UUID or footer_auth_or_blake3 rejects!
    assert!(store
        .open_chunk_reader_remote_verified(
            "chunks/aa/c0.ld2",
            "c0",
            None,
            false,
            Some((entry.header.chunk_uuid, entry.header.footer_auth_or_blake3)),
        )
        .is_ok());
    let mut wrong_hash = entry.header.footer_auth_or_blake3;
    wrong_hash[0] ^= 0xFF;
    assert!(
        store
            .open_chunk_reader_remote_verified(
                "chunks/aa/c0.ld2",
                "c0",
                None,
                false,
                Some((entry.header.chunk_uuid, wrong_hash)),
            )
            .is_err(),
        "forged footer_auth_or_blake3 must be rejected!"
    );

    // 4. DIR_PAGE_FLAG_OMIT_SPANS strips spans cleanly when column_count > 64
    let (compact_page, _) = encode_base_dir_page_opts(std::slice::from_ref(&entry), true).unwrap();
    let (full_page, _) = encode_base_dir_page_opts(std::slice::from_ref(&entry), false).unwrap();
    assert!(compact_page.len() < full_page.len());
    match decode_dir_page(&compact_page).unwrap() {
        DecodedDirPage::Base { header, entries } => {
            assert_ne!(header.flags & DIR_PAGE_FLAG_OMIT_SPANS, 0);
            assert!(entries[0].spans.is_empty());
        }
        _ => panic!("expected base dir page"),
    }
}

#[test]
fn test_rev10_ldsv_weights_codecs_and_forged_weight_sum_rejection() {
    let mut bm = RoaringBitmap::new();
    for i in [0u32, 2, 5, 11, 20, 31] {
        bm.insert(i);
    }
    let weights = vec![1.0f32, 2.5, 0.5, 4.0, 1.5, 0.5];
    let uniform = vec![2.0f32; 6];

    for (codec, wvec, tol) in [
        (LDSV_WEIGHTS_F32, &weights, 1e-6f32),
        (LDSV_WEIGHTS_F16, &weights, 1e-3f32),
        (LDSV_WEIGHTS_UNIFORM_F32, &uniform, 1e-6f32),
        (LDSV_WEIGHTS_ZSTD_F32, &weights, 1e-6f32),
    ] {
        let (bytes, hash) = encode_ldsv_page_with_codec(
            &[ChunkSelectionInput {
                chunk_uuid: [0x33; 16],
                bitmap: bm.clone(),
                weights: Some(wvec.clone()),
            }],
            true,
            codec,
        )
        .unwrap();
        assert_eq!(hash, blake3_256(&bytes));
        let dec = decode_ldsv_page(&bytes, None).unwrap();
        assert_eq!(dec.header.weights_codec, codec);
        assert_eq!(dec.chunks.len(), 1);
        let got_w = dec.chunks[0].weights.as_ref().unwrap();
        assert_eq!(got_w.len(), wvec.len());
        for (a, b) in got_w.iter().zip(wvec.iter()) {
            assert!((a - b).abs() <= tol, "codec {codec}: {a} != {b}");
        }
        let expected_sum: f64 = wvec.iter().map(|&v| v as f64).sum();
        assert!((dec.header.total_weight_sum - expected_sum).abs() <= 1e-2);
    }

    // Tamper total_weight_sum in header (offset 32..40) with valid recomputed header + page CRC32C -> MUST REJECT!
    let (mut forged, _) = encode_ldsv_page_with_codec(
        &[ChunkSelectionInput {
            chunk_uuid: [0x33; 16],
            bitmap: bm,
            weights: Some(weights),
        }],
        true,
        LDSV_WEIGHTS_F32,
    )
    .unwrap();
    forged[32..40].copy_from_slice(&9999.0f64.to_le_bytes());
    let hdr_crc = crc32c::crc32c(&forged[..60]);
    forged[60..64].copy_from_slice(&hdr_crc.to_le_bytes());
    let len = forged.len();
    let new_crc = crc32c::crc32c(&forged[..len - 4]);
    forged[len - 4..].copy_from_slice(&new_crc.to_le_bytes());
    let err = decode_ldsv_page(&forged, None).unwrap_err();
    assert!(
        matches!(err, Ldv2Error::Corruption(ref msg) if msg.contains("total_weight_sum")),
        "expected Corruption mentioning total_weight_sum, got {err:?}"
    );

    // Also verify HTTP Date RFC 7231 parser (D10)!
    #[cfg(feature = "cloud")]
    {
        let parsed = crate::ldv2::store::CloudObjectStore::parse_http_date_unix_ms(
            "Sun, 06 Nov 1994 08:49:37 GMT",
        );
        assert_eq!(parsed, Some(784_111_777_000));
    }
}

#[test]
fn test_s_tier_per_stripe_verify_direct_decode_and_cache_self_heal() {
    // 1. Per-stripe CRC32C verification on sparse take() + full-read corruption detection.
    // Build a 1 MiB standalone fixed-width column (>= 8 stripes at 128 KiB) + varlen column.
    let n_rows = 131_072usize;
    let mut fixed_bytes = Vec::with_capacity(n_rows * 8);
    let mut vl_offsets = Vec::with_capacity(n_rows + 1);
    let mut vl_data = Vec::with_capacity(n_rows * 12);
    vl_offsets.push(0u64);
    for i in 0..n_rows {
        fixed_bytes.extend_from_slice(&(i as i64).to_le_bytes());
        let s = format!("row-{i:08}");
        vl_data.extend_from_slice(s.as_bytes());
        vl_offsets.push(vl_data.len() as u64);
    }
    let cols = vec![
        ColumnInput {
            column_id: 0,
            name: "id".to_string(),
            payload: ColumnPayload::Scalar {
                logical_type_id: TYPE_I64,
                data: fixed_bytes.clone(),
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
        ColumnInput {
            column_id: 1,
            name: "txt".to_string(),
            payload: ColumnPayload::VarLen {
                is_utf8: true,
                offsets: vl_offsets,
                data: vl_data,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
    ];
    let mut opts = ChunkWriteOptions::default();
    opts.chunk_uuid = Some([0x51; 16]);
    let w = write_chunk_to_vec(n_rows as u32, cols, &opts).unwrap();
    let entry = build_base_chunk_dir_entry(&w).unwrap();
    let reader_ok = ChunkReaderV2::open_bytes_with_options(w.bytes.clone(), None, false).unwrap();
    let col0_desc = &reader_ok.columns[0];
    assert!(
        col0_desc.has_stripe_crcs(),
        "expected stripe CRCs on uncompressed column"
    );
    let stripe_size = 1usize << col0_desc.stripe_shift;
    assert!(col0_desc.data_len as usize >= stripe_size * 4);

    // Flip 1 byte in stripe #3 of column 0.
    let mut corrupted = w.bytes.clone();
    let corrupt_stripe = 3usize;
    let corrupt_off = col0_desc.data_off as usize + corrupt_stripe * stripe_size + 16;
    let corrupt_row = ((corrupt_stripe * stripe_size + 16) / 8) as u32;
    corrupted[corrupt_off] ^= 0xFF;

    let reader_bad = ChunkReaderV2::open_bytes_with_options(corrupted, None, false).unwrap();
    // Sparse take on untouched stripe #0 MUST SUCCEED (proves only touched stripes are verified!).
    let take_ok = reader_bad.take_column_rows("id", &[0, 1, 2]).unwrap();
    match &take_ok.values {
        DecodedValues::Fixed { data, .. } => {
            assert_eq!(i64::from_le_bytes(data[0..8].try_into().unwrap()), 0);
            assert_eq!(i64::from_le_bytes(data[8..16].try_into().unwrap()), 1);
            assert_eq!(i64::from_le_bytes(data[16..24].try_into().unwrap()), 2);
        }
        _ => panic!("expected fixed"),
    }
    // Sparse take touching the corrupted stripe MUST FAIL with Corruption!
    assert!(
        matches!(
            reader_bad.take_column_rows("id", &[corrupt_row]),
            Err(Ldv2Error::Corruption(_))
        ),
        "corrupted stripe must fail sparse take"
    );
    // Full read_column MUST FAIL with Corruption!
    assert!(
        matches!(reader_bad.read_column("id"), Err(Ldv2Error::Corruption(_))),
        "corrupted stripe must fail full column read"
    );

    // 2. Direct-write parallel Rayon frame decode for multi-frame encrypted + compressed codecs.
    let dek = [0x42u8; 32];
    let mut key_ring = KeyRing::new();
    key_ring.insert(7u32, dek).unwrap();
    let n_enc = 16_384usize;
    let mut f32_bytes = Vec::with_capacity(n_enc * 4);
    let mut i64_bytes = Vec::with_capacity(n_enc * 8);
    for i in 0..n_enc {
        f32_bytes.extend_from_slice(&((i % 97) as f32 * 0.5).to_le_bytes());
        i64_bytes.extend_from_slice(&(10_000i64 + (i % 63) as i64).to_le_bytes());
    }
    let mk_col = |cid: u32, name: &str, tid: u16, data: Vec<u8>, codec_id: u8, codec_param: u8| {
        ColumnInput {
            column_id: cid,
            name: name.to_string(),
            payload: ColumnPayload::Scalar {
                logical_type_id: tid,
                data,
            },
            validity: None,
            codec_id,
            codec_param,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        }
    };
    let enc_cols = vec![
        mk_col(0, "raw", TYPE_F32, f32_bytes.clone(), CODEC_NONE, 0),
        mk_col(1, "lz4", TYPE_F32, f32_bytes.clone(), CODEC_LZ4, 0),
        mk_col(2, "zstd", TYPE_F32, f32_bytes.clone(), CODEC_ZSTD, 1),
        mk_col(3, "bp", TYPE_I64, i64_bytes.clone(), CODEC_BITPACK, 0),
    ];
    let mut enc_opts = ChunkWriteOptions::default();
    enc_opts.chunk_uuid = Some([0x52; 16]);
    enc_opts.encryption = Some((7, dek));
    enc_opts.max_frame_uncompressed_bytes = 16 * 1024; // >= 4 frames per column -> exercises parallel decode_into!
    let enc_w = write_chunk_to_vec(n_enc as u32, enc_cols, &enc_opts).unwrap();
    let enc_reader =
        ChunkReaderV2::open_bytes_with_options(enc_w.bytes, Some(&key_ring), true).unwrap();
    for cname in ["raw", "lz4", "zstd"] {
        match &enc_reader.read_column(cname).unwrap().values {
            DecodedValues::Fixed { data, .. } => {
                assert_eq!(data, &f32_bytes, "mismatch on {cname}")
            }
            _ => panic!("expected fixed for {cname}"),
        }
    }
    match &enc_reader.read_column("bp").unwrap().values {
        DecodedValues::Fixed { data, .. } => assert_eq!(data, &i64_bytes, "mismatch on bp"),
        _ => panic!("expected fixed for bp"),
    }

    // 3. S5a: NodeCache magic-only warm read + bit-rot self-healing retry in zero-footer path.
    #[cfg(feature = "cloud")]
    {
        use crate::ldv2::cache::NodeCache;
        use crate::ldv2::reader::{DirChunkMeta, DirColumnSpec};
        use crate::ldv2::store::Ldv2Store;
        use std::sync::Arc;

        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().join("node_cache");
        let uri = format!(
            "memory://s5a-self-heal-{}",
            uuid_to_hex(&generate_uuid_v4().unwrap())
        );
        let cache =
            Arc::new(NodeCache::open(&cache_dir, &uri, 64 * 1024, 64 * 1024 * 1024).unwrap());
        let store_cache_root = cache.root().to_path_buf();
        let store = Ldv2Store::open(&uri, &HashMap::new(), true, Some(cache)).unwrap();
        store
            .put("chunks/51/test.ld2", w.bytes.clone(), false)
            .unwrap();

        let meta = DirChunkMeta::from(&entry.header);
        let specs = vec![DirColumnSpec {
            file_local_column_id: 0,
            name: "id".to_string(),
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 8,
        }];
        let pick = [0u32, 42, (n_rows - 1) as u32];

        // Cold read populates NodeCache.
        let (cols1, _, reqs1) = store
            .read_chunk_columns_zero_footer(
                "chunks/51/test.ld2",
                "chunk:s5a",
                &meta,
                &entry.spans,
                &specs,
                Some(&pick),
                None,
                false,
            )
            .unwrap();
        assert!(reqs1 >= 1);
        assert_eq!(cols1.len(), 1);

        // Warm read hits NodeCache with 0 remote HTTP requests.
        let (_, _, reqs2) = store
            .read_chunk_columns_zero_footer(
                "chunks/51/test.ld2",
                "chunk:s5a",
                &meta,
                &entry.spans,
                &specs,
                Some(&pick),
                None,
                false,
            )
            .unwrap();
        assert_eq!(reqs2, 0);

        // Flip 1 byte in EVERY cached `.ldcb` file's payload (leaving the 16B LDCB magic trailer intact!).
        let mut flipped = 0usize;
        for dir_ent in std::fs::read_dir(store_cache_root).unwrap() {
            let p = dir_ent.unwrap().path();
            if p.is_dir() {
                for sub in std::fs::read_dir(&p).unwrap() {
                    let fp = sub.unwrap().path();
                    if fp.extension().and_then(|s| s.to_str()) == Some("ldcb") {
                        let mut b = std::fs::read(&fp).unwrap();
                        if b.len() > 32 {
                            b[8] ^= 0xFF;
                            std::fs::write(&fp, &b).unwrap();
                            flipped += 1;
                        }
                    }
                }
            }
        }
        assert!(flipped >= 1, "expected cached .ldcb files in node_cache");

        // Next read MUST detect LDV2 CRC32C failure, evict corrupted cache blocks, retry remote, and succeed!
        let (cols3, _, reqs3) = store
            .read_chunk_columns_zero_footer(
                "chunks/51/test.ld2",
                "chunk:s5a",
                &meta,
                &entry.spans,
                &specs,
                Some(&pick),
                None,
                false,
            )
            .unwrap();
        assert!(
            reqs3 >= 1,
            "expected remote retry after corrupted cache eviction"
        );
        match &cols3[0].values {
            DecodedValues::Fixed { data, .. } => {
                assert_eq!(i64::from_le_bytes(data[0..8].try_into().unwrap()), 0);
                assert_eq!(i64::from_le_bytes(data[8..16].try_into().unwrap()), 42);
                assert_eq!(
                    i64::from_le_bytes(data[16..24].try_into().unwrap()),
                    (n_rows - 1) as i64
                );
            }
            _ => panic!("expected fixed"),
        }

        // Subsequent warm read hits the healed cache with 0 remote requests!
        let (_, _, reqs4) = store
            .read_chunk_columns_zero_footer(
                "chunks/51/test.ld2",
                "chunk:s5a",
                &meta,
                &entry.spans,
                &specs,
                Some(&pick),
                None,
                false,
            )
            .unwrap();
        assert_eq!(
            reqs4, 0,
            "healed cache should serve warm read with 0 HTTP requests"
        );
    }
}

#[test]
fn test_parse_hex_hash32_non_ascii_utf8_no_panic() {
    let valid = "ab".repeat(32);
    assert_eq!(parse_hex_hash32(&valid).unwrap(), [0xAB; 32]);
    assert_eq!(hex_hash32(&[0xAB; 32]), valid);

    // 64 UTF-8 bytes whose 2-byte slices land mid-codepoint — must return Err without panicking.
    let mut bad_hash = String::from("a");
    for _ in 0..31 {
        bad_hash.push('é'); // 2 UTF-8 bytes each -> 1 + 62 + 1 = 64 bytes
    }
    bad_hash.push('b');
    assert_eq!(bad_hash.len(), 64);
    assert!(matches!(
        parse_hex_hash32(&bad_hash),
        Err(Ldv2Error::InvalidArgument(_))
    ));

    // Same check for 32-byte UUID hex parsing.
    let mut bad_uuid = String::from("a");
    for _ in 0..15 {
        bad_uuid.push('é'); // 1 + 30 + 1 = 32 bytes
    }
    bad_uuid.push('b');
    assert_eq!(bad_uuid.len(), 32);
    assert!(matches!(
        hex_to_uuid(&bad_uuid),
        Err(Ldv2Error::InvalidArgument(_))
    ));
}

#[test]
fn test_ldsv_uniform_f32_oom_bomb_rejected() {
    // Craft a valid-CRC LDSV page whose chunk_surviving_rows * 4 exceeds MAX_LDSV_PAGE_BYTES
    // while keeping the on-wire page small (~2 MiB) via RoaringBitmap + LDSV_WEIGHTS_UNIFORM_F32.
    let nrows = (MAX_LDSV_PAGE_BYTES / 4) as u32 + 1;
    let mut bm = RoaringBitmap::new();
    bm.insert_range(0..nrows);
    assert_eq!(bm.len(), nrows as u64);

    let (mut bytes, _) = encode_ldsv_page_with_codec(
        &[ChunkSelectionInput {
            chunk_uuid: [0x99; 16],
            bitmap: bm,
            weights: None,
        }],
        false,
        LDSV_WEIGHTS_F32,
    )
    .unwrap();
    // Strip trailing page CRC, 4-byte align, and append a single 4-byte uniform weight.
    bytes.truncate(bytes.len() - 4);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    let weights_off = bytes.len() as u64;
    bytes.extend_from_slice(&1.0f32.to_le_bytes());

    let weight_sum = nrows as f64;
    // Patch LdsvHeader: flags (10..12), total_weight_sum (32..40), weights_codec (48), header_crc32c (60..64).
    bytes[10..12].copy_from_slice(&LDSV_FLAG_HAS_WEIGHTS.to_le_bytes());
    bytes[32..40].copy_from_slice(&weight_sum.to_le_bytes());
    bytes[48] = LDSV_WEIGHTS_UNIFORM_F32;
    let hdr_crc = crc32c::crc32c(&bytes[0..60]);
    bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());

    // Patch ChunkSelEntry[0]: chunk_weight_sum (+24..+32), weights_off (+40..+48), weights_len (+48..+52).
    let base = LDSV_HEADER_SIZE;
    bytes[base + 24..base + 32].copy_from_slice(&weight_sum.to_le_bytes());
    bytes[base + 40..base + 48].copy_from_slice(&weights_off.to_le_bytes());
    bytes[base + 48..base + 52].copy_from_slice(&4u32.to_le_bytes());

    let page_crc = crc32c::crc32c(&bytes);
    bytes.extend_from_slice(&page_crc.to_le_bytes());
    assert!(bytes.len() <= MAX_LDSV_PAGE_BYTES);

    let err = decode_ldsv_page(&bytes, None).unwrap_err();
    assert!(
        matches!(err, Ldv2Error::InvalidFormat(_)),
        "expected InvalidFormat for UNIFORM_F32 OOM bomb, got {err:?}"
    );
    assert!(
        err.to_string().contains("UNIFORM_F32"),
        "expected UNIFORM_F32 cap error, got: {err}"
    );
}

#[test]
fn test_open_from_dir_spans_encryption_mismatch_rejected() {
    use crate::ldv2::reader::{DirChunkMeta, DirColumnSpec};

    let data: Vec<u8> = (0i64..4).flat_map(|v| v.to_le_bytes()).collect();
    let specs = vec![DirColumnSpec {
        file_local_column_id: 0,
        name: "id".to_string(),
        logical_type_id: TYPE_I64,
        elem_dtype_id: 0,
        list_depth: 0,
        shape: vec![],
        group_id: None,
        group_field_off: 0,
        byte_width: 8,
    }];

    // Case A: Unencrypted chunk meta with a span that sets DIR_SPAN_ENCRYPTED -> must reject.
    let w_plain = write_chunk_to_vec(
        4,
        vec![ColumnInput::scalar(0, "id", TYPE_I64, data.clone()).standalone()],
        &ChunkWriteOptions::default(),
    )
    .unwrap();
    let entry_plain = build_base_chunk_dir_entry(&w_plain).unwrap();
    let meta_plain = DirChunkMeta::from(&entry_plain.header);
    let mut bad_plain_spans = entry_plain.spans.clone();
    bad_plain_spans[0].flags |= DIR_SPAN_ENCRYPTED;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta_plain,
            &bad_plain_spans,
            &specs,
            vec![],
            None,
            false
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // Case B: Encrypted chunk meta with a span missing DIR_SPAN_ENCRYPTED -> must reject.
    let dek = [0x55u8; 32];
    let mut kr = KeyRing::new();
    kr.insert(7, dek).unwrap();
    let mut enc_opts = ChunkWriteOptions::default();
    enc_opts.encryption = Some((7, dek));
    let w_enc = write_chunk_to_vec(
        4,
        vec![ColumnInput::scalar(0, "id", TYPE_I64, data).standalone()],
        &enc_opts,
    )
    .unwrap();
    let entry_enc = build_base_chunk_dir_entry(&w_enc).unwrap();
    let meta_enc = DirChunkMeta::from(&entry_enc.header);
    let mut bad_enc_spans = entry_enc.spans.clone();
    bad_enc_spans[0].flags &= !DIR_SPAN_ENCRYPTED;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta_enc,
            &bad_enc_spans,
            &specs,
            vec![],
            Some(&kr),
            true,
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // Case C: Unsupported format_major and invalid num_rows == u32::MAX rejected.
    let mut bad_ver = meta_plain.clone();
    bad_ver.format_major = FORMAT_MAJOR + 1;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &bad_ver,
            &entry_plain.spans,
            &specs,
            vec![],
            None,
            false,
        ),
        Err(Ldv2Error::UnsupportedFeature(_))
    ));
    let mut bad_rows = meta_plain;
    bad_rows.num_rows = u32::MAX;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &bad_rows,
            &entry_plain.spans,
            &specs,
            vec![],
            None,
            false,
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));
}

#[test]
fn test_empty_decoded_values_fixed_width_row_byte_width() {
    let make_cols = |n: usize| {
        vec![
            ColumnInput::scalar(0, "i32_col", TYPE_I32, i32s_to_bytes(&vec![7i32; n])).standalone(),
            ColumnInput::scalar(1, "bool_col", TYPE_BOOL, vec![1u8; n]).standalone(),
            ColumnInput {
                column_id: 2,
                name: "ft_col".into(),
                payload: ColumnPayload::FixedTensor {
                    elem_dtype_id: TYPE_F32,
                    shape: vec![2, 3],
                    data: f32s_to_bytes(&vec![1.5f32; n * 6]),
                },
                validity: None,
                codec_id: CODEC_NONE,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
                align_4k: false,
            },
        ]
    };

    // 0-row chunk via read_column
    let w0 = write_chunk_to_vec(0, make_cols(0), &ChunkWriteOptions::default()).unwrap();
    let r0 = ChunkReaderV2::open_bytes(w0.bytes, None).unwrap();
    // Non-empty chunk via take_column_rows(..., &[])
    let w5 = write_chunk_to_vec(5, make_cols(5), &ChunkWriteOptions::default()).unwrap();
    let r5 = ChunkReaderV2::open_bytes(w5.bytes, None).unwrap();

    for (name, expected_width) in [
        ("i32_col", 4usize),
        ("bool_col", 1usize),
        ("ft_col", 24usize),
    ] {
        for dec in [
            r0.read_column(name).unwrap(),
            r5.take_column_rows(name, &[]).unwrap(),
        ] {
            assert_eq!(dec.num_rows, 0);
            match dec.values {
                DecodedValues::Fixed {
                    row_byte_width,
                    data,
                    ..
                } => {
                    assert_eq!(row_byte_width, expected_width, "column {name}");
                    assert!(data.is_empty(), "column {name} should have empty data");
                }
                other => panic!("expected Fixed for {name}, got {other:?}"),
            }
        }
    }
}

#[test]
fn test_chunk_write_options_debug_redacts_key() {
    let mut opts = ChunkWriteOptions::default();
    opts.encryption = Some((42, [0xA5u8; 32]));
    let dbg = format!("{opts:?}");
    assert!(
        dbg.contains("<REDACTED>"),
        "ChunkWriteOptions Debug must redact key bytes: {dbg}"
    );
    assert!(
        dbg.contains("42"),
        "ChunkWriteOptions Debug should preserve key_id: {dbg}"
    );
    assert!(
        !dbg.contains("165"),
        "ChunkWriteOptions Debug leaked raw key byte 0xA5 (165): {dbg}"
    );

    let dbg_plain = format!("{:?}", ChunkWriteOptions::default());
    assert!(!dbg_plain.contains("<REDACTED>"));
}

#[test]
fn test_sparse_random_rows_all_unframed_unstriped_encodings() {
    use crate::ldv2::reader::{DirChunkMeta, DirColumnSpec};

    let nrows = 32usize;
    let p_i32: Vec<i32> = (0..nrows as i32).map(|i| i * 11 - 5).collect();
    let p_f32: Vec<f32> = (0..nrows).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let fx_i64: Vec<u8> = (0..nrows as i64)
        .flat_map(|i| (i * 1000 + 7).to_le_bytes())
        .collect();
    let fx_bool: Vec<u8> = (0..nrows).map(|i| u8::from(i % 3 == 0)).collect();
    let fx_bp_bytes: Vec<u8> = (0..nrows)
        .flat_map(|r| (0..8).map(move |k| ((r * 8 + k) % 63) as u16))
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let tables = BlobRefTables {
        ns_table: vec![(0, "s3://bucket/".into())],
        uri_table: vec![(0, "clip.mp4".into())],
        version_id_table: vec![],
        init_segment_table: vec![InitSegmentEntry {
            uri_id: 0,
            version_id_idx: 0,
            etag_hint64: compute_etag_hint64("\"etag\""),
            ftyp_off: 0,
            ftyp_len: 32,
            moov_off: 32,
            moov_len: 256,
            width: 1280,
            height: 720,
            timescale: 90_000,
            track_id: 1,
            extradata: vec![0x01, 0x02],
        }],
    };
    let blob_rows: Vec<BlobRefRow> = (0..nrows)
        .map(|i| BlobRefRow {
            uri_id: 0,
            version_id_idx: 0,
            byte_off: (i as u64) * 2048,
            byte_len: 512 + (i as u64),
            etag_hint64: compute_etag_hint64("\"etag\""),
            content_type_id: 1,
            media_flags: 0,
            reserved_u32: 0,
            blake3_64: i as u64,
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
            decode_start_dts_us: (i as i64) * 100_000,
            requested_pts_start_us: (i as i64) * 100_000,
            requested_pts_end_us: ((i as i64) + 1) * 100_000,
            codec_fourcc: *b"avc1",
            version_id_idx: b.version_id_idx,
            etag_hint64: b.etag_hint64,
        })
        .collect();

    let mut vt_offs = vec![0u64];
    let mut vt_shapes = Vec::new();
    let mut vt_data = Vec::new();
    for r in 0..nrows {
        let rows_d = (r % 4) as u32 + 1;
        let cols_d = 2u32;
        vt_shapes.push(rows_d);
        vt_shapes.push(cols_d);
        let elems = (rows_d * cols_d) as usize;
        for k in 0..elems {
            vt_data.extend_from_slice(&((r * 10 + k) as f32).to_le_bytes());
        }
        vt_offs.push(*vt_offs.last().unwrap() + elems as u64);
    }

    let bp_param = BitpackParam {
        bit_width: 6,
        zigzag: false,
        for_mode: false,
    }
    .to_wire();
    let cols = vec![
        ColumnInput::scalar(0, "p_i32", TYPE_I32, i32s_to_bytes(&p_i32)),
        ColumnInput::scalar(1, "p_f32", TYPE_F32, f32s_to_bytes(&p_f32)),
        ColumnInput::scalar(2, "fx_i64", TYPE_I64, fx_i64).standalone(),
        ColumnInput::scalar(3, "fx_bool", TYPE_BOOL, fx_bool).standalone(),
        ColumnInput {
            column_id: 4,
            name: "fx_bp".into(),
            payload: ColumnPayload::FixedTensor {
                elem_dtype_id: TYPE_U16,
                shape: vec![8],
                data: fx_bp_bytes,
            },
            validity: None,
            codec_id: CODEC_BITPACK,
            codec_param: bp_param,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
        ColumnInput {
            column_id: 5,
            name: "bref".into(),
            payload: ColumnPayload::BlobRef { rows: blob_rows },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
        ColumnInput {
            column_id: 6,
            name: "vseg".into(),
            payload: ColumnPayload::VideoSegment { rows: vid_rows },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
        ColumnInput {
            column_id: 7,
            name: "vt".into(),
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
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        },
    ];

    let mut opts = ChunkWriteOptions::default();
    opts.enable_stripe_crcs = false;
    opts.blob_ref_tables = Some(tables);
    let w = write_chunk_to_vec(nrows as u32, cols, &opts).unwrap();
    assert_eq!(w.columns[0].encoding_id, ENC_PACKED_GROUP_MEMBER);
    assert_eq!(w.columns[1].encoding_id, ENC_PACKED_GROUP_MEMBER);
    assert!(!w.columns[4].is_framed());

    let entry = build_base_chunk_dir_entry(&w).unwrap();
    let meta = DirChunkMeta::from(&entry.header);
    let specs = vec![
        DirColumnSpec {
            file_local_column_id: 0,
            name: "p_i32".into(),
            logical_type_id: TYPE_I32,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: Some(w.columns[0].group_id),
            group_field_off: w.columns[0].group_field_off,
            byte_width: 4,
        },
        DirColumnSpec {
            file_local_column_id: 1,
            name: "p_f32".into(),
            logical_type_id: TYPE_F32,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: Some(w.columns[1].group_id),
            group_field_off: w.columns[1].group_field_off,
            byte_width: 4,
        },
        DirColumnSpec {
            file_local_column_id: 2,
            name: "fx_i64".into(),
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 8,
        },
        DirColumnSpec {
            file_local_column_id: 3,
            name: "fx_bool".into(),
            logical_type_id: TYPE_BOOL,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 1,
        },
        DirColumnSpec {
            file_local_column_id: 4,
            name: "fx_bp".into(),
            logical_type_id: TYPE_FIXED_TENSOR,
            elem_dtype_id: TYPE_U16,
            list_depth: 0,
            shape: vec![8],
            group_id: None,
            group_field_off: 0,
            byte_width: 16,
        },
        DirColumnSpec {
            file_local_column_id: 5,
            name: "bref".into(),
            logical_type_id: TYPE_BLOB_REF,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: BLOB_REF_ROW_SIZE as u32,
        },
        DirColumnSpec {
            file_local_column_id: 6,
            name: "vseg".into(),
            logical_type_id: TYPE_VIDEO_SEGMENT,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: VIDEO_SEGMENT_ROW_SIZE as u32,
        },
        DirColumnSpec {
            file_local_column_id: 7,
            name: "vt".into(),
            logical_type_id: TYPE_VAR_TENSOR,
            elem_dtype_id: TYPE_F32,
            list_depth: 0,
            shape: vec![0, 2],
            group_id: None,
            group_field_off: 0,
            byte_width: 0,
        },
    ];

    let col_names = [
        "p_i32", "p_f32", "fx_i64", "fx_bool", "fx_bp", "bref", "vseg", "vt",
    ];
    let pick = [31u32, 0, 17, 5, 23];

    // RTT-1: only supply the VAR_TENSOR offsets+shapes metadata slice (zero data bytes!).
    let vt_desc = &w.columns[7];
    let rtt1_segs = vec![(
        vt_desc.offsets_off,
        bytes::Bytes::copy_from_slice(
            &w.bytes[vt_desc.offsets_off as usize
                ..(vt_desc.offsets_off + vt_desc.offsets_len) as usize],
        ),
    )];
    let rtt1_reader = ChunkReaderV2::open_from_dir_spans(
        &meta,
        &entry.spans,
        &specs,
        rtt1_segs.clone(),
        None,
        false,
    )
    .unwrap();
    let rtt2_ranges = rtt1_reader
        .plan_sparse_random_rows_rtt2(&col_names, &pick)
        .unwrap();
    assert!(!rtt2_ranges.is_empty());
    let fetched_bytes: u64 = rtt2_ranges.iter().map(|r| r.end - r.start).sum();
    assert!(
        fetched_bytes < (w.bytes.len() as u64) / 2,
        "expected sparse per-row fetch (< half chunk), got {fetched_bytes} / {}",
        w.bytes.len()
    );

    // RTT-2: attach ONLY the planned per-row byte ranges (no full column/group regions).
    let mut sparse_segs = rtt1_segs;
    for r in &rtt2_ranges {
        sparse_segs.push((
            r.start,
            bytes::Bytes::copy_from_slice(&w.bytes[r.start as usize..r.end as usize]),
        ));
    }
    let sparse_reader =
        ChunkReaderV2::open_from_dir_spans(&meta, &entry.spans, &specs, sparse_segs, None, false)
            .unwrap();
    let full_reader = ChunkReaderV2::open_bytes(w.bytes, None).unwrap();

    // Multi-column take (exercises take_columns_rows sparse path for packed group + standalone cols).
    let sparse_multi = sparse_reader.take_columns_rows(&col_names, &pick).unwrap();
    let full_multi = full_reader.take_columns_rows(&col_names, &pick).unwrap();
    assert_eq!(sparse_multi, full_multi);

    // Single-column take (exercises take_column_rows sparse path for every encoding).
    for cname in col_names {
        let sparse_one = sparse_reader.take_column_rows(cname, &pick).unwrap();
        let full_one = full_reader.take_column_rows(cname, &pick).unwrap();
        assert_eq!(sparse_one, full_one, "sparse mismatch on column {cname}");
    }
}

#[test]
fn test_open_from_dir_spans_aead_and_framing_downgrade_rejected() {
    use crate::ldv2::reader::{DirChunkMeta, DirColumnSpec};

    let dek = [0x61u8; 32];
    let mut kr = KeyRing::new();
    kr.insert(9, dek).unwrap();

    let data: Vec<u8> = (0i64..8).flat_map(|v| v.to_le_bytes()).collect();

    // 1. Encrypted chunk with both a packed group and a standalone column.
    let mut enc_opts = ChunkWriteOptions::default();
    enc_opts.encryption = Some((9, dek));
    let w_enc = write_chunk_to_vec(
        8,
        vec![
            ColumnInput::scalar(0, "grp_id", TYPE_I64, data.clone()),
            ColumnInput::scalar(1, "solo_id", TYPE_I64, data.clone()).standalone(),
        ],
        &enc_opts,
    )
    .unwrap();
    let entry_enc = build_base_chunk_dir_entry(&w_enc).unwrap();
    let meta_enc = DirChunkMeta::from(&entry_enc.header);
    let specs_enc = vec![
        DirColumnSpec {
            file_local_column_id: 0,
            name: "grp_id".into(),
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: Some(w_enc.columns[0].group_id),
            group_field_off: w_enc.columns[0].group_field_off,
            byte_width: 8,
        },
        DirColumnSpec {
            file_local_column_id: 1,
            name: "solo_id".into(),
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 8,
        },
    ];

    let grp_pos = entry_enc
        .spans
        .iter()
        .position(|s| s.kind == SPAN_KIND_GROUP)
        .unwrap();
    let col_pos = entry_enc
        .spans
        .iter()
        .position(|s| s.kind == SPAN_KIND_COLUMN && s.id == 1)
        .unwrap();

    // Case A: Encrypted standalone column missing DIR_SPAN_HAS_FRAME_TABLE -> must reject.
    let mut spans_a = entry_enc.spans.clone();
    spans_a[col_pos].flags &= !DIR_SPAN_HAS_FRAME_TABLE;
    spans_a[col_pos].frame_count = 0;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta_enc,
            &spans_a,
            &specs_enc,
            vec![],
            Some(&kr),
            true
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // Case B: Encrypted standalone column keeps DIR_SPAN_HAS_FRAME_TABLE but sets frame_count == 0 -> must reject.
    let mut spans_b = entry_enc.spans.clone();
    spans_b[col_pos].frame_count = 0;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta_enc,
            &spans_b,
            &specs_enc,
            vec![],
            Some(&kr),
            true
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // Case C: Encrypted group missing DIR_SPAN_HAS_FRAME_TABLE -> must reject.
    let mut spans_c = entry_enc.spans.clone();
    spans_c[grp_pos].flags &= !DIR_SPAN_HAS_FRAME_TABLE;
    spans_c[grp_pos].frame_count = 0;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta_enc,
            &spans_c,
            &specs_enc,
            vec![],
            Some(&kr),
            true
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // Case D: Encrypted group keeps DIR_SPAN_HAS_FRAME_TABLE but sets frame_count == 0 -> must reject.
    let mut spans_d = entry_enc.spans.clone();
    spans_d[grp_pos].frame_count = 0;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta_enc,
            &spans_d,
            &specs_enc,
            vec![],
            Some(&kr),
            true
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // Case E: Unencrypted ZSTD column + ARROW_PASSTHROUGH column missing frame table -> must reject.
    let mut zstd_col = ColumnInput::scalar(0, "z", TYPE_I64, data).standalone();
    zstd_col.codec_id = CODEC_ZSTD;
    zstd_col.codec_param = 1;
    let arrow_col = ColumnInput {
        column_id: 1,
        name: "arr".into(),
        payload: ColumnPayload::ArrowPassthrough {
            frames: vec![(8, b"ARROW_FAKE_IPC".to_vec())],
        },
        validity: None,
        codec_id: CODEC_NONE,
        codec_param: 0,
        force_standalone: true,
        explicit_group_id: None,
        align_4k: false,
    };
    let w_comp =
        write_chunk_to_vec(8, vec![zstd_col, arrow_col], &ChunkWriteOptions::default()).unwrap();
    let entry_comp = build_base_chunk_dir_entry(&w_comp).unwrap();
    let meta_comp = DirChunkMeta::from(&entry_comp.header);
    let specs_comp = vec![
        DirColumnSpec {
            file_local_column_id: 0,
            name: "z".into(),
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 8,
        },
        DirColumnSpec {
            file_local_column_id: 1,
            name: "arr".into(),
            logical_type_id: TYPE_ARROW_PASSTHROUGH,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 0,
        },
    ];
    for idx in 0..entry_comp.spans.len() {
        let mut downgraded = entry_comp.spans.clone();
        downgraded[idx].flags &= !DIR_SPAN_HAS_FRAME_TABLE;
        downgraded[idx].frame_count = 0;
        assert!(matches!(
            ChunkReaderV2::open_from_dir_spans(
                &meta_comp,
                &downgraded,
                &specs_comp,
                vec![],
                None,
                false
            ),
            Err(Ldv2Error::InvalidFormat(_))
        ));
    }
}

#[test]
fn test_ldsv_multi_chunk_cumulative_oom_rejected() {
    // Each chunk individually decodes to ~21.3 MiB (< MAX_LDSV_PAGE_BYTES = 64 MiB),
    // but 4 chunks cumulatively demand ~85.3 MiB (> MAX_LDSV_PAGE_BYTES).
    let per_chunk_rows = (MAX_LDSV_PAGE_BYTES / 12) as u32;
    assert!(per_chunk_rows as usize * 4 < MAX_LDSV_PAGE_BYTES);
    assert!((per_chunk_rows as usize * 4) * 4 > MAX_LDSV_PAGE_BYTES);

    let mut bm = RoaringBitmap::new();
    bm.insert_range(0..per_chunk_rows);
    let n_chunks = 4usize;
    let inputs: Vec<ChunkSelectionInput> = (0..n_chunks)
        .map(|i| ChunkSelectionInput {
            chunk_uuid: [0xA0 + i as u8; 16],
            bitmap: bm.clone(),
            weights: None,
        })
        .collect();

    let (mut bytes, _) = encode_ldsv_page_with_codec(&inputs, false, LDSV_WEIGHTS_F32).unwrap();
    // Strip trailing page CRC, align to 4 B, and append one 4-byte uniform weight per chunk.
    bytes.truncate(bytes.len() - 4);
    let mut weight_offs = Vec::with_capacity(n_chunks);
    for _ in 0..n_chunks {
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        weight_offs.push(bytes.len() as u64);
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
    }

    let chunk_sum = per_chunk_rows as f64;
    let total_sum = chunk_sum * (n_chunks as f64);
    bytes[10..12].copy_from_slice(&LDSV_FLAG_HAS_WEIGHTS.to_le_bytes());
    bytes[32..40].copy_from_slice(&total_sum.to_le_bytes());
    bytes[48] = LDSV_WEIGHTS_UNIFORM_F32;
    let hdr_crc = crc32c::crc32c(&bytes[0..60]);
    bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());

    for (i, &w_off) in weight_offs.iter().enumerate() {
        let base = LDSV_HEADER_SIZE + i * CHUNK_SEL_ENTRY_SIZE;
        bytes[base + 24..base + 32].copy_from_slice(&chunk_sum.to_le_bytes());
        bytes[base + 40..base + 48].copy_from_slice(&w_off.to_le_bytes());
        bytes[base + 48..base + 52].copy_from_slice(&4u32.to_le_bytes());
    }

    let page_crc = crc32c::crc32c(&bytes);
    bytes.extend_from_slice(&page_crc.to_le_bytes());
    assert!(bytes.len() <= MAX_LDSV_PAGE_BYTES);

    let err = decode_ldsv_page(&bytes, None).unwrap_err();
    assert!(
        matches!(err, Ldv2Error::InvalidFormat(_)),
        "expected InvalidFormat for multi-chunk cumulative LDSV OOM, got {err:?}"
    );
    assert!(
        err.to_string().contains("cumulative"),
        "expected cumulative cap error message, got: {err}"
    );
}

#[test]
fn test_open_from_dir_spans_unframed_striped_bitpack_roundtrip() {
    use crate::ldv2::reader::{DirChunkMeta, DirColumnSpec};

    let bp_param = BitpackParam {
        bit_width: 6,
        zigzag: false,
        for_mode: false,
    }
    .to_wire();

    // Test both inline stripe CRC (small payload) and multi-stripe table (stripe_shift = 16, > 64 KiB).
    for (nrows, stripe_shift) in [(32usize, None), (16_384usize, Some(16u8))] {
        let raw_bytes: Vec<u8> = (0..nrows)
            .flat_map(|r| (0..8).map(move |k| ((r * 8 + k) % 63) as u16))
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let col = ColumnInput {
            column_id: 0,
            name: "bp".into(),
            payload: ColumnPayload::FixedTensor {
                elem_dtype_id: TYPE_U16,
                shape: vec![8],
                data: raw_bytes,
            },
            validity: None,
            codec_id: CODEC_BITPACK,
            codec_param: bp_param,
            force_standalone: true,
            explicit_group_id: None,
            align_4k: false,
        };
        let mut opts = ChunkWriteOptions::default();
        opts.enable_stripe_crcs = true;
        opts.stripe_shift = stripe_shift;
        let w = write_chunk_to_vec(nrows as u32, vec![col], &opts).unwrap();
        let desc = &w.columns[0];
        assert!(!desc.is_framed(), "expected unframed BITPACK");
        assert!(desc.has_stripe_crcs(), "expected stripe CRCs on BITPACK");
        if stripe_shift.is_some() {
            assert!(
                desc.frame_count >= 2,
                "expected >= 2 stripes, got {}",
                desc.frame_count
            );
        }

        let entry = build_base_chunk_dir_entry(&w).unwrap();
        let meta = DirChunkMeta::from(&entry.header);
        let specs = vec![DirColumnSpec {
            file_local_column_id: 0,
            name: "bp".into(),
            logical_type_id: TYPE_FIXED_TENSOR,
            elem_dtype_id: TYPE_U16,
            list_depth: 0,
            shape: vec![8],
            group_id: None,
            group_field_off: 0,
            byte_width: 16,
        }];
        let segs = vec![(
            desc.region_off,
            bytes::Bytes::copy_from_slice(
                &w.bytes[desc.region_off as usize..(desc.region_off + desc.region_len) as usize],
            ),
        )];
        let dir_reader =
            ChunkReaderV2::open_from_dir_spans(&meta, &entry.spans, &specs, segs, None, false)
                .unwrap();
        let full_reader = ChunkReaderV2::open_bytes(w.bytes.clone(), None).unwrap();

        assert_eq!(
            dir_reader.read_column("bp").unwrap(),
            full_reader.read_column("bp").unwrap()
        );
        let pick = [0u32, (nrows / 2) as u32, (nrows - 1) as u32];
        assert_eq!(
            dir_reader.take_column_rows("bp", &pick).unwrap(),
            full_reader.take_column_rows("bp", &pick).unwrap()
        );

        // Corrupt a payload byte -> must be caught via stripe CRC32C.
        let mut bad_region = w.bytes
            [desc.region_off as usize..(desc.region_off + desc.region_len) as usize]
            .to_vec();
        bad_region[(desc.data_off - desc.region_off) as usize] ^= 0xFF;
        let bad_reader = ChunkReaderV2::open_from_dir_spans(
            &meta,
            &entry.spans,
            &specs,
            vec![(desc.region_off, bytes::Bytes::from(bad_region))],
            None,
            false,
        )
        .unwrap();
        assert!(matches!(
            bad_reader.take_column_rows("bp", &[0]),
            Err(Ldv2Error::Corruption(_))
        ));

        // Adaptive bit_width == 0 without FOR must be rejected on unframed striped BITPACK.
        let mut bad_param_spans = entry.spans.clone();
        bad_param_spans[0].codec_param = 0;
        assert!(matches!(
            ChunkReaderV2::open_from_dir_spans(
                &meta,
                &bad_param_spans,
                &specs,
                vec![],
                None,
                false
            ),
            Err(Ldv2Error::InvalidFormat(_))
        ));

        // elems_per_row < 8 must be rejected on unframed striped BITPACK once matched with spec.
        let mut bad_shape_specs = specs.clone();
        bad_shape_specs[0].shape = vec![4];
        bad_shape_specs[0].byte_width = 8;
        assert!(matches!(
            ChunkReaderV2::open_from_dir_spans(
                &meta,
                &entry.spans,
                &bad_shape_specs,
                vec![],
                None,
                false
            ),
            Err(Ldv2Error::InvalidFormat(_))
        ));
    }
}

#[test]
fn test_verify_fast_fixed_row_catches_stripe_corruption() {
    // 20,000 rows * 8 B = 160 KiB standalone + 20,000 * 16 B = 320 KiB packed group -> multiple 64 KiB stripes.
    let nrows = 20_000usize;
    let solo_data: Vec<u8> = (0..nrows as i64).flat_map(|v| v.to_le_bytes()).collect();
    let grp_a: Vec<u8> = (0..nrows as i64)
        .flat_map(|v| (v * 3).to_le_bytes())
        .collect();
    let grp_b: Vec<u8> = (0..nrows as i64)
        .flat_map(|v| (v * 5).to_le_bytes())
        .collect();

    let mut opts = ChunkWriteOptions::default();
    opts.enable_stripe_crcs = true;
    opts.stripe_shift = Some(16); // 64 KiB stripes
    let w = write_chunk_to_vec(
        nrows as u32,
        vec![
            ColumnInput::scalar(0, "grp_a", TYPE_I64, grp_a),
            ColumnInput::scalar(1, "grp_b", TYPE_I64, grp_b),
            ColumnInput::scalar(2, "solo", TYPE_I64, solo_data).standalone(),
        ],
        &opts,
    )
    .unwrap();

    let grp = &w.groups[0];
    let solo = &w.columns[2];
    assert!(grp.has_stripe_crcs() && grp.frame_count >= 2);
    assert!(solo.has_stripe_crcs() && solo.frame_count >= 2);

    // Flip 1 byte in stripe 1 (offset 65536 + 16) of both the packed group and standalone column.
    let mut corrupted = w.bytes.clone();
    corrupted[grp.data_off as usize + 65_536 + 16] ^= 0x5A;
    corrupted[solo.data_off as usize + 65_536 + 16] ^= 0x5A;

    let reader = ChunkReaderV2::open_bytes(corrupted, None).unwrap();
    let grp_layout = reader.fast_fixed_layout("grp_b").unwrap().unwrap();
    let solo_layout = reader.fast_fixed_layout("solo").unwrap().unwrap();

    // Row 0 sits in intact stripe 0 -> Ok.
    reader.verify_fast_fixed_row(&grp_layout, 0).unwrap();
    reader.verify_fast_fixed_row(&solo_layout, 0).unwrap();

    // Row inside stripe 1 (4096 * 16 = 65536 for group; 8192 * 8 = 65536 for solo) -> Corruption.
    assert!(matches!(
        reader.verify_fast_fixed_row(&grp_layout, 4096),
        Err(Ldv2Error::Corruption(_))
    ));
    assert!(matches!(
        reader.verify_fast_fixed_row(&solo_layout, 8192),
        Err(Ldv2Error::Corruption(_))
    ));

    // Out-of-bounds row index -> InvalidArgument.
    assert!(matches!(
        reader.verify_fast_fixed_row(&solo_layout, nrows),
        Err(Ldv2Error::InvalidArgument(_))
    ));
}

#[test]
fn test_simd_zonemap_and_parallel_bitpack_parity() {
    use crate::ldv2::codecs::{
        bitpack_decode_into, bitpack_encode_into, bitpack_encoded_len_param,
        compute_scalar_zone_map, BitpackParam,
    };

    // 1. ZoneMap edge sizes and IEEE-754 edge values across SIMD + tail remainders.
    for &len in &[0usize, 1, 7, 8, 15, 16, 17, 63, 64, 65, 129, 263] {
        let i16_b: Vec<u8> = (0..len)
            .flat_map(|i| ((i as i16).wrapping_mul(313).wrapping_sub(5000)).to_le_bytes())
            .collect();
        let zm_i16 = compute_scalar_zone_map(TYPE_I16, len as u32, &i16_b, None, false).unwrap();
        let expected_i16: Vec<i16> = i16_b
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        if len == 0 {
            assert_eq!(zm_i16.flags, 0);
        } else {
            let mn = *expected_i16.iter().min().unwrap();
            let mx = *expected_i16.iter().max().unwrap();
            assert_eq!(zm_i16.flags & COL_FLAG_ZONE_HAS_NULLS, 0);
            assert_eq!(&zm_i16.min[..2], &mn.to_le_bytes());
            assert_eq!(&zm_i16.max[..2], &mx.to_le_bytes());
        }

        let u32_b: Vec<u8> = (0..len)
            .flat_map(|i| ((i as u32).wrapping_mul(2654435761) ^ 0xAAAA_5555).to_le_bytes())
            .collect();
        let zm_u32 = compute_scalar_zone_map(TYPE_U32, len as u32, &u32_b, None, false).unwrap();
        if len == 0 {
            assert_eq!(zm_u32.flags, 0);
        } else {
            let mn = u32_b
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .min()
                .unwrap();
            let mx = u32_b
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .max()
                .unwrap();
            assert_eq!(zm_u32.flags & COL_FLAG_ZONE_HAS_NULLS, 0);
            assert_eq!(&zm_u32.min[..4], &mn.to_le_bytes());
            assert_eq!(&zm_u32.max[..4], &mx.to_le_bytes());
        }

        // u64 / i64 full-range extremes
        if len >= 2 {
            let mut u64_vals = vec![u64::MAX; len];
            u64_vals[len / 2] = u64::MIN;
            if len > 3 {
                u64_vals[len - 1] = 0x8000_0000_0000_0001;
            }
            let u64_b: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let zm_u64 =
                compute_scalar_zone_map(TYPE_U64, len as u32, &u64_b, None, false).unwrap();
            assert_eq!(zm_u64.min, u64::MIN.to_le_bytes());
            assert_eq!(zm_u64.max, u64::MAX.to_le_bytes());

            let mut i64_vals = vec![0i64; len];
            i64_vals[0] = i64::MAX;
            i64_vals[len - 1] = i64::MIN;
            let i64_b: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let zm_i64 =
                compute_scalar_zone_map(TYPE_I64, len as u32, &i64_b, None, false).unwrap();
            assert_eq!(zm_i64.min, i64::MIN.to_le_bytes());
            assert_eq!(zm_i64.max, i64::MAX.to_le_bytes());
        }

        // f32 / f64: +0.0 vs -0.0 tie-breaking in both orders, all-NaN, all-+inf, all--inf
        if len >= 2 {
            // All <= 0 with [-0.0, +0.0] at indices 0..2 -> max is first-seen zero (-0.0)
            let f32_neg_first: Vec<u8> = (0..len)
                .flat_map(|i| {
                    let v: f32 = match i {
                        0 => -0.0,
                        1 => 0.0,
                        _ => -((i + 1) as f32) * 0.25,
                    };
                    v.to_le_bytes()
                })
                .collect();
            let zm_nf =
                compute_scalar_zone_map(TYPE_F32, len as u32, &f32_neg_first, None, false)
                    .unwrap();
            let exp_nf_max = -((len as f32) * 0.25);
            assert_eq!(&zm_nf.min[..4], &exp_nf_max.to_le_bytes());
            assert_eq!(&zm_nf.max[..4], &(-0.0f32).to_le_bytes());

            // All >= 0 with [+0.0, -0.0] at indices 0..2 -> min is first-seen zero (+0.0)
            let f32_pos_first: Vec<u8> = (0..len)
                .flat_map(|i| {
                    let v: f32 = match i {
                        0 => 0.0,
                        1 => -0.0,
                        _ => ((i + 1) as f32) * 0.25,
                    };
                    v.to_le_bytes()
                })
                .collect();
            let zm_pf =
                compute_scalar_zone_map(TYPE_F32, len as u32, &f32_pos_first, None, false)
                    .unwrap();
            let exp_pf_min = (len as f32) * 0.25;
            assert_eq!(&zm_pf.min[..4], &(0.0f32).to_le_bytes());
            assert_eq!(&zm_pf.max[..4], &exp_pf_min.to_le_bytes());

            let f64_neg_first: Vec<u8> = (0..len)
                .flat_map(|i| {
                    let v: f64 = match i {
                        0 => -0.0,
                        1 => 0.0,
                        _ => -((i + 1) as f64) * 0.25,
                    };
                    v.to_le_bytes()
                })
                .collect();
            let zm_nd =
                compute_scalar_zone_map(TYPE_F64, len as u32, &f64_neg_first, None, false)
                    .unwrap();
            let exp_nd_max = -((len as f64) * 0.25);
            assert_eq!(zm_nd.min, exp_nd_max.to_le_bytes());
            assert_eq!(zm_nd.max, (-0.0f64).to_le_bytes());

            let f64_pos_first: Vec<u8> = (0..len)
                .flat_map(|i| {
                    let v: f64 = match i {
                        0 => 0.0,
                        1 => -0.0,
                        _ => ((i + 1) as f64) * 0.25,
                    };
                    v.to_le_bytes()
                })
                .collect();
            let zm_pd =
                compute_scalar_zone_map(TYPE_F64, len as u32, &f64_pos_first, None, false)
                    .unwrap();
            let exp_pd_min = (len as f64) * 0.25;
            assert_eq!(zm_pd.min, (0.0f64).to_le_bytes());
            assert_eq!(zm_pd.max, exp_pd_min.to_le_bytes());

            // All +inf and all -inf
            let all_pos_inf: Vec<u8> = f32::INFINITY.to_le_bytes().repeat(len);
            let zm_pinf =
                compute_scalar_zone_map(TYPE_F32, len as u32, &all_pos_inf, None, false).unwrap();
            assert_eq!(&zm_pinf.min[..4], &f32::INFINITY.to_le_bytes());
            assert_eq!(&zm_pinf.max[..4], &f32::INFINITY.to_le_bytes());

            let all_neg_inf: Vec<u8> = f64::NEG_INFINITY.to_le_bytes().repeat(len);
            let zm_ninf =
                compute_scalar_zone_map(TYPE_F64, len as u32, &all_neg_inf, None, false).unwrap();
            assert_eq!(zm_ninf.min, f64::NEG_INFINITY.to_le_bytes());
            assert_eq!(zm_ninf.max, f64::NEG_INFINITY.to_le_bytes());

            // All NaN -> HAS_NAN set and min/max carry canonical quiet-NaN bytes
            let all_nan32: Vec<u8> = f32::NAN.to_le_bytes().repeat(len);
            let zm_nan32 =
                compute_scalar_zone_map(TYPE_F32, len as u32, &all_nan32, None, false).unwrap();
            assert_ne!(zm_nan32.flags & COL_FLAG_ZONE_HAS_NAN, 0);
            assert_eq!(&zm_nan32.min[..4], &0x7FC0_0000u32.to_le_bytes());

            let all_nan64: Vec<u8> = f64::NAN.to_le_bytes().repeat(len);
            let zm_nan64 =
                compute_scalar_zone_map(TYPE_F64, len as u32, &all_nan64, None, false).unwrap();
            assert_ne!(zm_nan64.flags & COL_FLAG_ZONE_HAS_NAN, 0);
            assert_eq!(zm_nan64.min, 0x7FF8_0000_0000_0000u64.to_le_bytes());
        }
    }

    // 1b. Nullable ZoneMaps with unpadded 1..=17-byte validity bitmaps (3, 17, 64, 65, 130 rows).
    for &n_rows in &[3usize, 17, 64, 65, 130] {
        let bm_len = n_rows.div_ceil(8);
        let mut bm = vec![0u8; bm_len];
        let f64_raw: Vec<u8> = (0..n_rows)
            .flat_map(|i| {
                if i % 6 == 0 {
                    f64::NAN.to_le_bytes() // masked out by validity bit = 0
                } else {
                    if i % 2 == 1 {
                        bm[i / 8] |= 1u8 << (i % 8);
                    }
                    ((i as f64) - 5.0).to_le_bytes()
                }
            })
            .collect();
        let zm = compute_scalar_zone_map(TYPE_F64, n_rows as u32, &f64_raw, Some(&bm), false)
            .unwrap();
        assert_eq!(zm.flags & COL_FLAG_ZONE_ALL_NULL, 0);
        assert_eq!(zm.min, (-4.0f64).to_le_bytes());
        // Mark at least two rows valid (row 1 -> -4.0, and last row if different)
        bm[0] |= 1u8 << 1;
        if n_rows > 2 {
            bm[(n_rows - 1) / 8] |= 1u8 << ((n_rows - 1) % 8);
        }
        let zm2 = compute_scalar_zone_map(TYPE_F64, n_rows as u32, &f64_raw, Some(&bm), false)
            .unwrap();
        assert_eq!(zm2.flags & COL_FLAG_ZONE_ALL_NULL, 0);
        let mut expected_vals = Vec::new();
        for i in 0..n_rows {
            if (bm[i / 8] >> (i % 8)) & 1 != 0 {
                expected_vals.push((i as f64) - 5.0);
            }
        }
        let emin = expected_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let emax = expected_vals
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(zm2.min, emin.to_le_bytes());
        assert_eq!(zm2.max, emax.to_le_bytes());
    }

    // 2. FOR w=0 constant roundtrip and non-constant rejection across all integer/timestamp dtypes.
    let bp_for0 = BitpackParam {
        bit_width: 0,
        zigzag: false,
        for_mode: true,
    };
    for &(dtype_id, w_bytes) in &[
        (TYPE_U8, 1usize),
        (TYPE_I8, 1),
        (TYPE_U16, 2),
        (TYPE_I16, 2),
        (TYPE_U32, 4),
        (TYPE_I32, 4),
        (TYPE_U64, 8),
        (TYPE_I64, 8),
        (TYPE_TIMESTAMP_US, 8),
        (TYPE_TIMESTAMP_NS, 8),
    ] {
        let elem = vec![0x2Au8; w_bytes];
        let raw = elem.repeat(137);
        let mut enc = vec![0u8; bitpack_encoded_len_param(137, bp_for0)];
        bitpack_encode_into(dtype_id, bp_for0, &raw, &mut enc).unwrap();
        let mut dec = vec![0u8; raw.len()];
        bitpack_decode_into(dtype_id, bp_for0, &enc, 137, &mut dec).unwrap();
        assert_eq!(dec, raw);

        // Non-constant input must be rejected
        let mut bad = raw.clone();
        bad[w_bytes] ^= 1;
        assert!(bitpack_encode_into(dtype_id, bp_for0, &bad, &mut enc).is_err());
    }

    // 3. Large parallel BITPACK roundtrip (`full_128 >= 2048` + full_8 + tail) across widths 1..=63.
    let big_n = 263_173usize; // 2056 * 128 + 5 * 8 + 5
    for w in [1u8, 4, 7, 8, 10, 12, 16, 20, 24] {
        let mask = (1u32 << w) - 1;
        let raw_u32_big: Vec<u8> = (0..big_n)
            .flat_map(|i| ((i as u32).wrapping_mul(7919) & mask).to_le_bytes())
            .collect();
        let bp = BitpackParam {
            bit_width: w,
            zigzag: false,
            for_mode: false,
        };
        let mut enc = vec![0u8; bitpack_encoded_len_param(big_n, bp)];
        bitpack_encode_into(TYPE_U32, bp, &raw_u32_big, &mut enc).unwrap();
        let mut dec = vec![0u8; raw_u32_big.len()];
        bitpack_decode_into(TYPE_U32, bp, &enc, big_n, &mut dec).unwrap();
        assert_eq!(dec, raw_u32_big, "u32 width={w} parallel roundtrip mismatch");
    }

    for w in [33u8, 40, 48, 56, 63] {
        let mask = (1u64 << w) - 1;
        let raw_u64_big: Vec<u8> = (0..big_n)
            .flat_map(|i| ((i as u64).wrapping_mul(1_000_003) & mask).to_le_bytes())
            .collect();
        let bp = BitpackParam {
            bit_width: w,
            zigzag: false,
            for_mode: false,
        };
        let mut enc = vec![0u8; bitpack_encoded_len_param(big_n, bp)];
        bitpack_encode_into(TYPE_U64, bp, &raw_u64_big, &mut enc).unwrap();
        let mut dec = vec![0u8; raw_u64_big.len()];
        bitpack_decode_into(TYPE_U64, bp, &enc, big_n, &mut dec).unwrap();
        assert_eq!(dec, raw_u64_big, "u64 width={w} parallel roundtrip mismatch");
    }
}

#[test]
fn test_open_from_dir_spans_invariants_duplicates_bitset_oom_and_zero_dim() {
    use crate::ldv2::reader::{DirChunkMeta, DirColumnSpec};

    let nrows = 8usize;
    let a: Vec<u8> = (0..nrows as i64).flat_map(|v| v.to_le_bytes()).collect();
    let b: Vec<u8> = (0..nrows as i64)
        .flat_map(|v| (v * 2).to_le_bytes())
        .collect();
    let ft: Vec<u8> = vec![0u8; nrows * 2 * 3 * 4];
    let w = write_chunk_to_vec(
        nrows as u32,
        vec![
            ColumnInput::scalar(0, "p0", TYPE_I64, a.clone()),
            ColumnInput::scalar(1, "s1", TYPE_I64, b).standalone(),
            ColumnInput {
                column_id: 2,
                name: "ft".into(),
                payload: ColumnPayload::FixedTensor {
                    elem_dtype_id: TYPE_F32,
                    shape: vec![2, 3],
                    data: ft,
                },
                validity: None,
                codec_id: CODEC_NONE,
                codec_param: 0,
                force_standalone: true,
                explicit_group_id: None,
                align_4k: false,
            },
        ],
        &ChunkWriteOptions::default(),
    )
    .unwrap();
    let entry = build_base_chunk_dir_entry(&w).unwrap();
    let meta = DirChunkMeta::from(&entry.header);
    let base_specs = vec![
        DirColumnSpec {
            file_local_column_id: 0,
            name: "p0".into(),
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: Some(w.columns[0].group_id),
            group_field_off: w.columns[0].group_field_off,
            byte_width: 8,
        },
        DirColumnSpec {
            file_local_column_id: 1,
            name: "s1".into(),
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            group_id: None,
            group_field_off: 0,
            byte_width: 8,
        },
        DirColumnSpec {
            file_local_column_id: 2,
            name: "ft".into(),
            logical_type_id: TYPE_FIXED_TENSOR,
            elem_dtype_id: TYPE_F32,
            list_depth: 0,
            shape: vec![2, 3],
            group_id: None,
            group_field_off: 0,
            byte_width: 24,
        },
    ];

    // 1. Duplicate column name rejected.
    let mut dup_name = base_specs.clone();
    dup_name[1].name = "p0".into();
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(&meta, &entry.spans, &dup_name, vec![], None, false),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // 2. Duplicate file_local_column_id rejected.
    let mut dup_id = base_specs.clone();
    dup_id[1].file_local_column_id = 0;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(&meta, &entry.spans, &dup_id, vec![], None, false),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // 3. Duplicate (SPAN_KIND_COLUMN, id) rejected.
    let mut dup_col_span = entry.spans.clone();
    let col_span_clone = *dup_col_span
        .iter()
        .find(|s| s.kind == SPAN_KIND_COLUMN && s.id == 1)
        .unwrap();
    dup_col_span.push(col_span_clone);
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(&meta, &dup_col_span, &base_specs, vec![], None, false),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // 4. Bitset OOM bomb: striped span claiming frame_count > MAX_FRAME_COUNT rejected before allocation.
    let mut oom_meta = meta.clone();
    oom_meta.chunk_bytes = u64::MAX / 2;
    let mut oom_spans = entry.spans.clone();
    let s1_pos = oom_spans
        .iter()
        .position(|s| s.kind == SPAN_KIND_COLUMN && s.id == 1)
        .unwrap();
    oom_spans[s1_pos].flags |= DIR_SPAN_HAS_STRIPE_CRCS;
    oom_spans[s1_pos].stripe_shift = 16;
    oom_spans[s1_pos].frame_count = MAX_FRAME_COUNT + 1;
    oom_spans[s1_pos].data_len = (MAX_FRAME_COUNT as u64 + 1) * 65_536;
    oom_spans[s1_pos].frame_table_rel_off =
        oom_spans[s1_pos].data_rel_off + oom_spans[s1_pos].data_len;
    oom_spans[s1_pos].region_len =
        oom_spans[s1_pos].frame_table_rel_off + (oom_spans[s1_pos].frame_count as u64) * 4;
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(&oom_meta, &oom_spans, &base_specs, vec![], None, false),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // 5. Zero dimension in TYPE_FIXED_TENSOR shape rejected.
    let mut zero_dim_specs = base_specs.clone();
    zero_dim_specs[2].shape = vec![0, 3];
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta,
            &entry.spans,
            &zero_dim_specs,
            vec![],
            None,
            false
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // 6. Mismatched byte_width on PACKED_GROUP_MEMBER rejected.
    let mut bad_width_specs = base_specs.clone();
    bad_width_specs[0].byte_width = 4; // TYPE_I64 expects 8
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(
            &meta,
            &entry.spans,
            &bad_width_specs,
            vec![],
            None,
            false
        ),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // 7. Truncated unframed data_len rejected (prevents slice-bounds panic).
    let mut trunc_spans = entry.spans.clone();
    trunc_spans[s1_pos].flags &= !DIR_SPAN_HAS_STRIPE_CRCS;
    trunc_spans[s1_pos].stripe_shift = 0;
    trunc_spans[s1_pos].frame_count = 0;
    trunc_spans[s1_pos].data_len = 4; // < 8 rows * 8 B
    assert!(matches!(
        ChunkReaderV2::open_from_dir_spans(&meta, &trunc_spans, &base_specs, vec![], None, false),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // 8. Writer rejects explicit_group_id + non-CODEC_NONE column codec_id.
    let bad_col = ColumnInput {
        column_id: 0,
        name: "g".into(),
        payload: ColumnPayload::Scalar {
            logical_type_id: TYPE_I64,
            data: a,
        },
        validity: None,
        codec_id: CODEC_ZSTD,
        codec_param: 1,
        explicit_group_id: Some(0),
        force_standalone: false,
        align_4k: false,
    };
    let err =
        write_chunk_to_vec(nrows as u32, vec![bad_col], &ChunkWriteOptions::default()).unwrap_err();
    assert!(
        matches!(err, Ldv2Error::InvalidArgument(ref msg) if msg.contains("group_codecs")),
        "expected InvalidArgument directing to group_codecs, got {err:?}"
    );
}

#[test]
fn test_temporal_array_strict_descriptor_and_all_nan_zone_map() {
    use crate::ldv2::codecs::compute_scalar_zone_map;

    // ENC_TEMPORAL_ARRAY requires elem_dtype_id == TYPE_BINARY && list_depth == 1.
    let mut desc = ColumnDescriptor {
        column_id: 0,
        name_str_off: 0,
        name_str_len: 0,
        encoding_id: ENC_TEMPORAL_ARRAY,
        logical_type_id: TYPE_TEMPORAL_ARRAY,
        elem_dtype_id: TYPE_BINARY,
        codec_id: CODEC_NONE,
        codec_param: 0,
        flags: 0,
        list_depth: 1,
        shape_ndim: 0,
        shape_off: 0,
        group_id: u32::MAX,
        group_field_off: 0,
        region_off: 0,
        region_len: 0,
        validity_off: 0,
        validity_len: 0,
        offsets_off: 0,
        offsets_len: 0,
        data_off: 0,
        data_len: 0,
        frame_table_off: 0,
        frame_count: 0,
        validity_crc32c: 0,
        offsets_crc32c: 0,
        frame_table_crc32c: 0,
        null_count: 0,
        zone_min: [0u8; 8],
        zone_max: [0u8; 8],
        total_elements: 0,
        uncompressed_bytes: 0,
        stripe_shift: 0,
        reserved: [0u8; 15],
    };
    assert!(validate_column_type_encoding_combo(&desc).is_ok());
    desc.list_depth = 0;
    assert!(matches!(
        validate_column_type_encoding_combo(&desc),
        Err(Ldv2Error::InvalidFormat(_))
    ));
    desc.list_depth = 1;
    desc.elem_dtype_id = TYPE_I32;
    assert!(matches!(
        validate_column_type_encoding_combo(&desc),
        Err(Ldv2Error::InvalidFormat(_))
    ));

    // All-NaN float column produces canonical NaN zone-map min/max bytes so pruning works accurately.
    let all_nan_f32: Vec<u8> = [f32::NAN, f32::NAN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let zm = compute_scalar_zone_map(TYPE_F32, 2, &all_nan_f32, None, false).unwrap();
    assert_ne!(zm.flags & COL_FLAG_ZONE_HAS_NAN, 0);
    assert!(f32::from_le_bytes(zm.min[..4].try_into().unwrap()).is_nan());
    assert!(f32::from_le_bytes(zm.max[..4].try_into().unwrap()).is_nan());
    assert!(zone_map_can_prune(
        TYPE_F32,
        &zm,
        ZonePredicate::Eq(ZoneValue::F64(0.0))
    ));
    assert!(!zone_map_can_prune(
        TYPE_F32,
        &zm,
        ZonePredicate::Ne(ZoneValue::F64(0.0))
    ));
}

#[test]
fn test_p0_1_stripe_granular_1rtt_remote_take_and_corruption_detection() {
    use crate::ldv2::manifest::build_base_chunk_dir_entry;
    use crate::ldv2::reader::{DirChunkMeta, DirColumnSpec};
    use crate::ldv2::store::Ldv2Store;

    // Build a 4 MiB unframed striped f32[64] embedding column (16,384 rows x 256 B = 4 MiB, 16 stripes @ 256 KiB)
    let nrows = 16_384u32;
    let dim = 64usize;
    let mut emb = Vec::with_capacity((nrows as usize) * dim * 4);
    for r in 0..nrows {
        for d in 0..dim {
            let v = (r as f32) * 100.0 + (d as f32);
            emb.extend_from_slice(&v.to_le_bytes());
        }
    }
    let cols = vec![ColumnInput {
        column_id: 0,
        name: "emb".into(),
        payload: ColumnPayload::FixedTensor {
            elem_dtype_id: TYPE_F32,
            shape: vec![dim as u32],
            data: emb,
        },
        validity: None,
        codec_id: CODEC_NONE,
        codec_param: 0,
        explicit_group_id: None,
        force_standalone: true,
        align_4k: false,
    }];
    let mut opts = ChunkWriteOptions::default();
    opts.enable_stripe_crcs = true;
    opts.stripe_shift = Some(18); // 256 KiB stripes -> 16 stripes across 4 MiB
    let w = write_chunk_to_vec(nrows, cols, &opts).unwrap();
    assert!(w.columns[0].has_stripe_crcs());
    assert_eq!(w.columns[0].stripe_shift, 18);
    assert_eq!(w.columns[0].frame_count, 16);

    let entry = build_base_chunk_dir_entry(&w).unwrap();
    let specs = vec![DirColumnSpec {
        file_local_column_id: 0,
        name: "emb".into(),
        logical_type_id: TYPE_FIXED_TENSOR,
        elem_dtype_id: TYPE_F32,
        list_depth: 0,
        shape: vec![dim as u32],
        group_id: None,
        group_field_off: 0,
        byte_width: (dim * 4) as u32,
    }];

    // Upload to in-memory cloud store (zero-footer 1-RTT path)
    let store = Ldv2Store::open("memory://p0-1-stripe-take", &HashMap::new(), false, None).unwrap();
    store.put("chunks/c0.ld2", w.bytes.clone(), false).unwrap();
    let meta = DirChunkMeta::from(&entry.header);

    // Target row 5000 (inside stripe 4 of 16) -> must fetch ONLY 1 stripe (256 KiB) + 64B stripe table, NOT 4 MiB!
    let target_row = 5000u32;
    let (decoded, bytes_fetched, http_reqs) = store
        .read_chunk_columns_zero_footer(
            "chunks/c0.ld2",
            "c0",
            &meta,
            &entry.spans,
            &specs,
            Some(&[target_row]),
            None,
            false,
        )
        .unwrap();
    assert!(
        bytes_fetched <= 300 * 1024,
        "expected 1-stripe fetch (~256 KiB), got {bytes_fetched} bytes (full column is 4 MiB!)"
    );
    assert!(
        http_reqs <= 2,
        "expected 1 RTT (<=2 ranges), got {http_reqs}"
    );
    match &decoded[0].values {
        DecodedValues::Fixed { data, .. } => {
            assert_eq!(data.len(), dim * 4);
            let first_val = f32::from_le_bytes(data[0..4].try_into().unwrap());
            let last_val = f32::from_le_bytes(data[(dim - 1) * 4..dim * 4].try_into().unwrap());
            assert_eq!(first_val, (target_row as f32) * 100.0);
            assert_eq!(last_val, (target_row as f32) * 100.0 + ((dim - 1) as f32));
        }
        other => panic!("expected Fixed tensor, got {other:?}"),
    }

    // Flip 1 byte in stripe 4 (the touched stripe) -> MUST fail with Corruption!
    let mut bad_bytes = w.bytes.clone();
    let corrupt_off = (w.columns[0].data_off as usize) + (target_row as usize) * dim * 4 + 7;
    bad_bytes[corrupt_off] ^= 0xFF;
    store.put("chunks/c0_bad.ld2", bad_bytes, false).unwrap();
    let err = store
        .read_chunk_columns_zero_footer(
            "chunks/c0_bad.ld2",
            "c0_bad",
            &meta,
            &entry.spans,
            &specs,
            Some(&[target_row]),
            None,
            false,
        )
        .unwrap_err();
    assert!(
        matches!(err, Ldv2Error::Corruption(_)),
        "expected Corruption on tampered stripe, got {err:?}"
    );
}

#[test]
fn test_p0_3_wide_schema_avoids_column_group_read_amp() {
    let nrows = 64u32;
    // Narrow 2-column schema (12 B/row <= 24 B, <= 3 cols) -> still auto-packs into ColumnGroup 0!
    let narrow = vec![
        ColumnInput::scalar(0, "id", TYPE_I64, vec![0u8; (nrows as usize) * 8]),
        ColumnInput::scalar(1, "score", TYPE_F32, vec![0u8; (nrows as usize) * 4]),
    ];
    let w_narrow = write_chunk_to_vec(nrows, narrow, &ChunkWriteOptions::default()).unwrap();
    assert_eq!(w_narrow.groups.len(), 1);
    assert_eq!(w_narrow.columns[0].encoding_id, ENC_PACKED_GROUP_MEMBER);
    assert_eq!(w_narrow.columns[1].encoding_id, ENC_PACKED_GROUP_MEMBER);

    // Wide 10-column scalar schema (80 B/row > 24 B) -> stays standalone to avoid 10x projection read amp!
    let wide: Vec<ColumnInput> = (0..10u32)
        .map(|i| {
            ColumnInput::scalar(
                i,
                format!("f{i}"),
                TYPE_F64,
                vec![0u8; (nrows as usize) * 8],
            )
        })
        .collect();
    let w_wide = write_chunk_to_vec(nrows, wide, &ChunkWriteOptions::default()).unwrap();
    assert!(
        w_wide.groups.is_empty(),
        "wide schema should not auto-pack into ColumnGroup 0"
    );
    for c in &w_wide.columns {
        assert_eq!(c.encoding_id, ENC_FIXED_WIDTH);
    }
}

#[test]
fn test_mmap_magic_checked_skips_double_hash_and_self_heals() {
    use crate::ldv2::cache::NodeCache;
    use crate::ldv2::store::Ldv2Store;
    use std::sync::Arc;

    let n = 256u32;
    let payload: Vec<u8> = (0..n)
        .flat_map(|i| (i.wrapping_mul(2654435761) as i64).to_le_bytes())
        .collect();
    let cols = vec![ColumnInput::scalar(0, "x", TYPE_I64, payload.clone())];

    // 1. Modern chunk with stripe CRCs enabled -> is_payload_integrity_protected() == true
    let w_protected = write_chunk_to_vec(n, cols.clone(), &ChunkWriteOptions::default()).unwrap();
    let w_other = write_chunk_to_vec(
        n,
        vec![ColumnInput::scalar(
            0,
            "x",
            TYPE_I64,
            vec![0xAB; payload.len()],
        )],
        &ChunkWriteOptions::default(),
    )
    .unwrap();

    // 2. Legacy unprotected chunk (enable_stripe_crcs=false, unframed, unencrypted)
    let mut legacy_opts = ChunkWriteOptions::default();
    legacy_opts.enable_stripe_crcs = false;
    let w_legacy = write_chunk_to_vec(n, cols, &legacy_opts).unwrap();

    let cdir = tempfile::tempdir().unwrap();
    let uri = format!(
        "memory://mmap-magic-opt-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let cache =
        Arc::new(NodeCache::open(cdir.path(), &uri, 1024 * 1024, 64 * 1024 * 1024).unwrap());
    let store = Ldv2Store::open(
        &uri,
        &std::collections::HashMap::new(),
        false,
        Some(Arc::clone(&cache)),
    )
    .unwrap();
    store
        .put("chunks/protected.ld2", w_protected.bytes.clone(), false)
        .unwrap();
    store
        .put("chunks/legacy.ld2", w_legacy.bytes.clone(), false)
        .unwrap();

    // Warm cache with protected chunk
    let r1 = store
        .open_chunk_reader_remote("chunks/protected.ld2", "k-protected", None, false)
        .unwrap();
    assert!(r1.is_payload_integrity_protected());
    drop(r1);

    // Flip ONLY the trailing 8-byte xxh3_64 digest inside the .ldcb footer (keeping LDCB magic/version).
    // Because the chunk is end-to-end stripe-CRC protected, try_open_cached_full_chunk MUST skip the
    // redundant xxh3_64 sweep (0 evictions!) and still open & verify via LDV2 header/footer + stripe CRCs.
    let mut ldcb_files = walkdir_ldcb(cdir.path());
    assert_eq!(ldcb_files.len(), 1);
    let prot_ldcb = ldcb_files.pop().unwrap();
    {
        let mut raw = std::fs::read(&prot_ldcb).unwrap();
        let len = raw.len();
        raw[len - 1] ^= 0xFF;
        std::fs::write(&prot_ldcb, &raw).unwrap();
    }
    let ev_before = cache.stats.snapshot().cache_corrupt_evictions;
    let r2 = store
        .open_chunk_reader_remote("chunks/protected.ld2", "k-protected", None, false)
        .unwrap();
    assert_eq!(
        cache.stats.snapshot().cache_corrupt_evictions,
        ev_before,
        "protected chunk mmap hit must skip redundant xxh3_64 sweep"
    );
    let dec_ok = r2.read_columns(&["x"]).unwrap();
    match &dec_ok[0].values {
        DecodedValues::Fixed { data, .. } => assert_eq!(data.as_slice(), payload.as_slice()),
        other => panic!("unexpected decoded values: {other:?}"),
    }
    drop(r2);

    // Now corrupt a byte INSIDE the column payload in the cached .ldcb file:
    //  a) Direct reader read MUST reject via stripe CRC32C (never returns silent corruption!)
    //  b) read_chunk_columns_remote MUST catch stripe Corruption, evict cache, and self-heal from remote!
    let data_off = if !w_protected.groups.is_empty() {
        w_protected.groups[0].data_off as usize
    } else {
        w_protected.columns[0].data_off as usize
    };
    {
        let mut raw = std::fs::read(&prot_ldcb).unwrap();
        raw[data_off + 17] ^= 0xFF;
        std::fs::write(&prot_ldcb, &raw).unwrap();
    }
    let r_bad = store
        .open_chunk_reader_remote("chunks/protected.ld2", "k-protected", None, false)
        .unwrap();
    let err = r_bad.read_columns(&["x"]).unwrap_err();
    assert!(
        matches!(err, Ldv2Error::Corruption(_)),
        "expected stripe CRC32C Corruption on mid-payload bitflip, got {err:?}"
    );
    drop(r_bad);

    let ev_before_heal = cache.stats.snapshot().cache_corrupt_evictions;
    let (healed, fetched, _) = store
        .read_chunk_columns_remote(
            "chunks/protected.ld2",
            "k-protected",
            w_protected.bytes.len() as u64,
            &[0],
            &["x".to_string()],
            None,
            None,
            false,
        )
        .unwrap();
    assert!(
        fetched > 0,
        "corrupt cached payload must trigger remote re-fetch"
    );
    assert!(
        cache.stats.snapshot().cache_corrupt_evictions > ev_before_heal,
        "corrupt cached payload must increment cache_corrupt_evictions"
    );
    match &healed[0].values {
        DecodedValues::Fixed { data, .. } => assert_eq!(data.as_slice(), payload.as_slice()),
        other => panic!("unexpected healed values: {other:?}"),
    }

    // Swapped valid chunk in cache -> open_chunk_reader_remote_verified MUST detect chunk_uuid /
    // footer_auth_or_blake3 mismatch, evict the swapped entry, and heal from remote!
    cache
        .put_verified_exact("k-protected", &w_other.bytes)
        .unwrap();
    let r_verified = store
        .open_chunk_reader_remote_verified(
            "chunks/protected.ld2",
            "k-protected",
            None,
            false,
            Some((
                w_protected.header.chunk_uuid,
                w_protected.footer_auth_or_blake3,
            )),
        )
        .unwrap();
    assert_eq!(r_verified.header.chunk_uuid, w_protected.header.chunk_uuid);
    drop(r_verified);

    // 3. Legacy unprotected chunk MUST fall back to xxh3_64 verification on cache open,
    // immediately evicting and healing even a mid-payload bitflip!
    let r_leg = store
        .open_chunk_reader_remote("chunks/legacy.ld2", "k-legacy", None, false)
        .unwrap();
    assert!(!r_leg.is_payload_integrity_protected());
    drop(r_leg);

    let leg_data_off = if !w_legacy.groups.is_empty() {
        w_legacy.groups[0].data_off as usize
    } else {
        w_legacy.columns[0].data_off as usize
    };
    for entry in walkdir_ldcb(cdir.path()) {
        let mut raw = std::fs::read(&entry).unwrap();
        if raw.len() == w_legacy.bytes.len() + 16 && raw[..64] == w_legacy.bytes[..64] {
            raw[leg_data_off + 11] ^= 0xFF;
            std::fs::write(&entry, &raw).unwrap();
        }
    }
    let ev_leg_before = cache.stats.snapshot().cache_corrupt_evictions;
    let r_leg_healed = store
        .open_chunk_reader_remote("chunks/legacy.ld2", "k-legacy", None, false)
        .unwrap();
    assert!(
        cache.stats.snapshot().cache_corrupt_evictions > ev_leg_before,
        "legacy unprotected chunk MUST fall back to xxh3_64 and evict mid-payload corruption"
    );
    let dec_leg = r_leg_healed.read_columns(&["x"]).unwrap();
    match &dec_leg[0].values {
        DecodedValues::Fixed { data, .. } => assert_eq!(data.as_slice(), payload.as_slice()),
        other => panic!("unexpected legacy healed values: {other:?}"),
    }
}

#[test]
fn test_store_path_guards_and_zone_map_complex64_and_missing_flid() {
    use crate::ldv2::codecs::{zone_map_can_prune, ZoneMapStats, ZonePredicate, ZoneValue};
    use crate::ldv2::format::TYPE_COMPLEX64;
    use crate::ldv2::store::Ldv2Store;

    // 1. LocalPosixStore rejects .commit.lock and .tmp writes, rejects double-slash prefixes,
    //    and permits GC sweep (list_prefix + delete) of refs/.tmp/ orphans.
    let dir = tempfile::tempdir().unwrap();
    let empty_opts = HashMap::new();
    let store = Ldv2Store::open(dir.path().to_str().unwrap(), &empty_opts, false, None).unwrap();
    assert!(store
        .put_if_not_exists(".commit.lock", b"x".to_vec(), false)
        .is_err());
    assert!(store
        .put_if_not_exists("chunks/.tmp.123", b"x".to_vec(), false)
        .is_err());
    assert!(store
        .put_if_not_exists("refs/.tmp/orphan", b"x".to_vec(), false)
        .is_err());
    assert!(store.delete(".commit.lock").is_err());
    assert!(store.list_prefix("refs//").is_err());

    let refs_tmp = dir.path().join("refs").join(".tmp");
    std::fs::create_dir_all(&refs_tmp).unwrap();
    std::fs::write(refs_tmp.join("stale.tmp"), b"orphan").unwrap();
    let listed = store.list_prefix("refs/.tmp/").unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].path, "refs/.tmp/stale.tmp");
    store.delete("refs/.tmp/stale.tmp").unwrap();
    assert!(store.list_prefix("refs/.tmp/").unwrap().is_empty());

    // 2. zone_map_can_prune must never prune TYPE_COMPLEX64.
    let stats = ZoneMapStats {
        flags: COL_FLAG_HAS_ZONE_MAP,
        min: [0u8; 8],
        max: [0u8; 8],
    };
    assert!(!zone_map_can_prune(
        TYPE_COMPLEX64,
        &stats,
        ZonePredicate::Eq(ZoneValue::F64(1.0)),
    ));

    // 3. read_chunk_columns_remote_with_spans_verified rejects missing flid cleanly.
    let payload: Vec<u8> = [1i64, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk = write_chunk_to_vec(
        3,
        vec![ColumnInput::scalar(0, "a", TYPE_I64, payload)],
        &ChunkWriteOptions::default(),
    )
    .unwrap();
    store
        .put_if_not_exists("chunks/00/missing_flid.ld2", chunk.bytes.clone(), false)
        .unwrap();
    let err = store
        .read_chunk_columns_remote_with_spans_verified(
            "chunks/00/missing_flid.ld2",
            "missing_flid_cache",
            chunk.bytes.len() as u64,
            &[99],
            &[],
            None,
            None,
            chunk.footer_off,
            chunk.footer_len,
            None,
            false,
            None,
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("not found in chunk"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_zero_copy_dlpack_slice_and_mmap_take_advise() {
    let dir = tempfile::tempdir().unwrap();
    let chunk_path = dir.path().join("zc_dlpack.ld2");

    // 4096 rows x 64 f32 = 1 MiB unframed uncompressed standalone tensor + LZ4 scalar + bool
    let num_rows: u32 = 4096;
    let dim: usize = 64;
    let mut tensor_bytes = Vec::with_capacity(num_rows as usize * dim * 4);
    for r in 0..num_rows {
        for c in 0..dim {
            let val = (r as f32) + (c as f32) * 0.01;
            tensor_bytes.extend_from_slice(&val.to_le_bytes());
        }
    }
    let ids: Vec<u8> = (0..num_rows as i64).flat_map(|v| v.to_le_bytes()).collect();
    let mut bool_col =
        ColumnInput::scalar(2, "flag", TYPE_BOOL, vec![1u8; num_rows as usize]).standalone();
    bool_col.codec_id = CODEC_NONE;
    let lz4_col = ColumnInput::scalar(1, "id_lz4", TYPE_I64, ids.clone())
        .standalone()
        .with_codec(CODEC_LZ4, 0);
    let tensor_col = ColumnInput {
        column_id: 0,
        name: "x".to_string(),
        payload: ColumnPayload::FixedTensor {
            elem_dtype_id: TYPE_F32,
            shape: vec![dim as u32],
            data: tensor_bytes.clone(),
        },
        validity: None,
        codec_id: CODEC_NONE,
        codec_param: 0,
        force_standalone: true,
        explicit_group_id: None,
        align_4k: false,
    };

    let mut opts = ChunkWriteOptions::default();
    opts.stripe_shift = Some(16); // 64 KiB stripes
    let written = write_chunk_to_vec(num_rows, vec![tensor_col, lz4_col, bool_col], &opts).unwrap();
    std::fs::write(&chunk_path, &written.bytes).unwrap();

    let reader = ChunkReaderV2::open_file(&chunk_path, None).unwrap();

    // 1. Standalone uncompressed f32 tensor returns a true zero-copy mmap slice.
    let zc = reader
        .read_column_dlpack_slice("x")
        .unwrap()
        .expect("expected zero-copy mmap DLPack slice for uncompressed fixed tensor");
    assert_eq!(zc.logical_type_id, TYPE_FIXED_TENSOR);
    assert_eq!(zc.dlpack_dtype_id, TYPE_F32);
    assert_eq!(zc.shape, vec![i64::from(num_rows), dim as i64]);
    assert_eq!(zc.len, tensor_bytes.len());
    assert_eq!(
        &zc.backing.as_slice()[zc.offset..zc.offset + zc.len],
        &tensor_bytes[..]
    );

    // 2. Compressed and BOOL columns return Ok(None) so caller falls back to Owned decode.
    assert!(reader.read_column_dlpack_slice("id_lz4").unwrap().is_none());
    assert!(reader.read_column_dlpack_slice("flag").unwrap().is_none());

    // 3. Multi-column mmap take_columns_rows exercises advise_take_rows across striped & framed cols.
    let take_idx = [3u32, 1024, 2048, 4095];
    let cols = reader
        .take_columns_rows(&["x", "id_lz4", "flag"], &take_idx)
        .unwrap();
    assert_eq!(cols.len(), 3);
    assert_eq!(cols[0].num_rows, 4);
    assert_eq!(cols[1].num_rows, 4);
    assert_eq!(cols[2].num_rows, 4);
    match &cols[1].values {
        DecodedValues::Fixed { data, .. } => {
            let (chunks, rem) = data.as_chunks::<8>();
            assert!(rem.is_empty());
            let got: Vec<i64> = chunks.iter().map(|&c| i64::from_le_bytes(c)).collect();
            assert_eq!(got, vec![3, 1024, 2048, 4095]);
        }
        other => panic!("unexpected decoded values: {other:?}"),
    }
}
