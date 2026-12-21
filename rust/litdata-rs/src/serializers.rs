//! High-ROI GIL-free Rust serializer accelerations for `litdata.streaming.serializers`.
//!
//! Accelerated codecs (100% wire-compatible with the Python fallbacks):
//! 1. `JsonSerializer` compact binary + legacy JSON codec (`_NEST_*` / `_REC_*`).
//! 2. Pure-Rust SIMD JPEG decoder (`zune-jpeg`) with native EXIF orientation (1..=8),
//!    fast APP1 EXIF & IJG DQT quality scanner, and Rayon-parallel `JPEGArray` / batch decode.
//! 3. `GraphSerializer` binary `LDGR` v1/v2/v3 framing pack/unpack.
//! 4. `TensorSerializer` (big-endian) & `NumpySerializer` (little-endian) header pack/parse.

#[cfg(feature = "python")]
use rayon::prelude::*;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

// =============================================================================
// 1. Compact Nested Binary + JSON Constants (matching serializers.py)
// =============================================================================

#[cfg(feature = "python")]
const NEST_JSON: u8 = 0;
#[cfg(feature = "python")]
const NEST_STRS: u8 = 1;
#[cfg(feature = "python")]
const NEST_I64S: u8 = 2;
#[cfg(feature = "python")]
const NEST_F64S: u8 = 3;
#[cfg(feature = "python")]
const NEST_BOOLS: u8 = 4;
#[cfg(feature = "python")]
const NEST_DICT: u8 = 5;
#[cfg(feature = "python")]
const NEST_RECS: u8 = 6;
#[cfg(feature = "python")]
const NEST_STR: u8 = 7;
#[cfg(feature = "python")]
const NEST_I64: u8 = 8;
#[cfg(feature = "python")]
const NEST_F64: u8 = 9;
#[cfg(feature = "python")]
const NEST_BOOL: u8 = 10;
#[cfg(feature = "python")]
const NEST_NONE: u8 = 11;

#[cfg(feature = "python")]
const REC_NONE: u8 = 0x10;
#[cfg(feature = "python")]
const REC_STR: u8 = 0x11;
#[cfg(feature = "python")]
const REC_I64: u8 = 0x12;
#[cfg(feature = "python")]
const REC_F64: u8 = 0x13;
#[cfg(feature = "python")]
const REC_BOOL: u8 = 0x14;

// =============================================================================
// 2. Pure-Rust JPEG Marker Scanner, EXIF Orientation & IJG Quality Estimator
// =============================================================================

const JPEG_STD_LUMA_QT: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const JPEG_ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Fast JPEG marker scan for an APP1 (`0xFFE1`) `Exif` segment.
#[inline]
pub fn jpeg_has_exif_app1_bytes(data: &[u8]) -> bool {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return false;
    }
    let mut idx = 2usize;
    while idx + 4 <= data.len() {
        if data[idx] != 0xFF {
            return false;
        }
        while idx + 1 < data.len() && data[idx + 1] == 0xFF {
            idx += 1;
        }
        if idx + 1 >= data.len() {
            return false;
        }
        let marker = data[idx + 1];
        if marker == 0xDA || marker == 0xD9 {
            return false;
        }
        if marker == 0x00 || marker == 0x01 || marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
            idx += 2;
            continue;
        }
        if idx + 4 > data.len() {
            return false;
        }
        let seg_len = u16::from_be_bytes([data[idx + 2], data[idx + 3]]) as usize;
        if seg_len < 2 {
            return false;
        }
        if marker == 0xE1 && idx + 8 <= data.len() && &data[idx + 4..idx + 8] == b"Exif" {
            return true;
        }
        idx = idx.saturating_add(2 + seg_len);
    }
    false
}

/// Parse EXIF Orientation tag (`0x0112`) from a JPEG's APP1 Exif TIFF IFD0.
/// Returns `1..=8`, or `1` (upright / no transform) if absent or unreadable.
pub fn jpeg_exif_orientation_bytes(data: &[u8]) -> u8 {
    if data.len() < 16 || data[0] != 0xFF || data[1] != 0xD8 {
        return 1;
    }
    let mut idx = 2usize;
    while idx + 4 <= data.len() {
        if data[idx] != 0xFF {
            return 1;
        }
        while idx + 1 < data.len() && data[idx + 1] == 0xFF {
            idx += 1;
        }
        if idx + 1 >= data.len() {
            return 1;
        }
        let marker = data[idx + 1];
        if marker == 0xDA || marker == 0xD9 {
            return 1;
        }
        if marker == 0x00 || marker == 0x01 || marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
            idx += 2;
            continue;
        }
        if idx + 4 > data.len() {
            return 1;
        }
        let seg_len = u16::from_be_bytes([data[idx + 2], data[idx + 3]]) as usize;
        if seg_len < 2 || idx + 2 + seg_len > data.len() {
            return 1;
        }
        if marker == 0xE1 && seg_len >= 16 && &data[idx + 4..idx + 10] == b"Exif\0\0" {
            let tiff = &data[idx + 10..idx + 2 + seg_len];
            if tiff.len() < 8 {
                return 1;
            }
            let le = match &tiff[0..2] {
                b"II" => true,
                b"MM" => false,
                _ => return 1,
            };
            let read_u16 = |b: &[u8], off: usize| -> Option<u16> {
                let s = b.get(off..off + 2)?;
                Some(if le {
                    u16::from_le_bytes([s[0], s[1]])
                } else {
                    u16::from_be_bytes([s[0], s[1]])
                })
            };
            let read_u32 = |b: &[u8], off: usize| -> Option<u32> {
                let s = b.get(off..off + 4)?;
                Some(if le {
                    u32::from_le_bytes([s[0], s[1], s[2], s[3]])
                } else {
                    u32::from_be_bytes([s[0], s[1], s[2], s[3]])
                })
            };
            if read_u16(tiff, 2) != Some(42) {
                return 1;
            }
            let Some(ifd0_off) = read_u32(tiff, 4).map(|v| v as usize) else {
                return 1;
            };
            let Some(num_entries) = read_u16(tiff, ifd0_off).map(|v| v as usize) else {
                return 1;
            };
            let mut pos = ifd0_off + 2;
            for _ in 0..num_entries.min(256) {
                if pos + 12 > tiff.len() {
                    break;
                }
                if read_u16(tiff, pos) == Some(0x0112) {
                    if let Some(val) = read_u16(tiff, pos + 8) {
                        if (1..=8).contains(&val) {
                            return val as u8;
                        }
                    }
                    return 1;
                }
                pos += 12;
            }
        }
        idx += 2 + seg_len;
    }
    1
}

/// Extract the first / table-0 luminance DQT table in natural order.
fn jpeg_luma_qtable(data: &[u8]) -> Option<[u16; 64]> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    let mut idx = 2usize;
    let mut first: Option<[u16; 64]> = None;
    while idx + 2 <= data.len() {
        if data[idx] != 0xFF {
            return first;
        }
        // Per ITU-T T.81 §B.1.1.2, any number of 0xFF fill bytes may precede a marker.
        while idx < data.len() && data[idx] == 0xFF {
            idx += 1;
        }
        if idx >= data.len() {
            return first;
        }
        let marker = data[idx];
        idx += 1;
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        if marker == 0x00 || marker == 0x01 || marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if idx + 2 > data.len() {
            return first;
        }
        let seg_len = u16::from_be_bytes([data[idx], data[idx + 1]]) as usize;
        if seg_len < 2 || idx + seg_len > data.len() {
            return first;
        }
        if marker == 0xDB {
            let payload = &data[idx + 2..idx + seg_len];
            let mut pos = 0usize;
            while pos < payload.len() {
                let info = payload[pos];
                pos += 1;
                let precision = info >> 4;
                let table_id = info & 0x0F;
                let n_bytes = 64 * if precision != 0 { 2 } else { 1 };
                if pos + n_bytes > payload.len() {
                    return first;
                }
                let raw = &payload[pos..pos + n_bytes];
                pos += n_bytes;
                let mut natural = [0u16; 64];
                if precision != 0 {
                    for (zig, &nat) in JPEG_ZIGZAG_TO_NATURAL.iter().enumerate() {
                        natural[nat] = u16::from_be_bytes([raw[2 * zig], raw[2 * zig + 1]]);
                    }
                } else {
                    for (zig, &nat) in JPEG_ZIGZAG_TO_NATURAL.iter().enumerate() {
                        natural[nat] = raw[zig] as u16;
                    }
                }
                if first.is_none() {
                    first = Some(natural);
                }
                if table_id == 0 {
                    return Some(natural);
                }
            }
        }
        idx += seg_len;
    }
    first
}

/// Estimate JPEG quality (1..=100) from luminance DQT on the IJG scale.
pub fn estimate_jpeg_quality_bytes(data: &[u8]) -> Option<u8> {
    let table = jpeg_luma_qtable(data)?;
    let mut best_q = 1u8;
    let mut best_err = u32::MAX;
    for q in 1u16..=100u16 {
        let scale: u32 = if q < 50 {
            5000 / (q as u32)
        } else {
            200 - (q as u32) * 2
        };
        let mut err = 0u32;
        for i in 0..64 {
            let cand = (((JPEG_STD_LUMA_QT[i] as u32) * scale + 50) / 100).clamp(1, 255);
            err += cand.abs_diff(table[i] as u32);
            if err >= best_err {
                break;
            }
        }
        if err == 0 {
            return Some(q as u8);
        }
        if err < best_err {
            best_err = err;
            best_q = q as u8;
        }
    }
    Some(best_q)
}

/// Match Pillow's hard DecompressionBombError threshold (2 * 89,478,485 pixels) to block
/// tiny crafted JPEG headers claiming 65535x65535 (25.76 GiB allocations).
const MAX_JPEG_DECODE_PIXELS: usize = 178_956_970;

#[inline]
fn orient_src_coords(orientation: u8, dy: usize, dx: usize, h: usize, w: usize) -> (usize, usize) {
    match orientation {
        2 => (dy, w - 1 - dx),
        3 => (h - 1 - dy, w - 1 - dx),
        4 => (h - 1 - dy, dx),
        5 => (dx, dy),
        6 => (h - 1 - dx, dy),
        7 => (h - 1 - dx, w - 1 - dy),
        8 => (dx, w - 1 - dy),
        _ => (dy, dx),
    }
}

/// Decode a JPEG byte slice into contiguous RGB CHW `[3, out_h, out_w]` uint8 bytes,
/// applying EXIF orientation (1..=8) in a single cache-friendly pass.
pub fn decode_jpeg_to_chw(data: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err("not a JPEG stream".to_string());
    }
    let orientation = jpeg_exif_orientation_bytes(data);
    let opts = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(65535)
        .set_max_height(65535);
    let mut decoder = JpegDecoder::new_with_options(data, opts);
    decoder
        .decode_headers()
        .map_err(|e| format!("JPEG header decode failed: {e}"))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| "JPEG decoder missing dimensions".to_string())?;
    let plane = w
        .checked_mul(h)
        .ok_or_else(|| "JPEG dimensions overflow".to_string())?;
    if plane > MAX_JPEG_DECODE_PIXELS {
        return Err(format!(
            "JPEG image size ({w}x{h} = {plane} pixels) exceeds decompression bomb limit ({MAX_JPEG_DECODE_PIXELS})"
        ));
    }
    let expected = plane
        .checked_mul(3)
        .ok_or_else(|| "JPEG dimensions overflow".to_string())?;
    let pixels = decoder
        .decode()
        .map_err(|e| format!("JPEG decode failed: {e}"))?;
    let is_luma =
        pixels.len() == plane && decoder.get_output_colorspace() == Some(ColorSpace::Luma);
    if !is_luma && pixels.len() != expected {
        return Err(format!(
            "unexpected RGB pixel count {} (expected {})",
            pixels.len(),
            expected
        ));
    }
    let mut out = Vec::<u8>::with_capacity(expected);
    let spare = out.spare_capacity_mut();
    let (r_dst, gb) = spare[..expected].split_at_mut(plane);
    let (g_dst, b_dst) = gb.split_at_mut(plane);

    if is_luma {
        if orientation == 1 {
            for ((r, g), (b, &y)) in r_dst
                .iter_mut()
                .zip(g_dst.iter_mut())
                .zip(b_dst.iter_mut().zip(pixels.iter()))
            {
                r.write(y);
                g.write(y);
                b.write(y);
            }
            // SAFETY: all `expected == 3 * plane` bytes were initialized above.
            #[allow(unsafe_code)]
            unsafe {
                out.set_len(expected);
            }
            return Ok((out, h, w));
        }
        let (out_h, out_w) = if orientation >= 5 { (w, h) } else { (h, w) };
        for dy in 0..out_h {
            let row_dst = dy * out_w;
            for dx in 0..out_w {
                let (sy, sx) = orient_src_coords(orientation, dy, dx, h, w);
                let y = pixels[sy * w + sx];
                let di = row_dst + dx;
                r_dst[di].write(y);
                g_dst[di].write(y);
                b_dst[di].write(y);
            }
        }
        // SAFETY: `out_h * out_w == plane`, so every element in all 3 planes was initialized.
        #[allow(unsafe_code)]
        unsafe {
            out.set_len(expected);
        }
        return Ok((out, out_h, out_w));
    }

    if orientation == 1 {
        // Hot path (99%+ of ImageNet / VLM datasets): bounds-check-free HWC -> CHW deinterleave
        // structured for LLVM NEON (vld3) / AVX2 auto-vectorization with zero redundant zero-fill.
        for (((r, g), b), px) in r_dst
            .iter_mut()
            .zip(g_dst.iter_mut())
            .zip(b_dst.iter_mut())
            .zip(pixels.as_chunks::<3>().0)
        {
            r.write(px[0]);
            g.write(px[1]);
            b.write(px[2]);
        }
        // SAFETY: `pixels.len() == expected == 3 * plane`, so every element was initialized.
        #[allow(unsafe_code)]
        unsafe {
            out.set_len(expected);
        }
        return Ok((out, h, w));
    }

    let (out_h, out_w) = if orientation >= 5 { (w, h) } else { (h, w) };
    for dy in 0..out_h {
        let row_dst = dy * out_w;
        for dx in 0..out_w {
            let (sy, sx) = orient_src_coords(orientation, dy, dx, h, w);
            let sp = (sy * w + sx) * 3;
            let di = row_dst + dx;
            r_dst[di].write(pixels[sp]);
            g_dst[di].write(pixels[sp + 1]);
            b_dst[di].write(pixels[sp + 2]);
        }
    }
    // SAFETY: `out_h * out_w == plane`, so every element in all 3 planes was initialized.
    #[allow(unsafe_code)]
    unsafe {
        out.set_len(expected);
    }
    Ok((out, out_h, out_w))
}

/// Decode a JPEG byte slice into contiguous RGB HWC `[out_h, out_w, 3]` uint8 bytes,
/// applying EXIF orientation (1..=8).
pub fn decode_jpeg_to_hwc(data: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err("not a JPEG stream".to_string());
    }
    let orientation = jpeg_exif_orientation_bytes(data);
    let opts = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(65535)
        .set_max_height(65535);
    let mut decoder = JpegDecoder::new_with_options(data, opts);
    decoder
        .decode_headers()
        .map_err(|e| format!("JPEG header decode failed: {e}"))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| "JPEG decoder missing dimensions".to_string())?;
    let plane = w
        .checked_mul(h)
        .ok_or_else(|| "JPEG dimensions overflow".to_string())?;
    if plane > MAX_JPEG_DECODE_PIXELS {
        return Err(format!(
            "JPEG image size ({w}x{h} = {plane} pixels) exceeds decompression bomb limit ({MAX_JPEG_DECODE_PIXELS})"
        ));
    }
    let expected = plane
        .checked_mul(3)
        .ok_or_else(|| "JPEG dimensions overflow".to_string())?;
    let pixels = decoder
        .decode()
        .map_err(|e| format!("JPEG decode failed: {e}"))?;
    let is_luma =
        pixels.len() == plane && decoder.get_output_colorspace() == Some(ColorSpace::Luma);
    if !is_luma && pixels.len() != expected {
        return Err(format!(
            "unexpected RGB pixel count {} (expected {})",
            pixels.len(),
            expected
        ));
    }
    if is_luma {
        let mut out = vec![0u8; expected];
        if orientation == 1 {
            for (i, &y) in pixels.iter().enumerate() {
                let d = i * 3;
                out[d] = y;
                out[d + 1] = y;
                out[d + 2] = y;
            }
            return Ok((out, h, w));
        }
        let (out_h, out_w) = if orientation >= 5 { (w, h) } else { (h, w) };
        for dy in 0..out_h {
            for dx in 0..out_w {
                let (sy, sx) = orient_src_coords(orientation, dy, dx, h, w);
                let y = pixels[sy * w + sx];
                let d = (dy * out_w + dx) * 3;
                out[d] = y;
                out[d + 1] = y;
                out[d + 2] = y;
            }
        }
        return Ok((out, out_h, out_w));
    }
    if orientation == 1 {
        return Ok((pixels, h, w));
    }
    let (out_h, out_w) = if orientation >= 5 { (w, h) } else { (h, w) };
    let mut out = vec![0u8; expected];
    for dy in 0..out_h {
        for dx in 0..out_w {
            let (sy, sx) = orient_src_coords(orientation, dy, dx, h, w);
            let sp = (sy * w + sx) * 3;
            let dp = (dy * out_w + dx) * 3;
            out[dp..dp + 3].copy_from_slice(&pixels[sp..sp + 3]);
        }
    }
    Ok((out, out_h, out_w))
}

/// Parse a `JPEGArraySerializer` blob into raw slices, then decode all images in parallel.
pub fn parse_jpeg_array_slices(data: &[u8]) -> Result<Vec<&[u8]>, String> {
    if data.len() < 4 {
        return Err("Input data is too short to contain valid list of images".to_string());
    }
    let n_images = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if n_images == 0 {
        return Err("Number of images must be positive".to_string());
    }
    let header_end = 4usize
        .checked_add(n_images.checked_mul(4).ok_or("image count overflow")?)
        .ok_or("header offset overflow")?;
    if data.len() < header_end {
        return Err("Data is too short for the number of images specified".to_string());
    }
    let mut slices = Vec::with_capacity(n_images);
    let mut off = header_end;
    for i in 0..n_images {
        let sz_off = 4 + i * 4;
        let sz = u32::from_le_bytes([
            data[sz_off],
            data[sz_off + 1],
            data[sz_off + 2],
            data[sz_off + 3],
        ]) as usize;
        let end = off
            .checked_add(sz)
            .ok_or("image offset overflow in JPEGArray")?;
        if end > data.len() {
            return Err("Data is truncated inside JPEGArray payload".to_string());
        }
        slices.push(&data[off..end]);
        off = end;
    }
    Ok(slices)
}

// =============================================================================
// 3. GraphSerializer (`LDGR`) & Tensor/Numpy Header Binary Codecs
// =============================================================================

const GRAPH_MAGIC: &[u8; 4] = b"LDGR";
const GRAPH_VERSION: u8 = 3;
const GRAPH_KIND_TENSOR: u8 = 0;

pub fn pack_graph_v3_bytes(fields: &[(&str, u8, &[u8])]) -> Result<Vec<u8>, String> {
    if fields.len() > 65535 {
        return Err("graph pack exceeds 65535 fields".to_string());
    }
    let mut total = 7usize;
    for (name, _, payload) in fields {
        if name.len() > 65535 {
            return Err("graph field name exceeds 65535 bytes".to_string());
        }
        if payload.len() > u32::MAX as usize {
            return Err("graph payload exceeds 4 GiB".to_string());
        }
        total = total
            .checked_add(2 + name.len() + 1 + 4 + payload.len())
            .ok_or("graph pack size overflow")?;
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(GRAPH_MAGIC);
    out.push(GRAPH_VERSION);
    out.extend_from_slice(&(fields.len() as u16).to_be_bytes());
    for (name, kind, payload) in fields {
        out.extend_from_slice(&(name.len() as u16).to_be_bytes());
        out.extend_from_slice(name.as_bytes());
        out.push(*kind);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
    }
    Ok(out)
}

pub type UnpackedGraphField<'a> = (String, u8, &'a [u8]);

pub fn unpack_graph_bytes(data: &[u8]) -> Result<Vec<UnpackedGraphField<'_>>, String> {
    if data.len() < 6 || &data[0..4] != GRAPH_MAGIC {
        return Err("Not an LDGR graph payload".to_string());
    }
    let version = data[4];
    if !matches!(version, 1..=3) {
        return Err(format!("Unsupported graph pack version: {version}"));
    }
    let mut offset = 5usize;
    let n_fields = if version >= 3 {
        if offset + 2 > data.len() {
            return Err("Truncated graph header".to_string());
        }
        let v = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
        offset += 2;
        v
    } else {
        let v = data[offset] as usize;
        offset += 1;
        v
    };
    let mut out = Vec::with_capacity(n_fields);
    for _ in 0..n_fields {
        let name_len = if version >= 3 {
            if offset + 2 > data.len() {
                return Err("Truncated graph field name length".to_string());
            }
            let v = u16::from_be_bytes([data[offset], data[offset + 1]]) as usize;
            offset += 2;
            v
        } else {
            if offset >= data.len() {
                return Err("Truncated graph field name length".to_string());
            }
            let v = data[offset] as usize;
            offset += 1;
            v
        };
        if offset + name_len > data.len() {
            return Err("Truncated graph field name".to_string());
        }
        let name = std::str::from_utf8(&data[offset..offset + name_len])
            .map_err(|e| format!("Invalid UTF-8 graph field name: {e}"))?
            .to_string();
        offset += name_len;
        let kind = if version >= 2 {
            if offset >= data.len() {
                return Err("Truncated graph field kind".to_string());
            }
            let v = data[offset];
            offset += 1;
            v
        } else {
            GRAPH_KIND_TENSOR
        };
        if offset + 4 > data.len() {
            return Err("Truncated graph payload length".to_string());
        }
        let payload_len = u32::from_be_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
        offset += 4;
        let end = offset
            .checked_add(payload_len)
            .ok_or("Graph payload offset overflow")?;
        if end > data.len() {
            return Err("Truncated graph field payload".to_string());
        }
        out.push((name, kind, &data[offset..end]));
        offset = end;
    }
    Ok(out)
}

#[inline]
pub fn parse_tensor_header_bytes(
    data: &[u8],
    big_endian: bool,
) -> Result<(u32, Vec<usize>, usize), String> {
    if data.len() < 8 {
        return Err("Tensor buffer too short for header".to_string());
    }
    let read_u32 = |off: usize| -> u32 {
        let b = [data[off], data[off + 1], data[off + 2], data[off + 3]];
        if big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        }
    };
    let dtype_idx = read_u32(0);
    let rank = read_u32(4) as usize;
    let header_end = 8usize
        .checked_add(rank.checked_mul(4).ok_or("Tensor rank overflow")?)
        .ok_or("Tensor header offset overflow")?;
    if header_end > data.len() {
        return Err("Tensor buffer truncated in shape header".to_string());
    }
    let mut shape = Vec::with_capacity(rank);
    for i in 0..rank {
        shape.push(read_u32(8 + i * 4) as usize);
    }
    Ok((dtype_idx, shape, header_end))
}

#[inline]
pub fn pack_tensor_header_bytes(
    dtype_idx: u32,
    shape: &[u32],
    payload: &[u8],
    big_endian: bool,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + shape.len() * 4 + payload.len());
    let write_u32 = |buf: &mut Vec<u8>, v: u32| {
        if big_endian {
            buf.extend_from_slice(&v.to_be_bytes());
        } else {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    write_u32(&mut out, dtype_idx);
    write_u32(&mut out, shape.len() as u32);
    for &d in shape {
        write_u32(&mut out, d);
    }
    out.extend_from_slice(payload);
    out
}

// =============================================================================
// 4. PyO3 Bindings
// =============================================================================

#[cfg(feature = "python")]
pub mod py_bindings {
    use super::*;
    use crate::pybuf::ReadOnlyPyBuf;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{
        PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple,
    };
    use std::collections::HashSet;

    const MAX_NEST_DEPTH: usize = 128;

    // -------------------------------------------------------------------------
    // JsonSerializer compact binary + legacy JSON codec
    // -------------------------------------------------------------------------

    fn py_to_serde_json(
        obj: &Bound<'_, PyAny>,
        depth: usize,
    ) -> PyResult<Option<serde_json::Value>> {
        if depth > MAX_NEST_DEPTH {
            return Err(PyValueError::new_err(
                "nested payload exceeds maximum recursion depth",
            ));
        }
        if obj.is_none() {
            return Ok(Some(serde_json::Value::Null));
        }
        if obj.is_instance_of::<PyBool>() {
            return Ok(Some(serde_json::Value::Bool(obj.extract::<bool>()?)));
        }
        if obj.is_instance_of::<PyInt>() {
            if let Ok(i) = obj.extract::<i64>() {
                return Ok(Some(serde_json::Value::Number(i.into())));
            }
            if let Ok(u) = obj.extract::<u64>() {
                return Ok(Some(serde_json::Value::Number(u.into())));
            }
            return Ok(None);
        }
        if obj.is_instance_of::<PyFloat>() {
            let f = obj.extract::<f64>()?;
            return Ok(serde_json::Number::from_f64(f).map(serde_json::Value::Number));
        }
        if let Ok(s) = obj.cast::<PyString>() {
            return Ok(Some(serde_json::Value::String(s.to_str()?.to_string())));
        }
        if let Ok(list) = obj.cast::<PyList>() {
            let mut arr = Vec::with_capacity(list.len());
            for item in list.iter() {
                let Some(v) = py_to_serde_json(&item, depth + 1)? else {
                    return Ok(None);
                };
                arr.push(v);
            }
            return Ok(Some(serde_json::Value::Array(arr)));
        }
        if let Ok(tuple) = obj.cast::<PyTuple>() {
            let mut arr = Vec::with_capacity(tuple.len());
            for item in tuple.iter() {
                let Some(v) = py_to_serde_json(&item, depth + 1)? else {
                    return Ok(None);
                };
                arr.push(v);
            }
            return Ok(Some(serde_json::Value::Array(arr)));
        }
        if let Ok(dict) = obj.cast::<PyDict>() {
            let mut map = serde_json::Map::with_capacity(dict.len());
            for (k, v) in dict.iter() {
                let Ok(ks) = k.cast::<PyString>() else {
                    return Ok(None);
                };
                let Some(val) = py_to_serde_json(&v, depth + 1)? else {
                    return Ok(None);
                };
                map.insert(ks.to_str()?.to_string(), val);
            }
            return Ok(Some(serde_json::Value::Object(map)));
        }
        Ok(None)
    }

    fn serde_json_to_py<'py>(
        py: Python<'py>,
        v: &serde_json::Value,
        depth: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if depth > MAX_NEST_DEPTH {
            return Err(PyValueError::new_err(
                "JSON payload exceeds maximum recursion depth",
            ));
        }
        match v {
            serde_json::Value::Null => Ok(py.None().into_bound(py)),
            serde_json::Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any()),
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Ok(i.into_pyobject(py)?.into_any())
                } else if let Some(u) = n.as_u64() {
                    Ok(u.into_pyobject(py)?.into_any())
                } else if let Some(f) = n.as_f64() {
                    Ok(f.into_pyobject(py)?.into_any())
                } else {
                    Err(PyValueError::new_err("invalid JSON number"))
                }
            }
            serde_json::Value::String(s) => Ok(PyString::new(py, s).into_any()),
            serde_json::Value::Array(arr) => {
                let mut items = Vec::with_capacity(arr.len());
                for elem in arr {
                    items.push(serde_json_to_py(py, elem, depth + 1)?);
                }
                Ok(PyList::new(py, items)?.into_any())
            }
            serde_json::Value::Object(map) => {
                let d = PyDict::new(py);
                for (k, val) in map {
                    d.set_item(k, serde_json_to_py(py, val, depth + 1)?)?;
                }
                Ok(d.into_any())
            }
        }
    }

    #[inline]
    fn checked_u32_len(len: usize, what: &str) -> PyResult<u32> {
        u32::try_from(len).map_err(|_| PyValueError::new_err(format!("{what} exceeds u32::MAX")))
    }

    #[inline]
    fn push_utf8(out: &mut Vec<u8>, s: &str) -> PyResult<()> {
        let len = checked_u32_len(s.len(), "UTF-8 string length")?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(s.as_bytes());
        Ok(())
    }

    fn json_slice_may_have_bigint(raw: &[u8]) -> bool {
        let mut run = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        for &b in raw {
            if in_string {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_string = false;
                }
                continue;
            }
            if b == b'"' {
                in_string = true;
                run = 0;
                continue;
            }
            if b.is_ascii_digit() {
                run += 1;
                if run >= 19 {
                    return true;
                }
            } else {
                run = 0;
            }
        }
        false
    }

    fn decode_json_slice_py<'py>(
        py: Python<'py>,
        slice: &[u8],
        depth: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !json_slice_may_have_bigint(slice) {
            if let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(slice) {
                return serde_json_to_py(py, &parsed, depth);
            }
        }
        // Fallback to Python `json.loads` for arbitrary-precision integers (> i64/u64) and
        // Python-standard non-finite JSON tokens (`NaN`, `Infinity`, `-Infinity`).
        let s = std::str::from_utf8(slice).map_err(|e| {
            PyValueError::new_err(format!("JSON decode failed: invalid UTF-8: {e}"))
        })?;
        let json_mod = py.import("json")?;
        json_mod
            .getattr("loads")?
            .call1((s,))
            .map_err(|e| PyValueError::new_err(format!("JSON decode failed: {e}")))
    }

    fn encode_json_fallback(
        obj: &Bound<'_, PyAny>,
        out: &mut Vec<u8>,
        depth: usize,
    ) -> PyResult<()> {
        let raw: Vec<u8> = match py_to_serde_json(obj, depth)? {
            Some(val) => serde_json::to_vec(&val)
                .map_err(|e| PyValueError::new_err(format!("JSON encode failed: {e}")))?,
            None => {
                // Delegate arbitrary-precision ints (> u64::MAX / < i64::MIN) and non-finite
                // floats inside heterogeneous containers to Python's `json.dumps`.
                let py = obj.py();
                let json_mod = py.import("json")?;
                let dumped: String = json_mod.getattr("dumps")?.call1((obj,))?.extract()?;
                dumped.into_bytes()
            }
        };
        let raw_len = checked_u32_len(raw.len(), "JSON payload length")?;
        out.push(NEST_JSON);
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&raw);
        Ok(())
    }

    fn try_encode_recs(list: &Bound<'_, PyList>, out: &mut Vec<u8>) -> PyResult<bool> {
        let n_rows = list.len();
        if n_rows == 0 {
            return Ok(false);
        }
        let first = list.get_item(0)?;
        let Ok(first_dict) = first.cast::<PyDict>() else {
            return Ok(false);
        };
        if first_dict.is_empty() {
            return Ok(false);
        }
        let n_rows_u32 = checked_u32_len(n_rows, "record row count")?;
        let mut keys: Vec<String> = Vec::with_capacity(first_dict.len());
        let mut py_keys: Vec<Bound<'_, PyString>> = Vec::with_capacity(first_dict.len());
        for (k, _) in first_dict.iter() {
            let Ok(ks) = k.cast::<PyString>() else {
                return Ok(false);
            };
            keys.push(ks.to_str()?.to_string());
            py_keys.push(ks.clone());
        }
        let n_keys_u32 = checked_u32_len(keys.len(), "record key count")?;
        let key_set: HashSet<&str> = keys.iter().map(|s| s.as_str()).collect();
        let checkpoint = out.len();

        out.push(NEST_RECS);
        out.extend_from_slice(&n_rows_u32.to_le_bytes());
        out.extend_from_slice(&n_keys_u32.to_le_bytes());
        for k in &keys {
            push_utf8(out, k)?;
        }

        for row_obj in list.iter() {
            let Ok(row_dict) = row_obj.cast::<PyDict>() else {
                out.truncate(checkpoint);
                return Ok(false);
            };
            if row_dict.len() != key_set.len() {
                out.truncate(checkpoint);
                return Ok(false);
            }
            for k in &py_keys {
                let Some(val) = row_dict.get_item(k)? else {
                    out.truncate(checkpoint);
                    return Ok(false);
                };
                if val.is_none() {
                    out.push(REC_NONE);
                } else if val.is_instance_of::<PyBool>() {
                    out.push(REC_BOOL);
                    out.push(u8::from(val.extract::<bool>()?));
                } else if let Ok(s) = val.cast::<PyString>() {
                    out.push(REC_STR);
                    push_utf8(out, s.to_str()?)?;
                } else if val.is_instance_of::<PyInt>() {
                    if let Ok(i) = val.extract::<i64>() {
                        out.push(REC_I64);
                        out.extend_from_slice(&i.to_le_bytes());
                    } else {
                        out.truncate(checkpoint);
                        return Ok(false);
                    }
                } else if val.is_instance_of::<PyFloat>() {
                    let f = val.extract::<f64>()?;
                    out.push(REC_F64);
                    out.extend_from_slice(&f.to_le_bytes());
                } else {
                    out.truncate(checkpoint);
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn encode_nested_into(obj: &Bound<'_, PyAny>, out: &mut Vec<u8>, depth: usize) -> PyResult<()> {
        if depth > MAX_NEST_DEPTH {
            return Err(PyValueError::new_err(
                "nested payload exceeds maximum recursion depth",
            ));
        }
        if obj.is_none() {
            out.push(NEST_NONE);
            return Ok(());
        }
        if obj.is_instance_of::<PyBool>() {
            out.push(NEST_BOOL);
            out.push(u8::from(obj.extract::<bool>()?));
            return Ok(());
        }
        if let Ok(s) = obj.cast::<PyString>() {
            out.push(NEST_STR);
            push_utf8(out, s.to_str()?)?;
            return Ok(());
        }
        if obj.is_instance_of::<PyInt>() {
            if let Ok(i) = obj.extract::<i64>() {
                out.push(NEST_I64);
                out.extend_from_slice(&i.to_le_bytes());
                return Ok(());
            }
            return encode_json_fallback(obj, out, depth);
        }
        if obj.is_instance_of::<PyFloat>() {
            let f = obj.extract::<f64>()?;
            let fb = f.to_le_bytes();
            // Avoid emitting top-level `NEST_F64` (0x09 == '\t') when the 8-byte float payload
            // also parses as valid JSON starting with `{`/`[`/`"`/whitespace, which collides with
            // legacy 9-byte tab-prefixed JSON disambiguation in `decode_nested_bytes`.
            if depth == 0
                && f.is_finite()
                && matches!(fb[0], b'{' | b'[' | b'"' | b' ' | b'\t' | b'\n' | b'\r')
                && serde_json::from_slice::<serde_json::Value>(&fb).is_ok()
            {
                return encode_json_fallback(obj, out, depth);
            }
            out.push(NEST_F64);
            out.extend_from_slice(&fb);
            return Ok(());
        }
        if let Ok(dict) = obj.cast::<PyDict>() {
            let checkpoint = out.len();
            let dict_len = checked_u32_len(dict.len(), "dict length")?;
            out.push(NEST_DICT);
            out.extend_from_slice(&dict_len.to_le_bytes());
            for (k, v) in dict.iter() {
                let Ok(ks) = k.cast::<PyString>() else {
                    out.truncate(checkpoint);
                    return encode_json_fallback(obj, out, depth);
                };
                push_utf8(out, ks.to_str()?)?;
                encode_nested_into(&v, out, depth + 1)?;
            }
            return Ok(());
        }
        if let Ok(list) = obj.cast::<PyList>() {
            let n = list.len();
            if n == 0 {
                out.push(NEST_STRS);
                out.extend_from_slice(&0u32.to_le_bytes());
                return Ok(());
            }
            let n_u32 = checked_u32_len(n, "list length")?;
            let first = list.get_item(0)?;
            if first.is_instance_of::<PyString>() {
                let checkpoint = out.len();
                out.push(NEST_STRS);
                out.extend_from_slice(&n_u32.to_le_bytes());
                let mut all_str = true;
                for item in list.iter() {
                    if let Ok(s) = item.cast::<PyString>() {
                        push_utf8(out, s.to_str()?)?;
                    } else {
                        all_str = false;
                        break;
                    }
                }
                if all_str {
                    return Ok(());
                }
                out.truncate(checkpoint);
            } else if first.is_instance_of::<PyBool>() {
                let checkpoint = out.len();
                out.push(NEST_BOOLS);
                out.extend_from_slice(&n_u32.to_le_bytes());
                let mut all_bool = true;
                for item in list.iter() {
                    if item.is_instance_of::<PyBool>() {
                        out.push(u8::from(item.extract::<bool>()?));
                    } else {
                        all_bool = false;
                        break;
                    }
                }
                if all_bool {
                    return Ok(());
                }
                out.truncate(checkpoint);
            } else if first.is_instance_of::<PyInt>() {
                let checkpoint = out.len();
                out.push(NEST_I64S);
                out.extend_from_slice(&n_u32.to_le_bytes());
                let mut all_i64 = true;
                for item in list.iter() {
                    if item.is_instance_of::<PyInt>() && !item.is_instance_of::<PyBool>() {
                        if let Ok(i) = item.extract::<i64>() {
                            out.extend_from_slice(&i.to_le_bytes());
                            continue;
                        }
                    }
                    all_i64 = false;
                    break;
                }
                if all_i64 {
                    return Ok(());
                }
                out.truncate(checkpoint);
            } else if first.is_instance_of::<PyFloat>() {
                let checkpoint = out.len();
                out.push(NEST_F64S);
                out.extend_from_slice(&n_u32.to_le_bytes());
                let mut all_f64 = true;
                for item in list.iter() {
                    if item.is_instance_of::<PyFloat>() {
                        out.extend_from_slice(&item.extract::<f64>()?.to_le_bytes());
                    } else {
                        all_f64 = false;
                        break;
                    }
                }
                if all_f64 {
                    return Ok(());
                }
                out.truncate(checkpoint);
            } else if first.is_instance_of::<PyDict>() && try_encode_recs(list, out)? {
                return Ok(());
            }
            return encode_json_fallback(obj, out, depth);
        }
        encode_json_fallback(obj, out, depth)
    }

    #[inline]
    fn read_u32_le(raw: &[u8], off: &mut usize) -> PyResult<usize> {
        if *off + 4 > raw.len() {
            return Err(PyValueError::new_err("truncated nested payload (u32)"));
        }
        let v =
            u32::from_le_bytes([raw[*off], raw[*off + 1], raw[*off + 2], raw[*off + 3]]) as usize;
        *off += 4;
        Ok(v)
    }

    #[inline]
    fn read_utf8_str<'a>(raw: &'a [u8], off: &mut usize) -> PyResult<&'a str> {
        let len = read_u32_le(raw, off)?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| PyValueError::new_err("utf8 offset overflow"))?;
        if end > raw.len() {
            return Err(PyValueError::new_err("truncated nested utf8 payload"));
        }
        let s = std::str::from_utf8(&raw[*off..end])
            .map_err(|e| PyValueError::new_err(format!("invalid utf8: {e}")))?;
        *off = end;
        Ok(s)
    }

    fn decode_nested_at<'py>(
        py: Python<'py>,
        raw: &[u8],
        off: &mut usize,
        depth: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if depth > MAX_NEST_DEPTH {
            return Err(PyValueError::new_err(
                "nested payload exceeds maximum recursion depth",
            ));
        }
        if *off >= raw.len() {
            return Err(PyValueError::new_err("unexpected end of nested payload"));
        }
        let tag = raw[*off];
        *off += 1;
        match tag {
            NEST_JSON => {
                let len = read_u32_le(raw, off)?;
                let end = off
                    .checked_add(len)
                    .ok_or_else(|| PyValueError::new_err("json offset overflow"))?;
                if end > raw.len() {
                    return Err(PyValueError::new_err("truncated nested json payload"));
                }
                let slice = &raw[*off..end];
                *off = end;
                decode_json_slice_py(py, slice, depth + 1)
            }
            NEST_STRS => {
                let n = read_u32_le(raw, off)?;
                let max_possible = (raw.len().saturating_sub(*off)) / 4;
                if n > max_possible {
                    return Err(PyValueError::new_err("truncated nested strs payload"));
                }
                let mut items = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    let s = read_utf8_str(raw, off)?;
                    items.push(PyString::new(py, s));
                }
                Ok(PyList::new(py, items)?.into_any())
            }
            NEST_I64S => {
                let n = read_u32_le(raw, off)?;
                let nbytes = n
                    .checked_mul(8)
                    .ok_or_else(|| PyValueError::new_err("i64s length overflow"))?;
                let end = off
                    .checked_add(nbytes)
                    .ok_or_else(|| PyValueError::new_err("i64s offset overflow"))?;
                if end > raw.len() {
                    return Err(PyValueError::new_err("truncated i64s payload"));
                }
                let slice = &raw[*off..end];
                *off = end;
                let mut vals = Vec::with_capacity(n);
                for chunk in slice.as_chunks::<8>().0 {
                    vals.push(i64::from_le_bytes(*chunk));
                }
                Ok(PyList::new(py, vals)?.into_any())
            }
            NEST_F64S => {
                let n = read_u32_le(raw, off)?;
                let nbytes = n
                    .checked_mul(8)
                    .ok_or_else(|| PyValueError::new_err("f64s length overflow"))?;
                let end = off
                    .checked_add(nbytes)
                    .ok_or_else(|| PyValueError::new_err("f64s offset overflow"))?;
                if end > raw.len() {
                    return Err(PyValueError::new_err("truncated f64s payload"));
                }
                let slice = &raw[*off..end];
                *off = end;
                let mut vals = Vec::with_capacity(n);
                for chunk in slice.as_chunks::<8>().0 {
                    vals.push(f64::from_le_bytes(*chunk));
                }
                Ok(PyList::new(py, vals)?.into_any())
            }
            NEST_BOOLS => {
                let n = read_u32_le(raw, off)?;
                let end = off
                    .checked_add(n)
                    .ok_or_else(|| PyValueError::new_err("bools offset overflow"))?;
                if end > raw.len() {
                    return Err(PyValueError::new_err("truncated bools payload"));
                }
                let slice = &raw[*off..end];
                *off = end;
                let mut vals = Vec::with_capacity(slice.len());
                for &b in slice {
                    if b > 1 {
                        return Err(PyValueError::new_err(format!("invalid bool byte {b}")));
                    }
                    vals.push(b != 0);
                }
                Ok(PyList::new(py, vals)?.into_any())
            }
            NEST_STR => {
                let s = read_utf8_str(raw, off)?;
                Ok(PyString::new(py, s).into_any())
            }
            NEST_I64 => {
                if *off + 8 > raw.len() {
                    return Err(PyValueError::new_err("truncated i64 payload"));
                }
                let v = i64::from_le_bytes([
                    raw[*off],
                    raw[*off + 1],
                    raw[*off + 2],
                    raw[*off + 3],
                    raw[*off + 4],
                    raw[*off + 5],
                    raw[*off + 6],
                    raw[*off + 7],
                ]);
                *off += 8;
                Ok(v.into_pyobject(py)?.into_any())
            }
            NEST_F64 => {
                if *off + 8 > raw.len() {
                    return Err(PyValueError::new_err("truncated f64 payload"));
                }
                let v = f64::from_le_bytes([
                    raw[*off],
                    raw[*off + 1],
                    raw[*off + 2],
                    raw[*off + 3],
                    raw[*off + 4],
                    raw[*off + 5],
                    raw[*off + 6],
                    raw[*off + 7],
                ]);
                *off += 8;
                Ok(v.into_pyobject(py)?.into_any())
            }
            NEST_BOOL => {
                if *off >= raw.len() {
                    return Err(PyValueError::new_err("truncated bool payload"));
                }
                let byte = raw[*off];
                if byte > 1 {
                    return Err(PyValueError::new_err(format!("invalid bool byte {byte}")));
                }
                *off += 1;
                Ok(PyBool::new(py, byte != 0).to_owned().into_any())
            }
            NEST_NONE => Ok(py.None().into_bound(py)),
            NEST_DICT => {
                let n = read_u32_le(raw, off)?;
                let max_possible = (raw.len().saturating_sub(*off)) / 5;
                if n > max_possible {
                    return Err(PyValueError::new_err("truncated nested dict payload"));
                }
                let d = PyDict::new(py);
                for _ in 0..n {
                    let k = read_utf8_str(raw, off)?;
                    let v = decode_nested_at(py, raw, off, depth + 1)?;
                    d.set_item(k, v)?;
                }
                Ok(d.into_any())
            }
            NEST_RECS => {
                let n_rows = read_u32_le(raw, off)?;
                let n_keys = read_u32_le(raw, off)?;
                if n_keys == 0 {
                    if n_rows > 0 {
                        return Err(PyValueError::new_err(
                            "invalid nested recs payload: zero keys with non-zero rows",
                        ));
                    }
                    return Ok(PyList::empty(py).into_any());
                }
                let rem = raw.len().saturating_sub(*off);
                if n_keys > rem / 4 {
                    return Err(PyValueError::new_err("truncated nested recs keys"));
                }
                let mut py_keys = Vec::with_capacity(n_keys.min(4096));
                for _ in 0..n_keys {
                    let k = read_utf8_str(raw, off)?;
                    py_keys.push(PyString::new(py, k));
                }
                let rem_rows = raw.len().saturating_sub(*off);
                if n_rows > rem_rows / n_keys {
                    return Err(PyValueError::new_err("truncated nested recs rows"));
                }
                let mut rows = Vec::with_capacity(n_rows.min(4096));
                for _ in 0..n_rows {
                    let d = PyDict::new(py);
                    for k in &py_keys {
                        if *off >= raw.len() {
                            return Err(PyValueError::new_err("truncated record tag"));
                        }
                        let kind = raw[*off];
                        *off += 1;
                        match kind {
                            REC_NONE => d.set_item(k, py.None())?,
                            REC_STR => {
                                let s = read_utf8_str(raw, off)?;
                                d.set_item(k, PyString::new(py, s))?;
                            }
                            REC_I64 => {
                                if *off + 8 > raw.len() {
                                    return Err(PyValueError::new_err("truncated record i64"));
                                }
                                let v = i64::from_le_bytes([
                                    raw[*off],
                                    raw[*off + 1],
                                    raw[*off + 2],
                                    raw[*off + 3],
                                    raw[*off + 4],
                                    raw[*off + 5],
                                    raw[*off + 6],
                                    raw[*off + 7],
                                ]);
                                *off += 8;
                                d.set_item(k, v)?;
                            }
                            REC_F64 => {
                                if *off + 8 > raw.len() {
                                    return Err(PyValueError::new_err("truncated record f64"));
                                }
                                let v = f64::from_le_bytes([
                                    raw[*off],
                                    raw[*off + 1],
                                    raw[*off + 2],
                                    raw[*off + 3],
                                    raw[*off + 4],
                                    raw[*off + 5],
                                    raw[*off + 6],
                                    raw[*off + 7],
                                ]);
                                *off += 8;
                                d.set_item(k, v)?;
                            }
                            REC_BOOL => {
                                if *off >= raw.len() {
                                    return Err(PyValueError::new_err("truncated record bool"));
                                }
                                let byte = raw[*off];
                                if byte > 1 {
                                    return Err(PyValueError::new_err(format!(
                                        "invalid record bool byte {byte}"
                                    )));
                                }
                                *off += 1;
                                d.set_item(k, byte != 0)?;
                            }
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "Unknown nested record tag {other}"
                                )));
                            }
                        }
                    }
                    rows.push(d);
                }
                Ok(PyList::new(py, rows)?.into_any())
            }
            other => {
                if depth > 0 {
                    return Err(PyValueError::new_err(format!(
                        "Unknown nested binary tag {other}"
                    )));
                }
                // Legacy JSON payload
                *off = raw.len();
                decode_json_slice_py(py, raw, depth + 1)
            }
        }
    }

    fn decode_nested_bytes<'py>(py: Python<'py>, raw: &[u8]) -> PyResult<Bound<'py, PyAny>> {
        if raw.is_empty() || raw[0] > NEST_NONE {
            return decode_json_slice_py(py, raw, 0);
        }
        // Disambiguate 9-byte leading-tab JSON (e.g. b'\t{"a": 1}') from NEST_F64 (0x09 + 8B float).
        if raw[0] == NEST_F64
            && raw.len() == 9
            && matches!(raw[1], b'{' | b'[' | b'"' | b' ' | b'\t' | b'\n' | b'\r')
            && serde_json::from_slice::<serde_json::Value>(raw).is_ok()
        {
            return decode_json_slice_py(py, raw, 0);
        }
        let mut off = 0usize;
        if let Ok(val) = decode_nested_at(py, raw, &mut off, 0) {
            if off == raw.len() {
                return Ok(val);
            }
        }
        // Fallback: legacy raw JSON with leading ASCII whitespace (\t == 0x09, \n == 0x0A).
        decode_json_slice_py(py, raw, 0)
            .map_err(|e| PyValueError::new_err(format!("nested_loads: invalid payload: {e}")))
    }

    thread_local! {
        static NESTED_SCRATCH: std::cell::RefCell<Vec<u8>> =
            std::cell::RefCell::new(Vec::with_capacity(256));
    }

    #[pyfunction]
    pub fn nested_dumps<'py>(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        NESTED_SCRATCH.with(|cell| {
            // Re-entrancy safe: if a custom __repr__/getter somehow re-enters nested_dumps,
            // fall back to a local buffer instead of panicking on RefCell borrow.
            if let Ok(mut out) = cell.try_borrow_mut() {
                out.clear();
                encode_nested_into(obj, &mut out, 0)?;
                let res = PyBytes::new(py, &out);
                if out.capacity() > 1024 * 1024 {
                    out.clear();
                    out.shrink_to(4096);
                }
                Ok(res)
            } else {
                let mut out = Vec::with_capacity(64);
                encode_nested_into(obj, &mut out, 0)?;
                Ok(PyBytes::new(py, &out))
            }
        })
    }

    #[pyfunction]
    pub fn nested_loads<'py>(
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        decode_nested_bytes(py, raw)
    }

    #[pyfunction]
    pub fn nested_dumps_batch<'py>(
        py: Python<'py>,
        items: &Bound<'py, PyList>,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::with_capacity(items.len());
        let mut scratch = Vec::with_capacity(128);
        for item in items.iter() {
            scratch.clear();
            encode_nested_into(&item, &mut scratch, 0)?;
            out.push(PyBytes::new(py, &scratch));
        }
        PyList::new(py, out)
    }

    #[pyfunction]
    pub fn nested_loads_batch<'py>(
        py: Python<'py>,
        items: &Bound<'py, PyList>,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::with_capacity(items.len());
        for item in items.iter() {
            let buf = ReadOnlyPyBuf::acquire(&item)?;
            let raw = unsafe { buf.as_send_slice().as_bytes() };
            out.push(decode_nested_bytes(py, raw)?);
        }
        PyList::new(py, out)
    }

    // -------------------------------------------------------------------------
    // SIMD JPEG Decode, EXIF Orientation, Quality Cap & Parallel Batch Decode
    // -------------------------------------------------------------------------

    #[pyfunction]
    pub fn jpeg_has_exif_app1(data: &Bound<'_, PyAny>) -> PyResult<bool> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        Ok(jpeg_has_exif_app1_bytes(raw))
    }

    #[pyfunction]
    pub fn jpeg_exif_orientation(data: &Bound<'_, PyAny>) -> PyResult<u8> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        Ok(jpeg_exif_orientation_bytes(raw))
    }

    #[pyfunction]
    pub fn estimate_jpeg_quality(data: &Bound<'_, PyAny>) -> PyResult<Option<u8>> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        Ok(estimate_jpeg_quality_bytes(raw))
    }

    #[pyfunction]
    pub fn decode_jpeg_chw<'py>(
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyByteArray>, usize, usize)> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let send = buf.as_send_slice();
        let (chw, h, w) = py
            .detach(|| {
                let raw = unsafe { send.as_bytes() };
                decode_jpeg_to_chw(raw)
            })
            .map_err(PyValueError::new_err)?;
        Ok((PyByteArray::new(py, &chw), h, w))
    }

    #[pyfunction]
    pub fn decode_jpeg_hwc<'py>(
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyByteArray>, usize, usize)> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let send = buf.as_send_slice();
        let (hwc, h, w) = py
            .detach(|| {
                let raw = unsafe { send.as_bytes() };
                decode_jpeg_to_hwc(raw)
            })
            .map_err(PyValueError::new_err)?;
        Ok((PyByteArray::new(py, &hwc), h, w))
    }

    #[pyfunction]
    pub fn decode_jpeg_array_chw<'py>(
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<(Bound<'py, PyByteArray>, usize, usize)>> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let send = buf.as_send_slice();
        let decoded: Vec<(Vec<u8>, usize, usize)> = py
            .detach(|| -> Result<Vec<(Vec<u8>, usize, usize)>, String> {
                let raw = unsafe { send.as_bytes() };
                let slices = parse_jpeg_array_slices(raw)?;
                if slices.len() >= 2 {
                    crate::ldv2::ldv2_rayon_pool().install(|| {
                        slices
                            .into_par_iter()
                            .map(decode_jpeg_to_chw)
                            .collect::<Result<Vec<_>, _>>()
                    })
                } else {
                    slices
                        .into_iter()
                        .map(decode_jpeg_to_chw)
                        .collect::<Result<Vec<_>, _>>()
                }
            })
            .map_err(PyValueError::new_err)?;
        Ok(decoded
            .into_iter()
            .map(|(b, h, w)| (PyByteArray::new(py, &b), h, w))
            .collect())
    }

    #[pyfunction]
    pub fn decode_jpeg_batch_chw<'py>(
        py: Python<'py>,
        items: &Bound<'py, PyList>,
    ) -> PyResult<Vec<(Bound<'py, PyByteArray>, usize, usize)>> {
        let mut pinned = Vec::with_capacity(items.len());
        let mut slices = Vec::with_capacity(items.len());
        for item in items.iter() {
            let buf = ReadOnlyPyBuf::acquire(&item)?;
            slices.push(buf.as_send_slice());
            pinned.push(buf);
        }
        let decoded: Vec<(Vec<u8>, usize, usize)> = py
            .detach(|| -> Result<Vec<(Vec<u8>, usize, usize)>, String> {
                if slices.len() >= 2 {
                    crate::ldv2::ldv2_rayon_pool().install(|| {
                        slices
                            .par_iter()
                            .map(|s| {
                                let raw = unsafe { s.as_bytes() };
                                decode_jpeg_to_chw(raw)
                            })
                            .collect()
                    })
                } else {
                    slices
                        .iter()
                        .map(|s| {
                            let raw = unsafe { s.as_bytes() };
                            decode_jpeg_to_chw(raw)
                        })
                        .collect()
                }
            })
            .map_err(PyValueError::new_err)?;
        drop(pinned);
        Ok(decoded
            .into_iter()
            .map(|(b, h, w)| (PyByteArray::new(py, &b), h, w))
            .collect())
    }

    // -------------------------------------------------------------------------
    // GraphSerializer (`LDGR`) & Tensor/Numpy Header Pack/Parse
    // -------------------------------------------------------------------------

    #[pyfunction]
    pub fn graph_pack_v3<'py>(
        py: Python<'py>,
        fields: Vec<(String, u8, Bound<'py, PyAny>)>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let mut pinned = Vec::with_capacity(fields.len());
        let mut refs: Vec<(&str, u8, crate::pybuf::SendConstSlice)> =
            Vec::with_capacity(fields.len());
        for (name, kind, payload_obj) in &fields {
            let buf = ReadOnlyPyBuf::acquire(payload_obj)?;
            refs.push((name.as_str(), *kind, buf.as_send_slice()));
            pinned.push(buf);
        }
        let borrowed: Vec<(&str, u8, &[u8])> = refs
            .iter()
            .map(|(n, k, s)| (*n, *k, unsafe { s.as_bytes() }))
            .collect();
        let bytes = pack_graph_v3_bytes(&borrowed).map_err(PyValueError::new_err)?;
        drop(pinned);
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyfunction]
    pub fn graph_unpack<'py>(
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<(String, u8, Bound<'py, PyBytes>)>> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        let fields = unpack_graph_bytes(raw).map_err(PyValueError::new_err)?;
        Ok(fields
            .into_iter()
            .map(|(name, kind, slice)| (name, kind, PyBytes::new(py, slice)))
            .collect())
    }

    #[pyfunction]
    pub fn parse_tensor_header(data: &Bound<'_, PyAny>) -> PyResult<(u32, Vec<usize>, usize)> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        parse_tensor_header_bytes(raw, true).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    pub fn pack_tensor_header<'py>(
        py: Python<'py>,
        dtype_idx: u32,
        shape: Vec<u32>,
        payload: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let buf = ReadOnlyPyBuf::acquire(payload)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        let out = pack_tensor_header_bytes(dtype_idx, &shape, raw, true);
        Ok(PyBytes::new(py, &out))
    }

    #[pyfunction]
    pub fn parse_numpy_header(data: &Bound<'_, PyAny>) -> PyResult<(u32, Vec<usize>, usize)> {
        let buf = ReadOnlyPyBuf::acquire(data)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        parse_tensor_header_bytes(raw, false).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    pub fn pack_numpy_header<'py>(
        py: Python<'py>,
        dtype_idx: u32,
        shape: Vec<u32>,
        payload: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let buf = ReadOnlyPyBuf::acquire(payload)?;
        let raw = unsafe { buf.as_send_slice().as_bytes() };
        let out = pack_tensor_header_bytes(dtype_idx, &shape, raw, false);
        Ok(PyBytes::new(py, &out))
    }

    pub fn register_serializers_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(nested_dumps, m)?)?;
        m.add_function(wrap_pyfunction!(nested_loads, m)?)?;
        m.add_function(wrap_pyfunction!(nested_dumps_batch, m)?)?;
        m.add_function(wrap_pyfunction!(nested_loads_batch, m)?)?;
        m.add_function(wrap_pyfunction!(jpeg_has_exif_app1, m)?)?;
        m.add_function(wrap_pyfunction!(jpeg_exif_orientation, m)?)?;
        m.add_function(wrap_pyfunction!(estimate_jpeg_quality, m)?)?;
        m.add_function(wrap_pyfunction!(decode_jpeg_chw, m)?)?;
        m.add_function(wrap_pyfunction!(decode_jpeg_hwc, m)?)?;
        m.add_function(wrap_pyfunction!(decode_jpeg_array_chw, m)?)?;
        m.add_function(wrap_pyfunction!(decode_jpeg_batch_chw, m)?)?;
        m.add_function(wrap_pyfunction!(graph_pack_v3, m)?)?;
        m.add_function(wrap_pyfunction!(graph_unpack, m)?)?;
        m.add_function(wrap_pyfunction!(parse_tensor_header, m)?)?;
        m.add_function(wrap_pyfunction!(pack_tensor_header, m)?)?;
        m.add_function(wrap_pyfunction!(parse_numpy_header, m)?)?;
        m.add_function(wrap_pyfunction!(pack_numpy_header, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jpeg_exif_scanner() {
        assert!(!jpeg_has_exif_app1_bytes(b"\xff\xd8\xff\xda"));
        let payload = b"Exif\0\0xxxx";
        let mut blob = vec![0xFF, 0xD8, 0xFF, 0xE1];
        blob.extend_from_slice(&((2 + payload.len()) as u16).to_be_bytes());
        blob.extend_from_slice(payload);
        blob.extend_from_slice(b"\xff\xda");
        assert!(jpeg_has_exif_app1_bytes(&blob));
    }

    #[test]
    fn test_graph_pack_unpack_roundtrip() {
        let fields = vec![
            ("x", 0u8, b"tensor_x".as_slice()),
            ("edge_index", 0u8, b"edges".as_slice()),
            ("_meta", 1u8, b"meta_bytes".as_slice()),
        ];
        let packed = pack_graph_v3_bytes(&fields).unwrap();
        let unpacked = unpack_graph_bytes(&packed).unwrap();
        assert_eq!(unpacked.len(), 3);
        assert_eq!(unpacked[0], ("x".to_string(), 0, b"tensor_x".as_slice()));
        assert_eq!(
            unpacked[1],
            ("edge_index".to_string(), 0, b"edges".as_slice())
        );
        assert_eq!(
            unpacked[2],
            ("_meta".to_string(), 1, b"meta_bytes".as_slice())
        );
    }

    #[test]
    fn test_tensor_and_numpy_header_roundtrip() {
        let payload = [1u8, 2, 3, 4, 5, 6];
        let be = pack_tensor_header_bytes(7, &[2, 3], &payload, true);
        let (dt, sh, off) = parse_tensor_header_bytes(&be, true).unwrap();
        assert_eq!((dt, sh, off), (7, vec![2, 3], 16));
        assert_eq!(&be[off..], &payload);

        let le = pack_tensor_header_bytes(5, &[3, 2], &payload, false);
        let (dt2, sh2, off2) = parse_tensor_header_bytes(&le, false).unwrap();
        assert_eq!((dt2, sh2, off2), (5, vec![3, 2], 16));
        assert_eq!(&le[off2..], &payload);
    }

    #[test]
    fn test_jpeg_luma_qtable_fill_bytes() {
        // JPEG SOI + multiple 0xFF fill bytes before DQT (0xDB) with 64-byte 8-bit luma table
        let mut blob = vec![0xFF, 0xD8, 0xFF, 0xFF, 0xFF, 0xDB];
        let seg_len: u16 = 2 + 1 + 64;
        blob.extend_from_slice(&seg_len.to_be_bytes());
        blob.push(0x00); // pq=0 (8-bit), tq=0 (luma)
        for i in 1u8..=64u8 {
            blob.push(i);
        }
        blob.extend_from_slice(&[0xFF, 0xD9]);
        let qt = jpeg_luma_qtable(&blob).expect("should parse DQT after 0xFF fill bytes");
        assert_eq!(qt[0], 1);
        assert_eq!(qt[63], 64);
    }

    #[test]
    fn test_jpeg_decompression_bomb_rejected() {
        // Minimal valid JPEG header (SOI + SOF0 + SOS + EOI) claiming 65535 x 65535 pixels
        // (> MAX_JPEG_DECODE_PIXELS) so `decode_headers()` succeeds and hits the bomb guard.
        let mut blob = vec![0xFF, 0xD8, 0xFF, 0xC0];
        let sof_body: [u8; 17] = [
            0, 17, // length = 17
            8,  // precision = 8
            0xFF, 0xFF, // height = 65535
            0xFF, 0xFF, // width = 65535
            3,    // components = 3
            1, 0x11, 0, // Y
            2, 0x11, 1, // Cb
            3, 0x11, 1, // Cr
        ];
        blob.extend_from_slice(&sof_body);
        // SOS marker so zune-jpeg completes `decode_headers()` before checking dimensions.
        blob.extend_from_slice(&[0xFF, 0xDA]);
        let sos_body: [u8; 12] = [
            0, 12, // length = 12
            3,  // Ns = 3 components in scan
            1, 0x00, // Y: DC 0, AC 0
            2, 0x11, // Cb: DC 1, AC 1
            3, 0x11, // Cr: DC 1, AC 1
            0, 63, 0, // Ss=0, Se=63, Ah/Al=0
        ];
        blob.extend_from_slice(&sos_body);
        blob.extend_from_slice(&[0xFF, 0xD9]);
        let err_chw = decode_jpeg_to_chw(&blob).unwrap_err();
        assert!(
            err_chw.contains("decompression bomb limit"),
            "unexpected CHW error: {err_chw}"
        );
        let err_hwc = decode_jpeg_to_hwc(&blob).unwrap_err();
        assert!(
            err_hwc.contains("decompression bomb limit"),
            "unexpected HWC error: {err_hwc}"
        );
    }
}
