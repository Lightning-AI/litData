// Copyright The Lightning AI team.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Self-contained GIL-free fused JPEG ROI + power-of-two IDCT + bilinear resize
// helper. Resolves libjpeg-turbo dynamically via dlopen/dlsym at runtime with
// zero link-time libjpeg-dev header dependency, supporting both ABI v80
// (libjpeg.so.8 / torchvision.libs / Homebrew) and ABI v62 (libjpeg.so.62 /
// pillow.libs).

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <vector>

namespace {

// Minimal libjpeg ABI definitions matching libjpeg-turbo v62 and v80.
using lj_boolean = int;
using lj_dimension = unsigned int;
using lj_sample = unsigned char;
using lj_samprow = lj_sample*;
using lj_samparray = lj_samprow*;

constexpr int LJ_FALSE = 0;
constexpr int LJ_TRUE = 1;
constexpr int LJ_HEADER_OK = 1;
constexpr int LJ_NUM_QUANT_TBLS = 4;
constexpr int LJ_NUM_HUFF_TBLS = 4;
constexpr int LJ_NUM_ARITH_TBLS = 16;
constexpr int LJ_MAX_COMPS_IN_SCAN = 4;
constexpr int LJ_D_MAX_BLOCKS_IN_MCU = 10;
constexpr int LJ_DCTSIZE2 = 64;

constexpr int LJ_CS_CMYK = 4;
constexpr int LJ_CS_YCCK = 5;
constexpr int LJ_CS_EXT_RGBX = 7;

constexpr int LJ_DCT_ISLOW = 0;
constexpr int LJ_DCT_IFAST = 1;

struct LjErrorMgr {
    void (*error_exit)(void* cinfo);
    void (*emit_message)(void* cinfo, int msg_level);
    void (*output_message)(void* cinfo);
    void (*format_message)(void* cinfo, char* buffer);
    void (*reset_error_mgr)(void* cinfo);
    int msg_code;
    union {
        int i[8];
        char s[80];
    } msg_parm;
    int trace_level;
    long num_warnings;
    const char* const* jpeg_message_table;
    int last_jpeg_message;
    const char* const* addon_message_table;
    int first_addon_message;
    int last_addon_message;
};

// Common prefix shared identically by libjpeg v62, v70, and v80 up through comp_info.
#define LJ_DECOMPRESS_COMMON_PREFIX                                           \
    LjErrorMgr* err;                                                          \
    void* mem;                                                                \
    void* progress;                                                           \
    void* client_data;                                                        \
    lj_boolean is_decompressor;                                               \
    int global_state;                                                         \
    void* src;                                                                \
    lj_dimension image_width;                                                 \
    lj_dimension image_height;                                                \
    int num_components;                                                       \
    int jpeg_color_space;                                                     \
    int out_color_space;                                                      \
    unsigned int scale_num;                                                   \
    unsigned int scale_denom;                                                 \
    double output_gamma;                                                      \
    lj_boolean buffered_image;                                                \
    lj_boolean raw_data_out;                                                  \
    int dct_method;                                                           \
    lj_boolean do_fancy_upsampling;                                           \
    lj_boolean do_block_smoothing;                                            \
    lj_boolean quantize_colors;                                               \
    int dither_mode;                                                          \
    lj_boolean two_pass_quantize;                                             \
    int desired_number_of_colors;                                             \
    lj_boolean enable_1pass_quant;                                            \
    lj_boolean enable_external_quant;                                         \
    lj_boolean enable_2pass_quant;                                            \
    lj_dimension output_width;                                                \
    lj_dimension output_height;                                               \
    int out_color_components;                                                 \
    int output_components;                                                    \
    int rec_outbuf_height;                                                    \
    int actual_number_of_colors;                                              \
    lj_samparray colormap;                                                    \
    lj_dimension output_scanline;                                             \
    int input_scan_number;                                                    \
    lj_dimension input_iMCU_row;                                              \
    int output_scan_number;                                                   \
    lj_dimension output_iMCU_row;                                             \
    int (*coef_bits)[LJ_DCTSIZE2];                                            \
    void* quant_tbl_ptrs[LJ_NUM_QUANT_TBLS];                                  \
    void* dc_huff_tbl_ptrs[LJ_NUM_HUFF_TBLS];                                 \
    void* ac_huff_tbl_ptrs[LJ_NUM_HUFF_TBLS];                                 \
    int data_precision;                                                       \
    void* comp_info

struct LjDecompressV62 {
    LJ_DECOMPRESS_COMMON_PREFIX;
    lj_boolean progressive_mode;
    lj_boolean arith_code;
    uint8_t arith_dc_L[LJ_NUM_ARITH_TBLS];
    uint8_t arith_dc_U[LJ_NUM_ARITH_TBLS];
    uint8_t arith_ac_K[LJ_NUM_ARITH_TBLS];
    unsigned int restart_interval;
    lj_boolean saw_JFIF_marker;
    uint8_t JFIF_major_version;
    uint8_t JFIF_minor_version;
    uint8_t density_unit;
    uint16_t X_density;
    uint16_t Y_density;
    lj_boolean saw_Adobe_marker;
    uint8_t Adobe_transform;
    lj_boolean CCIR601_sampling;
    void* marker_list;
    int max_h_samp_factor;
    int max_v_samp_factor;
    int min_DCT_scaled_size;
    lj_dimension total_iMCU_rows;
    lj_sample* sample_range_limit;
    int comps_in_scan;
    void* cur_comp_info[LJ_MAX_COMPS_IN_SCAN];
    lj_dimension MCUs_per_row;
    lj_dimension MCU_rows_in_scan;
    int blocks_in_MCU;
    int MCU_membership[LJ_D_MAX_BLOCKS_IN_MCU];
    int Ss, Se, Ah, Al;
    int unread_marker;
    void* master;
    void* main;
    void* coef;
    void* post;
    void* inputctl;
    void* marker;
    void* entropy;
    void* idct;
    void* upsample;
    void* cconvert;
    void* cquantize;
};

struct LjDecompressV70 {
    LJ_DECOMPRESS_COMMON_PREFIX;
    lj_boolean progressive_mode;
    lj_boolean arith_code;
    uint8_t arith_dc_L[LJ_NUM_ARITH_TBLS];
    uint8_t arith_dc_U[LJ_NUM_ARITH_TBLS];
    uint8_t arith_ac_K[LJ_NUM_ARITH_TBLS];
    unsigned int restart_interval;
    lj_boolean saw_JFIF_marker;
    uint8_t JFIF_major_version;
    uint8_t JFIF_minor_version;
    uint8_t density_unit;
    uint16_t X_density;
    uint16_t Y_density;
    lj_boolean saw_Adobe_marker;
    uint8_t Adobe_transform;
    lj_boolean CCIR601_sampling;
    void* marker_list;
    int max_h_samp_factor;
    int max_v_samp_factor;
    int min_DCT_h_scaled_size;
    int min_DCT_v_scaled_size;
    lj_dimension total_iMCU_rows;
    lj_sample* sample_range_limit;
    int comps_in_scan;
    void* cur_comp_info[LJ_MAX_COMPS_IN_SCAN];
    lj_dimension MCUs_per_row;
    lj_dimension MCU_rows_in_scan;
    int blocks_in_MCU;
    int MCU_membership[LJ_D_MAX_BLOCKS_IN_MCU];
    int Ss, Se, Ah, Al;
    int unread_marker;
    void* master;
    void* main;
    void* coef;
    void* post;
    void* inputctl;
    void* marker;
    void* entropy;
    void* idct;
    void* upsample;
    void* cconvert;
    void* cquantize;
};

struct LjDecompressV80 {
    LJ_DECOMPRESS_COMMON_PREFIX;
    lj_boolean is_baseline;
    lj_boolean progressive_mode;
    lj_boolean arith_code;
    uint8_t arith_dc_L[LJ_NUM_ARITH_TBLS];
    uint8_t arith_dc_U[LJ_NUM_ARITH_TBLS];
    uint8_t arith_ac_K[LJ_NUM_ARITH_TBLS];
    unsigned int restart_interval;
    lj_boolean saw_JFIF_marker;
    uint8_t JFIF_major_version;
    uint8_t JFIF_minor_version;
    uint8_t density_unit;
    uint16_t X_density;
    uint16_t Y_density;
    lj_boolean saw_Adobe_marker;
    uint8_t Adobe_transform;
    lj_boolean CCIR601_sampling;
    void* marker_list;
    int max_h_samp_factor;
    int max_v_samp_factor;
    int min_DCT_h_scaled_size;
    int min_DCT_v_scaled_size;
    lj_dimension total_iMCU_rows;
    lj_sample* sample_range_limit;
    int comps_in_scan;
    void* cur_comp_info[LJ_MAX_COMPS_IN_SCAN];
    lj_dimension MCUs_per_row;
    lj_dimension MCU_rows_in_scan;
    int blocks_in_MCU;
    int MCU_membership[LJ_D_MAX_BLOCKS_IN_MCU];
    int Ss, Se, Ah, Al;
    int block_size;
    const int* natural_order;
    int lim_Se;
    int unread_marker;
    void* master;
    void* main;
    void* coef;
    void* post;
    void* inputctl;
    void* marker;
    void* entropy;
    void* idct;
    void* upsample;
    void* cconvert;
    void* cquantize;
};

union LjDecompressAny {
    LjDecompressV62 v62;
    LjDecompressV70 v70;
    LjDecompressV80 v80;
};

// Verify that every accessed prefix field sits at the exact same offset across all ABIs.
static_assert(offsetof(LjDecompressV62, output_scanline) == offsetof(LjDecompressV80, output_scanline));
static_assert(offsetof(LjDecompressV62, comp_info) == offsetof(LjDecompressV80, comp_info));
static_assert(offsetof(LjDecompressV70, comp_info) == offsetof(LjDecompressV80, comp_info));

struct JpegApi {
    void* handle = nullptr;
    int lib_version = 0;
    size_t struct_size = 0;
    bool has_roi_accel = false;

    LjErrorMgr* (*std_error)(LjErrorMgr*) = nullptr;
    void (*create_decompress)(void*, int, size_t) = nullptr;
    void (*destroy_decompress)(void*) = nullptr;
    void (*mem_src)(void*, const unsigned char*, unsigned long) = nullptr;
    int (*read_header)(void*, lj_boolean) = nullptr;
    lj_boolean (*start_decompress)(void*) = nullptr;
    lj_dimension (*read_scanlines)(void*, lj_samparray, lj_dimension) = nullptr;
    lj_boolean (*finish_decompress)(void*) = nullptr;
    void (*abort_decompress)(void*) = nullptr;
    void (*crop_scanline)(void*, lj_dimension*, lj_dimension*) = nullptr;
    lj_dimension (*skip_scanlines)(void*, lj_dimension) = nullptr;
};

std::mutex g_api_mu;
JpegApi g_api;

struct JpegErrorMgr {
    LjErrorMgr pub;
    jmp_buf setjmp_buf;
};

void jpeg_error_exit_cb(void* cinfo_ptr) {
    auto* cinfo = reinterpret_cast<LjDecompressV62*>(cinfo_ptr);
    auto* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
    longjmp(err->setjmp_buf, 1);
}

void jpeg_output_message_cb(void*) {
    // Suppress stderr warnings in hot decode path.
}

bool probe_abi_version(const JpegApi& api, int version, size_t struct_size) {
    LjDecompressAny any;
    std::memset(&any, 0, sizeof(any));
    JpegErrorMgr jerr;
    std::memset(&jerr, 0, sizeof(jerr));
    any.v62.err = api.std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit_cb;
    jerr.pub.output_message = jpeg_output_message_cb;
    if (setjmp(jerr.setjmp_buf)) {
        return false;
    }
    api.create_decompress(&any, version, struct_size);
    api.destroy_decompress(&any);
    return true;
}

// Fast deterministic splitmix64 -> xoshiro256** PRNG for RandomResizedCrop.
struct FastRng {
    uint64_t s[4];
    explicit FastRng(uint64_t seed) {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 4; ++i) {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
            z += 0x9e3779b97f4a7c15ULL;
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }
    inline double uniform(double lo, double hi) {
        double u = (next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + u * (hi - lo);
    }
    inline int randint(int lo, int hi_inclusive) {
        if (hi_inclusive <= lo) return lo;
        uint64_t span = static_cast<uint64_t>(hi_inclusive - lo + 1);
        return lo + static_cast<int>(next_u64() % span);
    }
};

struct ThreadScratch {
    std::vector<uint8_t> roi_buf;
    std::vector<uint8_t> tmp_row;
    std::vector<lj_samprow> row_ptrs;
    std::vector<int32_t> x0;
    std::vector<int32_t> x1;
    std::vector<uint16_t> wx0;
    std::vector<uint16_t> wx1;
    std::vector<uint16_t> hrow0;
    std::vector<uint16_t> hrow1;
};

thread_local ThreadScratch g_scratch;

// Exact torchvision.transforms.v2.RandomResizedCrop parameter sampling.
inline void compute_rrc(
    int orig_w, int orig_h,
    double scale_min, double scale_max,
    double ratio_min, double ratio_max,
    uint64_t seed,
    int& cx, int& cy, int& cw, int& ch
) {
    FastRng rng(seed);
    double area = static_cast<double>(orig_w) * static_cast<double>(orig_h);
    double log_rmin = std::log(ratio_min);
    double log_rmax = std::log(ratio_max);

    for (int attempt = 0; attempt < 10; ++attempt) {
        double target_area = area * rng.uniform(scale_min, scale_max);
        double aspect = std::exp(rng.uniform(log_rmin, log_rmax));
        int w = static_cast<int>(std::llround(std::sqrt(target_area * aspect)));
        int h = static_cast<int>(std::llround(std::sqrt(target_area / aspect)));
        if (w > 0 && w <= orig_w && h > 0 && h <= orig_h) {
            cx = rng.randint(0, orig_w - w);
            cy = rng.randint(0, orig_h - h);
            cw = w;
            ch = h;
            return;
        }
    }
    // Center crop fallback matching torchvision.
    double in_ratio = static_cast<double>(orig_w) / static_cast<double>(orig_h);
    if (in_ratio < ratio_min) {
        cw = orig_w;
        ch = std::max(1, static_cast<int>(std::llround(cw / ratio_min)));
    } else if (in_ratio > ratio_max) {
        ch = orig_h;
        cw = std::max(1, static_cast<int>(std::llround(ch * ratio_max)));
    } else {
        cw = orig_w;
        ch = orig_h;
    }
    cw = std::min(cw, orig_w);
    ch = std::min(ch, orig_h);
    cx = (orig_w - cw) / 2;
    cy = (orig_h - ch) / 2;
}

inline void horiz_resample_rgbx(
    const uint8_t* __restrict src_row,
    uint16_t* __restrict dst_row,
    const int32_t* __restrict x0,
    const int32_t* __restrict x1,
    const uint16_t* __restrict wx0,
    const uint16_t* __restrict wx1,
    int out_w
) {
    for (int ox = 0; ox < out_w; ++ox) {
        const uint8_t* p0 = src_row + static_cast<size_t>(x0[ox]) * 4;
        const uint8_t* p1 = src_row + static_cast<size_t>(x1[ox]) * 4;
        const uint16_t w0 = wx0[ox];
        const uint16_t w1 = wx1[ox];
        dst_row[ox * 3 + 0] = static_cast<uint16_t>((p0[0] * w0 + p1[0] * w1 + 128) >> 8);
        dst_row[ox * 3 + 1] = static_cast<uint16_t>((p0[1] * w0 + p1[1] * w1 + 128) >> 8);
        dst_row[ox * 3 + 2] = static_cast<uint16_t>((p0[2] * w0 + p1[2] * w1 + 128) >> 8);
    }
}

int decode_jpeg_impl(
    const uint8_t* jpeg_data,
    size_t jpeg_len,
    uint8_t* out_buf,
    int out_h,
    int out_w,
    int layout,          // 0 = HWC, 1 = CHW
    int crop_mode,       // 0 = full, 1 = center_crop (scale_min = crop_ratio), 2 = RRC, 3 = explicit
    int exp_x, int exp_y, int exp_w, int exp_h,
    double scale_min, double scale_max,
    double ratio_min, double ratio_max,
    uint64_t seed,
    int use_roi_accel,   // 1 = power-of-two IDCT scale + crop_scanline + skip_scanlines, 0 = full decode
    int fast_mode        // 0 = ISLOW + fancy upsample, 1 = IFAST + no fancy upsample
) {
    if (!g_api.handle || !jpeg_data || jpeg_len == 0 || !out_buf || out_h <= 0 || out_w <= 0) {
        return -1;
    }

    const JpegApi& api = g_api;
    const bool roi_enabled = (use_roi_accel != 0) && api.has_roi_accel;

    LjDecompressAny any{};
    LjDecompressV62& cinfo = any.v62;
    JpegErrorMgr jerr{};
    cinfo.err = api.std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit_cb;
    jerr.pub.output_message = jpeg_output_message_cb;

    if (setjmp(jerr.setjmp_buf)) {
        api.destroy_decompress(&any);
        return -2;
    }

    api.create_decompress(&any, api.lib_version, api.struct_size);
    api.mem_src(&any, jpeg_data, static_cast<unsigned long>(jpeg_len));

    if (api.read_header(&any, LJ_TRUE) != LJ_HEADER_OK) {
        api.destroy_decompress(&any);
        return -3;
    }

    const int orig_w = static_cast<int>(cinfo.image_width);
    const int orig_h = static_cast<int>(cinfo.image_height);
    if (orig_w <= 0 || orig_h <= 0) {
        api.destroy_decompress(&any);
        return -4;
    }

    int cx = 0, cy = 0, cw = orig_w, ch = orig_h;
    if (crop_mode == 1) {
        double frac = (scale_min > 0.0 && scale_min <= 1.0) ? scale_min : 0.875;
        int side = std::max(1, static_cast<int>(std::llround(std::min(orig_w, orig_h) * frac)));
        cw = std::min(side, orig_w);
        ch = std::min(side, orig_h);
        cx = (orig_w - cw) / 2;
        cy = (orig_h - ch) / 2;
    } else if (crop_mode == 2) {
        compute_rrc(orig_w, orig_h, scale_min, scale_max, ratio_min, ratio_max, seed, cx, cy, cw, ch);
    } else if (crop_mode == 3) {
        cx = std::clamp(exp_x, 0, orig_w - 1);
        cy = std::clamp(exp_y, 0, orig_h - 1);
        cw = std::clamp(exp_w, 1, orig_w - cx);
        ch = std::clamp(exp_h, 1, orig_h - cy);
    }

    const bool is_cmyk = (cinfo.jpeg_color_space == LJ_CS_CMYK || cinfo.jpeg_color_space == LJ_CS_YCCK);
    cinfo.out_color_space = is_cmyk ? LJ_CS_CMYK : LJ_CS_EXT_RGBX;
    cinfo.dct_method = fast_mode ? LJ_DCT_IFAST : LJ_DCT_ISLOW;
    cinfo.do_fancy_upsampling = fast_mode ? LJ_FALSE : LJ_TRUE;
    cinfo.do_block_smoothing = LJ_FALSE;

    if (use_roi_accel) {
        int sn_w = (out_w * 8 + cw - 1) / cw;
        int sn_h = (out_h * 8 + ch - 1) / ch;
        int req = std::max(sn_w, sn_h);
        // libjpeg-turbo only provides SIMD IDCT for power-of-two {1, 2, 4, 8}/8.
        // Non-power-of-two {3, 5, 6, 7}/8 fall back to scalar C and are up to 66% slower.
        int sn = (req <= 1) ? 1 : (req <= 2) ? 2 : (req <= 4) ? 4 : 8;
        cinfo.scale_num = static_cast<unsigned int>(sn);
        cinfo.scale_denom = 8;
    } else {
        cinfo.scale_num = 1;
        cinfo.scale_denom = 1;
    }

    api.start_decompress(&any);

    const int scaled_w = static_cast<int>(cinfo.output_width);
    const int scaled_h = static_cast<int>(cinfo.output_height);
    const int ncomp = cinfo.output_components;  // 4 for RGBX or CMYK
    if (scaled_w <= 0 || scaled_h <= 0 || ncomp != 4) {
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        return -7;
    }

    const double sx_ratio = static_cast<double>(scaled_w) / static_cast<double>(orig_w);
    const double sy_ratio = static_cast<double>(scaled_h) / static_cast<double>(orig_h);

    const double fx0 = cx * sx_ratio;
    const double fy0 = cy * sy_ratio;
    const double fw = std::max(1e-6, cw * sx_ratio);
    const double fh = std::max(1e-6, ch * sy_ratio);

    int sy0 = 0, sy1 = scaled_h;
    int sx0 = 0, sx1 = scaled_w;
    if (roi_enabled) {
        sx0 = std::clamp(static_cast<int>(std::floor(fx0)), 0, scaled_w - 1);
        sy0 = std::clamp(static_cast<int>(std::floor(fy0)), 0, scaled_h - 1);
        sx1 = std::clamp(static_cast<int>(std::ceil(fx0 + fw)) + 1, sx0 + 1, scaled_w);
        sy1 = std::clamp(static_cast<int>(std::ceil(fy0 + fh)) + 1, sy0 + 1, scaled_h);
    }

    int crop_x_aligned = 0;
    int decoded_w = scaled_w;
    if (roi_enabled && (sx0 > 0 || sx1 < scaled_w)) {
        lj_dimension xoff = static_cast<lj_dimension>(sx0);
        lj_dimension xw = static_cast<lj_dimension>(sx1 - sx0);
        api.crop_scanline(&any, &xoff, &xw);
        crop_x_aligned = static_cast<int>(xoff);
        decoded_w = static_cast<int>(cinfo.output_width);
    }

    ThreadScratch& sc = g_scratch;
    const size_t row_stride = static_cast<size_t>(decoded_w) * static_cast<size_t>(ncomp);

    int actual_y0 = 0;
    if (roi_enabled && sy0 > 0) {
        api.skip_scanlines(&any, static_cast<lj_dimension>(sy0));
        if (static_cast<int>(cinfo.output_scanline) < sy0) {
            if (sc.tmp_row.size() < row_stride) sc.tmp_row.resize(row_stride);
            while (static_cast<int>(cinfo.output_scanline) < sy0) {
                lj_samprow dummy = sc.tmp_row.data();
                if (api.read_scanlines(&any, &dummy, 1) == 0) break;
            }
        }
        actual_y0 = static_cast<int>(cinfo.output_scanline);
    }

    const int rows_to_read = std::max(1, std::min(sy1, scaled_h) - actual_y0);
    if (actual_y0 >= scaled_h) {
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        return -5;
    }

    const size_t need_bytes = static_cast<size_t>(rows_to_read) * row_stride;
    if (sc.roi_buf.size() < need_bytes) sc.roi_buf.resize(need_bytes);
    if (sc.row_ptrs.size() < static_cast<size_t>(rows_to_read)) sc.row_ptrs.resize(rows_to_read);

    uint8_t* roi_ptr = sc.roi_buf.data();
    for (int r = 0; r < rows_to_read; ++r) {
        sc.row_ptrs[r] = roi_ptr + static_cast<size_t>(r) * row_stride;
    }

    int read_so_far = 0;
    while (read_so_far < rows_to_read && cinfo.output_scanline < cinfo.output_height) {
        int batch = std::min(16, rows_to_read - read_so_far);
        lj_dimension got = api.read_scanlines(&any, sc.row_ptrs.data() + read_so_far, static_cast<lj_dimension>(batch));
        if (got == 0) break;
        read_so_far += static_cast<int>(got);
    }

    if (cinfo.output_scanline >= cinfo.output_height) {
        api.finish_decompress(&any);
    } else {
        api.abort_decompress(&any);
    }
    api.destroy_decompress(&any);

    if (read_so_far <= 0) return -6;

    if (is_cmyk) {
        const size_t npix = static_cast<size_t>(read_so_far) * static_cast<size_t>(decoded_w);
        for (size_t i = 0; i < npix; ++i) {
            uint8_t* p = roi_ptr + i * 4;
            uint32_t c = p[0], m = p[1], y = p[2], k = p[3];
            p[0] = static_cast<uint8_t>((c * k + 127) / 255);
            p[1] = static_cast<uint8_t>((m * k + 127) / 255);
            p[2] = static_cast<uint8_t>((y * k + 127) / 255);
            p[3] = 255;
        }
    }

    if (sc.x0.size() < static_cast<size_t>(out_w)) {
        sc.x0.resize(out_w);
        sc.x1.resize(out_w);
        sc.wx0.resize(out_w);
        sc.wx1.resize(out_w);
        sc.hrow0.resize(static_cast<size_t>(out_w) * 3);
        sc.hrow1.resize(static_cast<size_t>(out_w) * 3);
    }

    const double step_x = fw / static_cast<double>(out_w);
    const double base_x = (fx0 - static_cast<double>(crop_x_aligned)) + 0.5 * step_x - 0.5;
    const int max_x = decoded_w - 1;

    for (int ox = 0; ox < out_w; ++ox) {
        double gx = base_x + ox * step_x;
        if (gx <= 0.0) {
            sc.x0[ox] = 0;
            sc.x1[ox] = 0;
            sc.wx0[ox] = 256;
            sc.wx1[ox] = 0;
        } else if (gx >= max_x) {
            sc.x0[ox] = max_x;
            sc.x1[ox] = max_x;
            sc.wx0[ox] = 256;
            sc.wx1[ox] = 0;
        } else {
            int ix = static_cast<int>(gx);
            uint16_t w1 = static_cast<uint16_t>(std::llround((gx - ix) * 256.0));
            sc.x0[ox] = ix;
            sc.x1[ox] = ix + 1;
            sc.wx1[ox] = w1;
            sc.wx0[ox] = static_cast<uint16_t>(256 - w1);
        }
    }

    const double step_y = fh / static_cast<double>(out_h);
    const double base_y = (fy0 - static_cast<double>(actual_y0)) + 0.5 * step_y - 0.5;
    const int max_y = read_so_far - 1;

    int cached_y[2] = {-1, -1};
    uint16_t* hbuf[2] = {sc.hrow0.data(), sc.hrow1.data()};

    auto get_hrow = [&](int ry, int slot_hint) -> uint16_t* {
        if (cached_y[0] == ry) return hbuf[0];
        if (cached_y[1] == ry) return hbuf[1];
        cached_y[slot_hint] = ry;
        horiz_resample_rgbx(
            roi_ptr + static_cast<size_t>(ry) * row_stride,
            hbuf[slot_hint],
            sc.x0.data(), sc.x1.data(), sc.wx0.data(), sc.wx1.data(),
            out_w
        );
        return hbuf[slot_hint];
    };

    const size_t hw_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
    uint8_t* ch0 = out_buf;
    uint8_t* ch1 = out_buf + hw_plane;
    uint8_t* ch2 = out_buf + hw_plane * 2;

    for (int oy = 0; oy < out_h; ++oy) {
        double gy = base_y + oy * step_y;
        int y0, y1;
        uint16_t wy0, wy1;
        if (gy <= 0.0) {
            y0 = y1 = 0;
            wy0 = 256;
            wy1 = 0;
        } else if (gy >= max_y) {
            y0 = y1 = max_y;
            wy0 = 256;
            wy1 = 0;
        } else {
            y0 = static_cast<int>(gy);
            y1 = y0 + 1;
            wy1 = static_cast<uint16_t>(std::llround((gy - y0) * 256.0));
            wy0 = static_cast<uint16_t>(256 - wy1);
        }

        int slot0 = (cached_y[0] == y1) ? 1 : 0;
        uint16_t* r0 = get_hrow(y0, slot0);
        int slot1 = (r0 == hbuf[0]) ? 1 : 0;
        uint16_t* r1 = (y1 == y0) ? r0 : get_hrow(y1, slot1);

        if (layout == 0) {
            uint8_t* __restrict dst = out_buf + static_cast<size_t>(oy) * static_cast<size_t>(out_w) * 3;
            const int n = out_w * 3;
            for (int k = 0; k < n; ++k) {
                dst[k] = static_cast<uint8_t>((r0[k] * wy0 + r1[k] * wy1 + 128) >> 8);
            }
        } else {
            const size_t row_off = static_cast<size_t>(oy) * static_cast<size_t>(out_w);
            uint8_t* __restrict d0 = ch0 + row_off;
            uint8_t* __restrict d1 = ch1 + row_off;
            uint8_t* __restrict d2 = ch2 + row_off;
            for (int ox = 0; ox < out_w; ++ox) {
                d0[ox] = static_cast<uint8_t>((r0[ox * 3 + 0] * wy0 + r1[ox * 3 + 0] * wy1 + 128) >> 8);
                d1[ox] = static_cast<uint8_t>((r0[ox * 3 + 1] * wy0 + r1[ox * 3 + 1] * wy1 + 128) >> 8);
                d2[ox] = static_cast<uint8_t>((r0[ox * 3 + 2] * wy0 + r1[ox * 3 + 2] * wy1 + 128) >> 8);
            }
        }
    }

    return 0;
}

}  // namespace

extern "C" {

// Load libjpeg dynamically from `lib_path` and verify ABI version (80 / 62 / 70).
// Returns 0 on success, negative error code otherwise.
int fused_jpeg_init(const char* lib_path) {
    if (!lib_path || !*lib_path) return -1;
    std::lock_guard<std::mutex> lk(g_api_mu);
    if (g_api.handle) return 0;

    void* h = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return -2;

    JpegApi cand;
    cand.handle = h;
    cand.std_error = reinterpret_cast<decltype(cand.std_error)>(dlsym(h, "jpeg_std_error"));
    cand.create_decompress = reinterpret_cast<decltype(cand.create_decompress)>(dlsym(h, "jpeg_CreateDecompress"));
    cand.destroy_decompress = reinterpret_cast<decltype(cand.destroy_decompress)>(dlsym(h, "jpeg_destroy_decompress"));
    cand.mem_src = reinterpret_cast<decltype(cand.mem_src)>(dlsym(h, "jpeg_mem_src"));
    cand.read_header = reinterpret_cast<decltype(cand.read_header)>(dlsym(h, "jpeg_read_header"));
    cand.start_decompress = reinterpret_cast<decltype(cand.start_decompress)>(dlsym(h, "jpeg_start_decompress"));
    cand.read_scanlines = reinterpret_cast<decltype(cand.read_scanlines)>(dlsym(h, "jpeg_read_scanlines"));
    cand.finish_decompress = reinterpret_cast<decltype(cand.finish_decompress)>(dlsym(h, "jpeg_finish_decompress"));
    cand.abort_decompress = reinterpret_cast<decltype(cand.abort_decompress)>(dlsym(h, "jpeg_abort_decompress"));
    cand.crop_scanline = reinterpret_cast<decltype(cand.crop_scanline)>(dlsym(h, "jpeg_crop_scanline"));
    cand.skip_scanlines = reinterpret_cast<decltype(cand.skip_scanlines)>(dlsym(h, "jpeg_skip_scanlines"));

    if (!cand.std_error || !cand.create_decompress || !cand.destroy_decompress || !cand.mem_src ||
        !cand.read_header || !cand.start_decompress || !cand.read_scanlines || !cand.finish_decompress ||
        !cand.abort_decompress) {
        dlclose(h);
        return -3;
    }

    cand.has_roi_accel = (cand.crop_scanline != nullptr && cand.skip_scanlines != nullptr);
    if (!cand.has_roi_accel) {
        dlclose(h);
        return -5;
    }

    if (probe_abi_version(cand, 80, sizeof(LjDecompressV80))) {
        cand.lib_version = 80;
        cand.struct_size = sizeof(LjDecompressV80);
    } else if (probe_abi_version(cand, 62, sizeof(LjDecompressV62))) {
        cand.lib_version = 62;
        cand.struct_size = sizeof(LjDecompressV62);
    } else if (probe_abi_version(cand, 70, sizeof(LjDecompressV70))) {
        cand.lib_version = 70;
        cand.struct_size = sizeof(LjDecompressV70);
    } else {
        dlclose(h);
        return -4;
    }

    g_api = cand;
    return 0;
}

int fused_jpeg_abi_version() {
    return g_api.lib_version;
}

int fused_jpeg_has_roi_accel() {
    return g_api.has_roi_accel ? 1 : 0;
}

int decode_jpeg_one(
    const uint8_t* jpeg_data,
    size_t jpeg_len,
    uint8_t* out_buf,
    int out_h,
    int out_w,
    int layout,
    int crop_mode,
    int exp_x, int exp_y, int exp_w, int exp_h,
    double scale_min, double scale_max,
    double ratio_min, double ratio_max,
    uint64_t seed,
    int use_roi_accel,
    int fast_mode
) {
    return decode_jpeg_impl(
        jpeg_data, jpeg_len, out_buf, out_h, out_w, layout, crop_mode,
        exp_x, exp_y, exp_w, exp_h,
        scale_min, scale_max, ratio_min, ratio_max,
        seed, use_roi_accel, fast_mode
    );
}

}  // extern "C"
