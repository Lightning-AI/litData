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
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
using lj_error_exit_fn = void (*)(void* cinfo);
using lj_emit_message_fn = void (*)(void* cinfo, int msg_level);
using lj_output_message_fn = void (*)(void* cinfo);
using lj_format_message_fn = void (*)(void* cinfo, char* buffer);
using lj_reset_error_mgr_fn = void (*)(void* cinfo);
}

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

constexpr uint64_t kMaxImagePixels = 90000000ULL;
constexpr size_t kMaxRoiBytes = static_cast<size_t>(kMaxImagePixels) * 4ULL;
constexpr size_t kScratchHighWaterBytes = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kScratchAuxHighWaterBytes = 4ULL * 1024ULL * 1024ULL;

struct LjErrorMgr {
    lj_error_exit_fn error_exit;
    lj_emit_message_fn emit_message;
    lj_output_message_fn output_message;
    lj_format_message_fn format_message;
    lj_reset_error_mgr_fn reset_error_mgr;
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
std::atomic<bool> g_api_ready{false};
JpegApi g_api;
pthread_once_t g_api_atfork_once = PTHREAD_ONCE_INIT;

void api_atfork_prepare() {
    g_api_mu.lock();
}
void api_atfork_parent() {
    g_api_mu.unlock();
}
void api_atfork_child() {
    g_api_mu.unlock();
}
void register_api_atfork() {
    pthread_atfork(api_atfork_prepare, api_atfork_parent, api_atfork_child);
}

struct JpegErrorMgr {
    LjErrorMgr pub;
    jmp_buf setjmp_buf;
    int corrupt_warnings;
};

}  // namespace

extern "C" {

static void jpeg_error_exit_cb(void* cinfo_ptr) {
    auto* cinfo = reinterpret_cast<LjDecompressV62*>(cinfo_ptr);
    auto* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
    longjmp(err->setjmp_buf, 1);
}

static void jpeg_output_message_cb(void*) {
    // Suppress stderr warnings in hot decode path.
}

static void jpeg_emit_message_cb(void* cinfo_ptr, int msg_level) {
    if (msg_level < 0) {
        auto* cinfo = reinterpret_cast<LjDecompressV62*>(cinfo_ptr);
        auto* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
        err->pub.num_warnings++;
        err->corrupt_warnings++;
    }
}

}  // extern "C"

namespace {

bool probe_abi_version(const JpegApi& api, int version, size_t struct_size) {
    LjDecompressAny any;
    std::memset(&any, 0, sizeof(any));
    JpegErrorMgr jerr;
    std::memset(&jerr, 0, sizeof(jerr));
    any.v62.err = api.std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit_cb;
    jerr.pub.output_message = jpeg_output_message_cb;
    jerr.pub.emit_message = jpeg_emit_message_cb;
    if (setjmp(jerr.setjmp_buf)) {
        return false;
    }
    api.create_decompress(&any, version, struct_size);
    api.destroy_decompress(&any);
    return true;
}

// ABI-independent scan of raw JPEG markers before SOS for APP14 "Adobe".
bool jpeg_has_adobe_app14(const uint8_t* data, size_t len) noexcept {
    if (!data || len < 4 || data[0] != 0xFF || data[1] != 0xD8) return false;
    size_t pos = 2;
    while (pos < len) {
        if (data[pos] != 0xFF) return false;
        while (pos < len && data[pos] == 0xFF) ++pos;
        if (pos >= len) return false;
        const uint8_t marker = data[pos++];
        if (marker == 0xDA || marker == 0xD9) return false;  // SOS or EOI
        if (marker == 0x00 || marker == 0x01 || marker == 0xD8 ||
            (marker >= 0xD0 && marker <= 0xD7)) {
            continue;
        }
        if (pos + 2 > len) return false;
        const size_t seg_len = (static_cast<size_t>(data[pos]) << 8) | static_cast<size_t>(data[pos + 1]);
        if (seg_len < 2 || pos + seg_len > len) return false;
        if (marker == 0xEE && seg_len >= 14 && std::memcmp(data + pos + 2, "Adobe", 5) == 0) {
            return true;
        }
        pos += seg_len;
    }
    return false;
}

static inline void convert_cmyk_rgba_inplace(uint8_t* buf, size_t npix, bool saw_adobe) noexcept {
    if (saw_adobe) {
        for (size_t i = 0; i < npix; ++i) {
            uint8_t* p = buf + i * 4;
            uint32_t c = p[0], m = p[1], y = p[2], k = p[3];
            p[0] = static_cast<uint8_t>((c * k + 127) / 255);
            p[1] = static_cast<uint8_t>((m * k + 127) / 255);
            p[2] = static_cast<uint8_t>((y * k + 127) / 255);
            p[3] = 255;
        }
    } else {
        for (size_t i = 0; i < npix; ++i) {
            uint8_t* p = buf + i * 4;
            uint32_t c = 255 - p[0], m = 255 - p[1], y = 255 - p[2], k = 255 - p[3];
            p[0] = static_cast<uint8_t>((c * k + 127) / 255);
            p[1] = static_cast<uint8_t>((m * k + 127) / 255);
            p[2] = static_cast<uint8_t>((y * k + 127) / 255);
            p[3] = 255;
        }
    }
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

template <typename T>
bool safe_resize(std::vector<T>& v, size_t n) noexcept {
    if (v.size() >= n) return true;
    try {
        v.resize(n);
        return true;
    } catch (...) {
        return false;
    }
}

inline void shrink_scratch(ThreadScratch& sc) noexcept {
    if (sc.roi_buf.capacity() > kScratchHighWaterBytes) {
        std::vector<uint8_t>().swap(sc.roi_buf);
    }
    if (sc.tmp_row.capacity() > kScratchAuxHighWaterBytes) {
        std::vector<uint8_t>().swap(sc.tmp_row);
    }
    if (sc.row_ptrs.capacity() * sizeof(lj_samprow) > kScratchAuxHighWaterBytes) {
        std::vector<lj_samprow>().swap(sc.row_ptrs);
    }
}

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
        double wf = std::sqrt(target_area * aspect);
        double hf = std::sqrt(target_area / aspect);
        if (std::isfinite(wf) && wf >= 0.5 && wf <= static_cast<double>(orig_w) + 0.5 &&
            std::isfinite(hf) && hf >= 0.5 && hf <= static_cast<double>(orig_h) + 0.5) {
            int w = static_cast<int>(std::llround(wf));
            int h = static_cast<int>(std::llround(hf));
            if (w > 0 && w <= orig_w && h > 0 && h <= orig_h) {
                cx = rng.randint(0, orig_w - w);
                cy = rng.randint(0, orig_h - h);
                cw = w;
                ch = h;
                return;
            }
        }
    }
    // Center crop fallback matching torchvision.
    double in_ratio = static_cast<double>(orig_w) / static_cast<double>(orig_h);
    if (in_ratio < ratio_min) {
        cw = orig_w;
        double hf = static_cast<double>(cw) / ratio_min;
        if (!std::isfinite(hf)) {
            ch = orig_h;
        } else {
            double clamped_h = std::max(1.0, std::min(hf, static_cast<double>(orig_h)));
            ch = std::max(1, static_cast<int>(std::llround(clamped_h)));
        }
    } else if (in_ratio > ratio_max) {
        ch = orig_h;
        double wf = static_cast<double>(ch) * ratio_max;
        if (!std::isfinite(wf)) {
            cw = orig_w;
        } else {
            double clamped_w = std::max(1.0, std::min(wf, static_cast<double>(orig_w)));
            cw = std::max(1, static_cast<int>(std::llround(clamped_w)));
        }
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
        const size_t dst_off = static_cast<size_t>(ox) * 3;
        dst_row[dst_off + 0] = static_cast<uint16_t>((p0[0] * w0 + p1[0] * w1 + 128) >> 8);
        dst_row[dst_off + 1] = static_cast<uint16_t>((p0[1] * w0 + p1[1] * w1 + 128) >> 8);
        dst_row[dst_off + 2] = static_cast<uint16_t>((p0[2] * w0 + p1[2] * w1 + 128) >> 8);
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
    if (!g_api_ready.load(std::memory_order_acquire) || !jpeg_data || jpeg_len == 0 || !out_buf) {
        return -1;
    }
    if (out_w <= 0 || out_h <= 0 || out_w > 65535 || out_h > 65535 ||
        static_cast<uint64_t>(out_w) * static_cast<uint64_t>(out_h) > kMaxImagePixels ||
        (layout != 0 && layout != 1)) {
        return -1;
    }
    if (crop_mode == 2 &&
        !(std::isfinite(scale_min) && std::isfinite(scale_max) &&
          std::isfinite(ratio_min) && std::isfinite(ratio_max) &&
          scale_min > 0.0 && scale_max >= scale_min &&
          ratio_min > 0.0 && ratio_max >= ratio_min)) {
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
    jerr.pub.emit_message = jpeg_emit_message_cb;
    jerr.corrupt_warnings = 0;

    volatile bool in_error = false;
    volatile bool header_parsed = false;
    volatile bool in_roi_phase = false;

    if (setjmp(jerr.setjmp_buf)) {
        if (in_error) {
            shrink_scratch(g_scratch);
            return -2;
        }
        in_error = true;
        api.destroy_decompress(&any);
        shrink_scratch(g_scratch);
        if (use_roi_accel != 0 && header_parsed && in_roi_phase) {
            // Retry once without ROI accel (e.g. lossless SOF3 where crop/skip is unsupported).
            return decode_jpeg_impl(
                jpeg_data, jpeg_len, out_buf, out_h, out_w, layout, crop_mode,
                exp_x, exp_y, exp_w, exp_h,
                scale_min, scale_max, ratio_min, ratio_max,
                seed, /*use_roi_accel=*/0, fast_mode
            );
        }
        return -2;
    }

    api.create_decompress(&any, api.lib_version, api.struct_size);
    api.mem_src(&any, jpeg_data, static_cast<unsigned long>(jpeg_len));

    if (api.read_header(&any, LJ_TRUE) != LJ_HEADER_OK) {
        api.destroy_decompress(&any);
        return -3;
    }

    const uint64_t orig_w_u64 = static_cast<uint64_t>(cinfo.image_width);
    const uint64_t orig_h_u64 = static_cast<uint64_t>(cinfo.image_height);
    if (orig_w_u64 == 0 || orig_h_u64 == 0 ||
        orig_w_u64 > 65535ULL || orig_h_u64 > 65535ULL ||
        orig_w_u64 * orig_h_u64 > kMaxImagePixels) {
        api.destroy_decompress(&any);
        return -4;
    }
    const int orig_w = static_cast<int>(orig_w_u64);
    const int orig_h = static_cast<int>(orig_h_u64);
    header_parsed = true;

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

    if (use_roi_accel != 0) {
        const int64_t sn_w = (static_cast<int64_t>(out_w) * 8 + cw - 1) / cw;
        const int64_t sn_h = (static_cast<int64_t>(out_h) * 8 + ch - 1) / ch;
        const int64_t req = std::max(sn_w, sn_h);
        // libjpeg-turbo only provides SIMD IDCT for power-of-two {1, 2, 4, 8}/8.
        // Non-power-of-two {3, 5, 6, 7}/8 fall back to scalar C and are up to 66% slower.
        const int sn = (req <= 1) ? 1 : (req <= 2) ? 2 : (req <= 4) ? 4 : 8;
        cinfo.scale_num = static_cast<unsigned int>(sn);
        cinfo.scale_denom = 8;
        in_roi_phase = true;
    } else {
        cinfo.scale_num = 1;
        cinfo.scale_denom = 1;
    }

    api.start_decompress(&any);

    const uint64_t scaled_w_u64 = static_cast<uint64_t>(cinfo.output_width);
    const uint64_t scaled_h_u64 = static_cast<uint64_t>(cinfo.output_height);
    const int ncomp = cinfo.output_components;  // 4 for RGBX or CMYK
    if (scaled_w_u64 == 0 || scaled_h_u64 == 0 ||
        scaled_w_u64 > 65535ULL || scaled_h_u64 > 65535ULL ||
        scaled_w_u64 * scaled_h_u64 > kMaxImagePixels || ncomp != 4) {
        in_roi_phase = false;
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        return -7;
    }
    const int scaled_w = static_cast<int>(scaled_w_u64);
    const int scaled_h = static_cast<int>(scaled_h_u64);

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
        if (decoded_w <= 0 || static_cast<uint64_t>(decoded_w) > scaled_w_u64) {
            in_roi_phase = false;
            api.abort_decompress(&any);
            api.destroy_decompress(&any);
            return -7;
        }
    }

    ThreadScratch& sc = g_scratch;
    const size_t row_stride = static_cast<size_t>(decoded_w) * static_cast<size_t>(ncomp);
    if (row_stride == 0 || row_stride > kMaxRoiBytes) {
        in_roi_phase = false;
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        shrink_scratch(sc);
        return -7;
    }

    int actual_y0 = 0;
    if (roi_enabled && sy0 > 0) {
        api.skip_scanlines(&any, static_cast<lj_dimension>(sy0));
        if (static_cast<int>(cinfo.output_scanline) < sy0) {
            if (!safe_resize(sc.tmp_row, row_stride)) {
                in_roi_phase = false;
                api.abort_decompress(&any);
                api.destroy_decompress(&any);
                shrink_scratch(sc);
                return -7;
            }
            while (static_cast<int>(cinfo.output_scanline) < sy0) {
                lj_samprow dummy = sc.tmp_row.data();
                if (api.read_scanlines(&any, &dummy, 1) == 0) break;
            }
        }
        actual_y0 = static_cast<int>(cinfo.output_scanline);
    }

    in_roi_phase = false;

    if (jerr.corrupt_warnings > 0) {
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        shrink_scratch(sc);
        return -8;
    }

    if (actual_y0 >= scaled_h) {
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        shrink_scratch(sc);
        return -5;
    }

    const int rows_to_read = std::max(1, std::min(sy1, scaled_h) - actual_y0);

    // Zero-resize full-resolution strip fast path: decode in 16-row strips directly into
    // `out_buf` so 67–90 MP images never hit `kMaxRoiBytes` and cut peak scratch RAM >55%.
    if (crop_mode == 0 && out_h == orig_h && out_w == orig_w &&
        scaled_h == orig_h && scaled_w == orig_w &&
        decoded_w == orig_w && actual_y0 == 0 && crop_x_aligned == 0 &&
        rows_to_read == orig_h) {
        constexpr int kStripRows = 16;
        const int strip_h = std::min(kStripRows, orig_h);
        const uint64_t strip_bytes_u64 =
            static_cast<uint64_t>(strip_h) * static_cast<uint64_t>(row_stride);
        if (strip_bytes_u64 > kMaxRoiBytes ||
            !safe_resize(sc.roi_buf, static_cast<size_t>(strip_bytes_u64)) ||
            !safe_resize(sc.row_ptrs, static_cast<size_t>(strip_h))) {
            api.abort_decompress(&any);
            api.destroy_decompress(&any);
            shrink_scratch(sc);
            return -7;
        }
        uint8_t* strip_ptr = sc.roi_buf.data();
        for (int r = 0; r < strip_h; ++r) {
            sc.row_ptrs[r] = strip_ptr + static_cast<size_t>(r) * row_stride;
        }

        const bool saw_adobe = is_cmyk && jpeg_has_adobe_app14(jpeg_data, jpeg_len);
        const size_t npix_total = static_cast<size_t>(orig_h) * static_cast<size_t>(orig_w);
        int read_so_far = 0;
        while (read_so_far < orig_h && cinfo.output_scanline < cinfo.output_height) {
            int batch = std::min(strip_h, orig_h - read_so_far);
            lj_dimension got = api.read_scanlines(
                &any, sc.row_ptrs.data(), static_cast<lj_dimension>(batch));
            if (got == 0) break;
            const size_t strip_pix = static_cast<size_t>(got) * static_cast<size_t>(orig_w);
            if (is_cmyk) {
                convert_cmyk_rgba_inplace(strip_ptr, strip_pix, saw_adobe);
            }
            const size_t pix_off = static_cast<size_t>(read_so_far) * static_cast<size_t>(orig_w);
            if (layout == 0) {
                uint8_t* __restrict dst = out_buf + pix_off * 3;
                const uint8_t* __restrict src = strip_ptr;
                for (size_t i = 0; i < strip_pix; ++i) {
                    dst[i * 3 + 0] = src[i * 4 + 0];
                    dst[i * 3 + 1] = src[i * 4 + 1];
                    dst[i * 3 + 2] = src[i * 4 + 2];
                }
            } else {
                uint8_t* __restrict d0 = out_buf + pix_off;
                uint8_t* __restrict d1 = out_buf + npix_total + pix_off;
                uint8_t* __restrict d2 = out_buf + npix_total * 2 + pix_off;
                const uint8_t* __restrict src = strip_ptr;
                for (size_t i = 0; i < strip_pix; ++i) {
                    d0[i] = src[i * 4 + 0];
                    d1[i] = src[i * 4 + 1];
                    d2[i] = src[i * 4 + 2];
                }
            }
            read_so_far += static_cast<int>(got);
        }

        if (cinfo.output_scanline >= cinfo.output_height) {
            api.finish_decompress(&any);
        } else {
            api.abort_decompress(&any);
        }
        api.destroy_decompress(&any);

        if (jerr.corrupt_warnings > 0) {
            shrink_scratch(sc);
            return -8;
        }
        if (read_so_far != orig_h) {
            shrink_scratch(sc);
            return -6;
        }
        shrink_scratch(sc);
        return 0;
    }

    const uint64_t need_bytes_u64 = static_cast<uint64_t>(rows_to_read) * static_cast<uint64_t>(row_stride);
    if (need_bytes_u64 > kMaxRoiBytes) {
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        shrink_scratch(sc);
        return -7;
    }
    const size_t need_bytes = static_cast<size_t>(need_bytes_u64);
    if (!safe_resize(sc.roi_buf, need_bytes) ||
        !safe_resize(sc.row_ptrs, static_cast<size_t>(rows_to_read))) {
        api.abort_decompress(&any);
        api.destroy_decompress(&any);
        shrink_scratch(sc);
        return -7;
    }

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

    if (jerr.corrupt_warnings > 0) {
        shrink_scratch(sc);
        return -8;
    }
    if (read_so_far <= 0) {
        shrink_scratch(sc);
        return -6;
    }

    if (is_cmyk) {
        const bool saw_adobe = jpeg_has_adobe_app14(jpeg_data, jpeg_len);
        const size_t npix = static_cast<size_t>(read_so_far) * static_cast<size_t>(decoded_w);
        convert_cmyk_rgba_inplace(roi_ptr, npix, saw_adobe);
    }

    const size_t out_w_sz = static_cast<size_t>(out_w);
    const size_t out_w3 = out_w_sz * 3;
    if (!safe_resize(sc.x0, out_w_sz) ||
        !safe_resize(sc.x1, out_w_sz) ||
        !safe_resize(sc.wx0, out_w_sz) ||
        !safe_resize(sc.wx1, out_w_sz) ||
        !safe_resize(sc.hrow0, out_w3) ||
        !safe_resize(sc.hrow1, out_w3)) {
        shrink_scratch(sc);
        return -7;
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

    const size_t hw_plane = static_cast<size_t>(out_h) * out_w_sz;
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
            uint8_t* __restrict dst = out_buf + static_cast<size_t>(oy) * out_w3;
            for (size_t k = 0; k < out_w3; ++k) {
                dst[k] = static_cast<uint8_t>((r0[k] * wy0 + r1[k] * wy1 + 128) >> 8);
            }
        } else {
            const size_t row_off = static_cast<size_t>(oy) * out_w_sz;
            uint8_t* __restrict d0 = ch0 + row_off;
            uint8_t* __restrict d1 = ch1 + row_off;
            uint8_t* __restrict d2 = ch2 + row_off;
            for (int ox = 0; ox < out_w; ++ox) {
                const size_t ox3 = static_cast<size_t>(ox) * 3;
                d0[ox] = static_cast<uint8_t>((r0[ox3 + 0] * wy0 + r1[ox3 + 0] * wy1 + 128) >> 8);
                d1[ox] = static_cast<uint8_t>((r0[ox3 + 1] * wy0 + r1[ox3 + 1] * wy1 + 128) >> 8);
                d2[ox] = static_cast<uint8_t>((r0[ox3 + 2] * wy0 + r1[ox3 + 2] * wy1 + 128) >> 8);
            }
        }
    }

    shrink_scratch(sc);
    return 0;
}

}  // namespace

extern "C" {

// Load libjpeg dynamically from `lib_path` and verify ABI version (80 / 62 / 70).
// Returns 0 on success, negative error code otherwise.
int fused_jpeg_init(const char* lib_path) {
    if (!lib_path || !*lib_path) return -1;
    if (g_api_ready.load(std::memory_order_acquire)) return 0;
    pthread_once(&g_api_atfork_once, register_api_atfork);
    std::lock_guard<std::mutex> lk(g_api_mu);
    if (g_api_ready.load(std::memory_order_relaxed)) return 0;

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
    g_api_ready.store(true, std::memory_order_release);
    return 0;
}

int fused_jpeg_abi_version() {
    if (!g_api_ready.load(std::memory_order_acquire)) return 0;
    return g_api.lib_version;
}

int fused_jpeg_has_roi_accel() {
    if (!g_api_ready.load(std::memory_order_acquire)) return 0;
    return g_api.has_roi_accel ? 1 : 0;
}

static inline uint16_t read_u16_endian(const uint8_t* p, bool le) {
    return le ? (uint16_t(p[0]) | (uint16_t(p[1]) << 8))
              : ((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

static inline uint32_t read_u32_endian(const uint8_t* p, bool le) {
    if (le) {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8)
             | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16)
         | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

static int parse_exif_orientation_fast(const uint8_t* data, size_t seg_start, size_t seg_end) {
    if (seg_start + 14 > seg_end) return 1;
    if (std::memcmp(data + seg_start, "Exif\0\0", 6) != 0) return 1;
    size_t tiff = seg_start + 6;
    bool le = false;
    if (data[tiff] == 'I' && data[tiff + 1] == 'I') {
        le = true;
    } else if (data[tiff] == 'M' && data[tiff + 1] == 'M') {
        le = false;
    } else {
        return 1;
    }
    if (read_u16_endian(data + tiff + 2, le) != 42) return 1;
    uint32_t ifd_off = read_u32_endian(data + tiff + 4, le);
    if (ifd_off < 8 || size_t(ifd_off) > seg_end - tiff || seg_end - tiff - size_t(ifd_off) < 2) {
        return 1;
    }
    size_t ifd_pos = tiff + size_t(ifd_off);
    uint16_t num_entries = read_u16_endian(data + ifd_pos, le);
    size_t entry_pos = ifd_pos + 2;
    size_t max_entries = (seg_end - entry_pos) / 12;
    if (num_entries < max_entries) max_entries = num_entries;
    for (size_t i = 0; i < max_entries; ++i) {
        uint16_t tag = read_u16_endian(data + entry_pos, le);
        if (tag == 0x0112) {
            uint16_t typ = read_u16_endian(data + entry_pos + 2, le);
            uint32_t cnt = read_u32_endian(data + entry_pos + 4, le);
            if (cnt == 1) {
                uint32_t orient = 1;
                if (typ == 3) {
                    orient = read_u16_endian(data + entry_pos + 8, le);
                } else if (typ == 1) {
                    orient = data[entry_pos + 8];
                } else if (typ == 4) {
                    orient = read_u32_endian(data + entry_pos + 8, le);
                } else {
                    // Conservative fallback for unusual TIFF types so PIL handles orientation.
                    return 2;
                }
                return (orient >= 1 && orient <= 8) ? int(orient) : 1;
            }
            return 1;
        }
        entry_pos += 12;
    }
    return 1;
}

static int jpeg_exif_orientation_fast(const uint8_t* data, size_t n) {
    if (n < 4 || data[0] != 0xFF || data[1] != 0xD8) return 1;
    size_t pos = 2;
    int exif_app1_count = 0;
    while (pos < n) {
        if (data[pos] != 0xFF) return 1;
        while (pos < n && data[pos] == 0xFF) ++pos;
        if (pos >= n) return 1;
        uint8_t marker = data[pos++];
        if (marker == 0xDA || marker == 0xD9) return 1;  // SOS or EOI
        if (marker == 0x00 || marker == 0x01 || marker == 0xD8
            || (marker >= 0xD0 && marker <= 0xD7)) {
            continue;
        }
        if (pos + 2 > n) return 1;
        size_t seg_len = (size_t(data[pos]) << 8) | size_t(data[pos + 1]);
        if (seg_len < 2 || pos + seg_len > n) return 1;
        if (marker == 0xE1 && seg_len >= 16) {
            size_t seg_start = pos + 2;
            if (std::memcmp(data + seg_start, "Exif\0\0", 6) == 0) {
                if (++exif_app1_count > 1) return 2;
                int orient = parse_exif_orientation_fast(data, seg_start, pos + seg_len);
                if (orient != 1) return orient;
            }
        }
        pos += seg_len;
    }
    return 1;
}

// Parse JPEG header only (no Huffman/IDCT decode) to obtain native (height, width)
// for zero-resize native-resolution decoding. Returns:
//   0   on success (writes *out_h, *out_w)
//  -99  if EXIF Orientation != 1 (caller should fall back to EXIF-aware decoder)
//  < 0  on invalid/corrupt/non-JPEG buffer or dimensions exceeding kMaxImagePixels.
int decode_jpeg_header(
    const uint8_t* jpeg_data,
    size_t jpeg_len,
    int* out_h,
    int* out_w
) {
    if (!g_api_ready.load(std::memory_order_acquire) || !jpeg_data || jpeg_len < 4 || !out_h || !out_w) {
        return -1;
    }
    if (jpeg_data[0] != 0xFF || jpeg_data[1] != 0xD8) {
        return -10;
    }
    if (jpeg_exif_orientation_fast(jpeg_data, jpeg_len) != 1) {
        return -99;
    }
    const JpegApi& api = g_api;
    LjDecompressAny any{};
    LjDecompressV62& cinfo = any.v62;
    JpegErrorMgr jerr{};
    cinfo.err = api.std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit_cb;
    jerr.pub.emit_message = jpeg_emit_message_cb;
    jerr.pub.output_message = jpeg_output_message_cb;
    jerr.corrupt_warnings = 0;

    volatile bool in_error = false;
    if (setjmp(jerr.setjmp_buf)) {
        if (!in_error) {
            in_error = true;
            api.destroy_decompress(&any);
        }
        return -2;
    }
    api.create_decompress(&any, api.lib_version, api.struct_size);
    api.mem_src(&any, jpeg_data, static_cast<unsigned long>(jpeg_len));
    if (api.read_header(&any, LJ_TRUE) != LJ_HEADER_OK) {
        api.destroy_decompress(&any);
        return -3;
    }
    const uint64_t w = static_cast<uint64_t>(cinfo.image_width);
    const uint64_t h = static_cast<uint64_t>(cinfo.image_height);
    api.destroy_decompress(&any);
    if (w == 0 || h == 0 || w > 65535ULL || h > 65535ULL || w * h > kMaxImagePixels) {
        return -4;
    }
    if (jerr.corrupt_warnings > 0) {
        return -8;
    }
    *out_h = static_cast<int>(h);
    *out_w = static_cast<int>(w);
    return 0;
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

static bool validate_batch_geometry(int count, int out_h, int out_w, size_t out_stride) {
    if (count <= 0) return true;
    if (out_h <= 0 || out_w <= 0 || out_h > 65535 || out_w > 65535 ||
        static_cast<uint64_t>(out_h) * static_cast<uint64_t>(out_w) > kMaxImagePixels) {
        return false;
    }
    const size_t h = static_cast<size_t>(out_h);
    const size_t w = static_cast<size_t>(out_w);
    if (h > SIZE_MAX / w || h * w > SIZE_MAX / 3) {
        return false;
    }
    const size_t frame_bytes = h * w * 3;
    if (count > 1) {
        if (out_stride < frame_bytes) {
            return false;
        }
        if (static_cast<size_t>(count - 1) > (SIZE_MAX - frame_bytes) / out_stride) {
            return false;
        }
    }
    return true;
}

// Batch decode `count` JPEGs directly into contiguous output slices `out_base + i * out_stride`
// in a single GIL-free FFI transition. Returns 0 if every image succeeded natively, or the
// number of items requiring fallback/error inspection (per-item status written to `rc_out`,
// where `-99` denotes non-identity EXIF orientation requiring PIL fallback).
int decode_jpeg_batch(
    const uintptr_t* jpeg_ptrs,
    const size_t* jpeg_lens,
    int count,
    uint8_t* out_base,
    size_t out_stride,
    int out_h,
    int out_w,
    int layout,
    int crop_mode,
    int exp_x, int exp_y, int exp_w, int exp_h,
    double scale_min, double scale_max,
    double ratio_min, double ratio_max,
    const uint64_t* seeds,
    int use_roi_accel,
    int fast_mode,
    int* rc_out
) {
    if (!g_api_ready.load(std::memory_order_acquire) || count < 0 ||
        (count > 0 && (!jpeg_ptrs || !jpeg_lens || !out_base || !seeds || !rc_out))) {
        return -1;
    }
    if (!validate_batch_geometry(count, out_h, out_w, out_stride)) {
        return -1;
    }
    int non_zero = 0;
    for (int i = 0; i < count; ++i) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(jpeg_ptrs[i]);
        size_t len = jpeg_lens[i];
        int rc = 0;
        if (ptr == nullptr || len == 0) {
            rc = -1;
        } else if (len < 2 || ptr[0] != 0xFF || ptr[1] != 0xD8) {
            rc = -10;
        } else if (jpeg_exif_orientation_fast(ptr, len) != 1) {
            rc = -99;
        } else {
            rc = decode_jpeg_impl(
                ptr, len, out_base + size_t(i) * out_stride, out_h, out_w, layout, crop_mode,
                exp_x, exp_y, exp_w, exp_h,
                scale_min, scale_max, ratio_min, ratio_max,
                seeds[i], use_roi_accel, fast_mode
            );
        }
        rc_out[i] = rc;
        if (rc != 0) ++non_zero;
    }
    return non_zero;
}

}  // extern "C"

namespace {

struct JpegBatchJob {
    const uintptr_t* jpeg_ptrs;
    const size_t* jpeg_lens;
    int count;
    uint8_t* out_base;
    size_t out_stride;
    int out_h;
    int out_w;
    int layout;
    int crop_mode;
    int exp_x;
    int exp_y;
    int exp_w;
    int exp_h;
    double scale_min;
    double scale_max;
    double ratio_min;
    double ratio_max;
    const uint64_t* seeds;
    int use_roi_accel;
    int fast_mode;
    int* rc_out;

    std::atomic<int> next_idx{0};
    std::atomic<int> non_zero{0};
    int active_helpers = 0;
    std::condition_variable done_cv;
};

static inline void run_jpeg_batch_job_chunks(JpegBatchJob* job) noexcept {
    constexpr int kChunk = 4;
    int local_nz = 0;
    while (true) {
        const int start = job->next_idx.fetch_add(kChunk, std::memory_order_relaxed);
        if (start >= job->count) break;
        const int end = std::min(start + kChunk, job->count);
        for (int i = start; i < end; ++i) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(job->jpeg_ptrs[i]);
            size_t len = job->jpeg_lens[i];
            int rc = 0;
            if (ptr == nullptr || len == 0) {
                rc = -1;
            } else if (len < 2 || ptr[0] != 0xFF || ptr[1] != 0xD8) {
                rc = -10;
            } else if (jpeg_exif_orientation_fast(ptr, len) != 1) {
                rc = -99;
            } else {
                rc = decode_jpeg_impl(
                    ptr, len, job->out_base + size_t(i) * job->out_stride,
                    job->out_h, job->out_w, job->layout, job->crop_mode,
                    job->exp_x, job->exp_y, job->exp_w, job->exp_h,
                    job->scale_min, job->scale_max, job->ratio_min, job->ratio_max,
                    job->seeds[i], job->use_roi_accel, job->fast_mode
                );
            }
            job->rc_out[i] = rc;
            if (rc != 0) ++local_nz;
        }
    }
    if (local_nz > 0) {
        job->non_zero.fetch_add(local_nz, std::memory_order_relaxed);
    }
}

struct JpegBatchPool {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<JpegBatchJob*> queue;
    int spawned_workers = 0;
    int idle_workers = 0;
    int max_workers = 4;

    JpegBatchPool() {
        unsigned int hw = std::thread::hardware_concurrency();
        int cap = hw > 0 ? static_cast<int>(hw) : 4;
        if (cap < 2) cap = 2;
        if (cap > 64) cap = 64;
        max_workers = cap;
    }

    void worker_loop() {
        while (true) {
            JpegBatchJob* job = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                ++idle_workers;
                cv.wait(lk, [this]() { return !queue.empty(); });
                --idle_workers;
                job = queue.front();
                queue.pop_front();
                if (job->next_idx.load(std::memory_order_relaxed) >= job->count) {
                    continue;
                }
                ++job->active_helpers;
            }
            run_jpeg_batch_job_chunks(job);
            {
                std::lock_guard<std::mutex> lk(mu);
                --job->active_helpers;
                if (job->active_helpers == 0) {
                    job->done_cv.notify_one();
                }
            }
        }
    }
};

std::mutex g_pool_init_mu;
std::atomic<JpegBatchPool*> g_pool_ptr{nullptr};
std::atomic<bool> g_atfork_registered{false};

void jpeg_pool_atfork_prepare() {
    g_pool_init_mu.lock();
}
void jpeg_pool_atfork_parent() {
    g_pool_init_mu.unlock();
}
void jpeg_pool_atfork_child() {
    // Discard parent's dead worker pool without locking its mutex.
    g_pool_ptr.store(nullptr, std::memory_order_relaxed);
    g_pool_init_mu.unlock();
}

JpegBatchPool* get_jpeg_batch_pool() {
    JpegBatchPool* p = g_pool_ptr.load(std::memory_order_acquire);
    if (p != nullptr) return p;
    std::lock_guard<std::mutex> lk(g_pool_init_mu);
    p = g_pool_ptr.load(std::memory_order_relaxed);
    if (p != nullptr) return p;
    if (!g_atfork_registered.exchange(true, std::memory_order_relaxed)) {
        pthread_atfork(jpeg_pool_atfork_prepare, jpeg_pool_atfork_parent, jpeg_pool_atfork_child);
    }
    p = new JpegBatchPool();
    g_pool_ptr.store(p, std::memory_order_release);
    return p;
}

}  // namespace

extern "C" {

// Intra-batch multi-threaded JPEG decode into contiguous output slots using a persistent,
// fork-safe work-stealing C++ helper pool. The calling thread participates as worker 0,
// so `num_threads <= 1` or tiny batches execute inline with zero thread overhead.
int decode_jpeg_batch_mt(
    const uintptr_t* jpeg_ptrs,
    const size_t* jpeg_lens,
    int count,
    uint8_t* out_base,
    size_t out_stride,
    int out_h,
    int out_w,
    int layout,
    int crop_mode,
    int exp_x, int exp_y, int exp_w, int exp_h,
    double scale_min, double scale_max,
    double ratio_min, double ratio_max,
    const uint64_t* seeds,
    int use_roi_accel,
    int fast_mode,
    int* rc_out,
    int num_threads
) {
    if (!g_api_ready.load(std::memory_order_acquire) || count < 0 ||
        (count > 0 && (!jpeg_ptrs || !jpeg_lens || !out_base || !seeds || !rc_out))) {
        return -1;
    }
    if (!validate_batch_geometry(count, out_h, out_w, out_stride)) {
        return -1;
    }
    if (num_threads <= 1 || count <= 4) {
        return decode_jpeg_batch(
            jpeg_ptrs, jpeg_lens, count, out_base, out_stride,
            out_h, out_w, layout, crop_mode,
            exp_x, exp_y, exp_w, exp_h,
            scale_min, scale_max, ratio_min, ratio_max,
            seeds, use_roi_accel, fast_mode, rc_out
        );
    }
    const int helpers = std::min(num_threads - 1, (count - 1) / 4);
    if (helpers <= 0) {
        return decode_jpeg_batch(
            jpeg_ptrs, jpeg_lens, count, out_base, out_stride,
            out_h, out_w, layout, crop_mode,
            exp_x, exp_y, exp_w, exp_h,
            scale_min, scale_max, ratio_min, ratio_max,
            seeds, use_roi_accel, fast_mode, rc_out
        );
    }

    JpegBatchPool* pool = get_jpeg_batch_pool();
    JpegBatchJob job{
        jpeg_ptrs, jpeg_lens, count, out_base, out_stride,
        out_h, out_w, layout, crop_mode,
        exp_x, exp_y, exp_w, exp_h,
        scale_min, scale_max, ratio_min, ratio_max,
        seeds, use_roi_accel, fast_mode, rc_out
    };

    {
        std::lock_guard<std::mutex> lk(pool->mu);
        if (pool->idle_workers < helpers && pool->spawned_workers < pool->max_workers) {
            const int to_spawn = std::min(helpers - pool->idle_workers, pool->max_workers - pool->spawned_workers);
            for (int t = 0; t < to_spawn; ++t) {
                try {
                    std::thread([pool]() { pool->worker_loop(); }).detach();
                    ++pool->spawned_workers;
                } catch (...) {
                    break;
                }
            }
        }
        for (int h = 0; h < helpers; ++h) {
            pool->queue.push_back(&job);
        }
    }
    for (int h = 0; h < helpers; ++h) {
        pool->cv.notify_one();
    }

    run_jpeg_batch_job_chunks(&job);

    {
        std::unique_lock<std::mutex> lk(pool->mu);
        pool->queue.erase(std::remove(pool->queue.begin(), pool->queue.end(), &job), pool->queue.end());
        job.done_cv.wait(lk, [&job]() { return job.active_helpers == 0; });
    }
    return job.non_zero.load(std::memory_order_relaxed);
}

}  // extern "C"
