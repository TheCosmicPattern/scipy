/* Portable C17 exact exponent-bin accumulator and certified order-1/2 kernels
 * for scipy.stats.kstat / kstatvar with optional accelerated reductions.
 *
 * - Unified dtype encoding (`enum ks_fmt`) shared across Cython and C17.
 * - Optional ARM NEON intrinsics and no mandatory 128-bit extensions
 *   (portable `{lo, hi}` fallback for MSVC and `-DKSTAT_PORTABLE`).
 * - Hardware `fma()` when fast (`__aarch64__`, `__FMA__`, `FP_FAST_FMA`) and
 *   exact inline Veltkamp-Dekker splitting otherwise (`-DKSTAT_NO_FMA`,
 *   baseline x86-64 wheels, MSVC) so software `libm fma()` is never called.
 * - Preserves caller sticky IEEE-754 exception flags across speculative tiles.
 */
#ifndef SCIPY_STATS_KSTAT_H
#define SCIPY_STATS_KSTAT_H

#include <fenv.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if (defined(__aarch64__) || defined(__FMA__) || defined(FP_FAST_FMA)) \
    && !defined(KSTAT_NO_FMA) && !defined(KSTAT_PORTABLE)
#define KS_USE_HW_FMA 1
#endif

/* Unified input format tags across _kstat.pyx and _kstat.h. */
enum ks_fmt {
    KS_FMT_F64  = 0,
    KS_FMT_F32  = 1,
    KS_FMT_F16  = 2,
    KS_FMT_I64  = 3,
    KS_FMT_U64  = 4,
    KS_FMT_I32  = 5,
    KS_FMT_U32  = 6,
    KS_FMT_I16  = 7,
    KS_FMT_U16  = 8,
    KS_FMT_I8   = 9,
    KS_FMT_U8   = 10,
    KS_FMT_BOOL = 11
};

enum {
    KS_MAX_SHIFT = 2045,
    /* Power j needs floor(j*max_shift/32) + digit_count(j) + 1
     * slots including the final carry. For j=1..4 the maxima are
     * f64 (66,132,198,264), f32 (9,18,27,35), f16 (2,3,5,6)
     * and integers (3,5,7,9). Reserve j times the first width. */
    KS_BINS      = 66,
    KS_BINS_F32  = 9,
    KS_BINS_F16  = 2,
    KS_BINS_INT  = 3,
    KS_BLOCK     = 1 << 16,
    KS_WIDEN     = 128
};

/* === 1. Sticky FP flag preservation & portable bit-scan helpers === */

/* Exact integer transfer at a language boundary. Word order is low first;
 * byte order is explicit on every host, including the portable build. */
static inline void ks_words_import(uint64_t *words, const char *bytes, size_t n)
{
    const uint8_t *p = (const uint8_t *)bytes;
    for (size_t i = 0; i < n; ++i) {
        uint64_t word = 0;
        for (int j = 0; j < 8; ++j) word |= (uint64_t)p[8*i+j] << (8*j);
        words[i] = word;
    }
}

static inline void ks_words_export(char *bytes, const uint64_t *words, size_t n)
{
    uint8_t *p = (uint8_t *)bytes;
    for (size_t i = 0; i < n; ++i) {
        for (int j = 0; j < 8; ++j) p[8*i+j] = (uint8_t)(words[i] >> (8*j));
    }
}

/* One block contributes fewer than 2^48 in magnitude to a signed bin.
 * Normalize its base-2^32 carry while exporting; keep the final signed
 * carry so cancellation never becomes an unsigned magnitude. */
static inline void ks_bins_export(char *bytes, const int64_t *bins, size_t n)
{
    int64_t carry = 0;
    uint8_t *p = (uint8_t *)bytes;
    for (size_t i = 0; i < n; ++i) {
        int64_t total = bins[i] + carry;
        uint32_t word = (uint32_t)total;
        for (int j = 0; j < 4; ++j) p[4*i+j] = (uint8_t)(word >> (8*j));
        carry = (int64_t)((uint64_t)total >> 32) - ((int64_t)(total < 0) << 32);
    }
    uint32_t word = (uint32_t)carry;
    for (int j = 0; j < 4; ++j) p[4*n+j] = (uint8_t)(word >> (8*j));
}

static inline int ks_speculative_fp_mask(void)
{
    int flags = 0;
#ifdef FE_INVALID
    flags |= FE_INVALID;
#endif
#ifdef FE_OVERFLOW
    flags |= FE_OVERFLOW;
#endif
#ifdef FE_UNDERFLOW
    flags |= FE_UNDERFLOW;
#endif
    return flags;
}

static inline int ks_enter_speculative_fp(void)
{
    int mask = ks_speculative_fp_mask();
    return mask ? fetestexcept(mask) : 0;
}

static inline void ks_restore_speculative_fp(int prior)
{
    int clear = (~prior) & ks_speculative_fp_mask();
    if (clear && fetestexcept(clear)) {
        feclearexcept(clear);
    }
}

static inline int ks_clz64(uint64_t x)
{
#if (defined(__GNUC__) || defined(__clang__)) && !defined(KSTAT_PORTABLE)
    return __builtin_clzll(x);
#elif defined(_MSC_VER) && defined(_M_X64) && !defined(KSTAT_PORTABLE)
    unsigned long idx;
    _BitScanReverse64(&idx, x);
    return (int)(63 - idx);
#else
    int n = 0;
    if (!(x >> 32)) { n += 32; x <<= 32; }
    if (!(x >> 48)) { n += 16; x <<= 16; }
    if (!(x >> 56)) { n += 8;  x <<= 8;  }
    if (!(x >> 60)) { n += 4;  x <<= 4;  }
    if (!(x >> 62)) { n += 2;  x <<= 2;  }
    if (!(x >> 63)) { n += 1; }
    return n;
#endif
}

static inline int ks_ctz64(uint64_t x)
{
#if (defined(__GNUC__) || defined(__clang__)) && !defined(KSTAT_PORTABLE)
    return __builtin_ctzll(x);
#elif defined(_MSC_VER) && defined(_M_X64) && !defined(KSTAT_PORTABLE)
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return (int)idx;
#else
    int n = 0;
    if (!(x & 0xffffffffull)) { n += 32; x >>= 32; }
    if (!(x & 0xffffull))     { n += 16; x >>= 16; }
    if (!(x & 0xffull))       { n += 8;  x >>= 8;  }
    if (!(x & 0xfull))        { n += 4;  x >>= 4;  }
    if (!(x & 0x3ull))        { n += 2;  x >>= 2;  }
    if (!(x & 0x1ull))        { n += 1; }
    return n;
#endif
}

static inline uint64_t ks_bits(double x)
{
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline double ks_real(uint64_t u)
{
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline double ks_bits_to_f64(uint64_t u) { return ks_real(u); }

/* === 2. Pure-integer IEEE-754 widening, midpoint test, and narrowing === */

static inline int ks_midpoint(double x, int out_bits)
{
    uint64_t w = ks_bits(x) & (UINT64_MAX >> 1);
    int e = (int)(w >> 52) - 1023;
    int p = out_bits == 16 ? 11 : 24;
    int emin = out_bits == 16 ? -14 : -126;
    int emax = out_bits == 16 ? 15 : 127;
    if (e < emin - p || e > emax) {
        return 0;
    }
    int bit = e < emin ? (52 - p + emin - e) : (52 - p);
    uint64_t half = (uint64_t)1 << bit;
    return ((w | ((uint64_t)1 << 52)) & (2 * half - 1)) == half;
}

/* Widen a binary interchange word without performing floating arithmetic.
 * The caller supplies the source format; the sign, NaN payload and subnormal
 * occurrences remain part of the returned binary64 word. */
static inline uint64_t ks_binary_to_f64_bits(uint32_t u, int fbits, int ebits,
                                             int bias)
{
    uint32_t frac_mask = ((uint32_t)1 << fbits) - 1;
    uint32_t exp_mask = ((uint32_t)1 << ebits) - 1;
    uint64_t sign = (uint64_t)(u >> (fbits + ebits)) << 63;
    uint32_t exp = (u >> fbits) & exp_mask;
    uint32_t frac = u & frac_mask;
    if (exp == exp_mask) {
        return sign | ((uint64_t)0x7ffu << 52) | ((uint64_t)frac << (52 - fbits));
    }
    if (exp == 0u) {
        if (frac == 0u) {
            return sign;
        }
        int shift = 0;
        while (!(frac & ((uint32_t)1 << fbits))) {
            frac <<= 1;
            ++shift;
        }
        uint64_t sig = (uint64_t)(frac & frac_mask);
        uint64_t e64 = (uint64_t)(1023 - (bias - 1) - shift);
        return sign | (e64 << 52) | (sig << (52 - fbits));
    }
    return sign | ((uint64_t)(exp + (1023 - bias)) << 52)
                | ((uint64_t)frac << (52 - fbits));
}

static inline uint64_t ks_f32_to_f64_bits(uint32_t u)
{
    return ks_binary_to_f64_bits(u, 23, 8, 127);
}

static inline uint64_t ks_f16_to_f64_bits(uint16_t u)
{
    return ks_binary_to_f64_bits(u, 10, 5, 15);
}

static inline uint32_t ks_f64_to_narrow_rne(double x, int p, int emin,
                                            int emax, int bias)
{
    uint64_t u = ks_bits(x);
    uint32_t sign = (uint32_t)(u >> 63);
    int e_raw = (int)((u >> 52) & 2047);
    uint64_t frac = u & (((uint64_t)1 << 52) - 1);
    uint32_t exp_max = (uint32_t)(emax + bias + 1);
    int fbits = p - 1;
    int shift_sign = fbits + (p == 11 ? 5 : 8);
    if (e_raw == 2047) {
        if (frac) {
            return (sign << shift_sign) | (exp_max << fbits)
                   | ((uint32_t)1 << (fbits - 1));
        }
        return (sign << shift_sign) | (exp_max << fbits);
    }
    if (e_raw == 0 && frac == 0) {
        return sign << shift_sign;
    }
    int e = e_raw - 1023;
    if (e > emax) {
        return (sign << shift_sign) | (exp_max << fbits);
    }
    if (e < emin - p) {
        return sign << shift_sign;
    }
    uint64_t sig = ((uint64_t)1 << 52) | frac;
    int rshift;
    uint32_t eb;
    if (e >= emin) {
        rshift = 53 - p;
        eb = (uint32_t)(e + bias);
    } else {
        rshift = (53 - p) + (emin - e);
        eb = 0;
    }
    uint64_t q = sig >> rshift;
    uint64_t rem = sig & (((uint64_t)1 << rshift) - 1);
    uint64_t half = (uint64_t)1 << (rshift - 1);
    if (rem > half || (rem == half && (q & 1))) {
        ++q;
    }
    if (eb == 0) {
        return (sign << shift_sign) | (uint32_t)q;
    }
    if (q == ((uint64_t)1 << p)) {
        q = 0;
        ++eb;
        if (eb >= exp_max) {
            return (sign << shift_sign) | (exp_max << fbits);
        }
    } else {
        q &= ((uint64_t)1 << fbits) - 1;
    }
    return (sign << shift_sign) | (eb << fbits) | (uint32_t)q;
}

static inline uint32_t ks_f64_to_f32_rne(double x)
{
    return ks_f64_to_narrow_rne(x, 24, -126, 127, 127);
}

static inline uint16_t ks_f64_to_f16_rne(double x)
{
    return (uint16_t)ks_f64_to_narrow_rne(x, 11, -14, 15, 15);
}

/* === 3. Pure-C17 exact exponent-bin accumulator & nonfinite classifier === */

/* Multiply base-2**32 digits[0..size-1] by m <= 2**64 - 1 without 128-bit types.
 * Induction: carry <= 2**64 - 2 => low <= (2**32-1)**2 + (2**32-1) < 2**64 and
 * carry_next <= 2**64 - 2 < 2**64 (zero uint64_t overflow). */
static inline void ks_bin_multiply(uint32_t *digits, int size, uint64_t m)
{
    uint64_t carry = 0;
    for (int j = 0; j < size; ++j) {
        uint64_t low = (uint64_t)(uint32_t)m * digits[j] + (uint32_t)carry;
        carry = (m >> 32) * digits[j] + (carry >> 32) + (low >> 32);
        digits[j] = (uint32_t)low;
    }
    digits[size] = (uint32_t)carry;
    digits[size + 1] = (uint32_t)(carry >> 32);
}

/* Deposit base-2**32 digits into int64_t exponent bins. Over KS_BLOCK = 2**16
 * observations, |bins[k]| <= 2**16 * (2**32 - 1) < 2**48 << 2**63 - 1. */
static inline void ks_bin_deposit(int64_t *bins, const uint32_t *digits,
                                  int size, int shift, int sign)
{
    int offset = shift >> 5;
    int rem = shift & 31;
    uint64_t word = 0;
    for (int j = 0; j < size; ++j) {
        word = (word >> 32) | ((uint64_t)digits[j] << rem);
        bins[offset + j] += (int64_t)sign * (int64_t)(uint32_t)word;
    }
    bins[offset + size] += (int64_t)sign * (int64_t)(word >> 32);
}

static inline int ks_decode_word64(uint64_t bits, int fmt_code,
                                   uint64_t *m, int *sign)
{
    int floating = (fmt_code <= KS_FMT_F16);
    int signed_int = (fmt_code == KS_FMT_I64 || fmt_code == KS_FMT_I32
                      || fmt_code == KS_FMT_I16 || fmt_code == KS_FMT_I8);
    *sign = (floating || signed_int) ? (1 - 2 * (int)(bits >> 63)) : 1;
    if (!floating) {
        *m = (*sign < 0) ? ((~bits) + 1) : bits;
        return 0;
    }
    int exponent = (int)((bits >> 52) & 2047);
    if (exponent == 2047) {
        return -1;
    }
    uint64_t hidden = (uint64_t)1 << 52;
    *m = bits & (hidden - 1);
    if (exponent) {
        *m |= hidden;
        return exponent - 1;
    }
    return 0;
}

static inline void ks_load_tile64(const uint8_t *base, ptrdiff_t byte_stride,
                                  size_t count, int fmt_code, uint64_t *tile)
{
    const uint8_t *p = base;
    if (fmt_code == KS_FMT_F64 || fmt_code == KS_FMT_I64 || fmt_code == KS_FMT_U64) {
        for (size_t i = 0; i < count; ++i) {
            memcpy(&tile[i], p, 8);
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_F32) {
        for (size_t i = 0; i < count; ++i) {
            uint32_t u32;
            memcpy(&u32, p, 4);
            tile[i] = ks_f32_to_f64_bits(u32);
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_F16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t u16;
            memcpy(&u16, p, 2);
            tile[i] = ks_f16_to_f64_bits(u16);
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_I32) {
        for (size_t i = 0; i < count; ++i) {
            int32_t i32;
            memcpy(&i32, p, 4);
            tile[i] = (uint64_t)(int64_t)i32;
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_U32) {
        for (size_t i = 0; i < count; ++i) {
            uint32_t u32;
            memcpy(&u32, p, 4);
            tile[i] = (uint64_t)u32;
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_I16) {
        for (size_t i = 0; i < count; ++i) {
            int16_t i16;
            memcpy(&i16, p, 2);
            tile[i] = (uint64_t)(int64_t)i16;
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_U16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t u16;
            memcpy(&u16, p, 2);
            tile[i] = (uint64_t)u16;
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_I8) {
        for (size_t i = 0; i < count; ++i) {
            int8_t i8;
            memcpy(&i8, p, 1);
            tile[i] = (uint64_t)(int64_t)i8;
            p += byte_stride;
        }
    } else if (fmt_code == KS_FMT_U8) {
        for (size_t i = 0; i < count; ++i) {
            tile[i] = (uint64_t)p[0];
            p += byte_stride;
        }
    } else {  /* KS_FMT_BOOL */
        for (size_t i = 0; i < count; ++i) {
            tile[i] = (uint64_t)(p[0] != 0);
            p += byte_stride;
        }
    }
}

/* Accumulate up to KS_BLOCK observations directly into caller-supplied stack
 * `bins[(1 + 2 + 3 + 4) * KS_BINS]`. Returns:
 *   -1 if a nonfinite float was encountered,
 *    0 if every observation in the block was zero,
 *    1 if nonzero bins were populated (setting *nbins_out, *unit_out,
 *      *first_out, *last_out). */
static inline int ks_sums_block_c17(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                    size_t count, int fmt_code, int order,
                                    int64_t *bins, int *nbins_out,
                                    int *unit_out, int *first_out, int *last_out)
{
    int nbins, unit_base;
    if (fmt_code == KS_FMT_F16) {
        nbins = KS_BINS_F16;
        unit_base = 24;
    } else if (fmt_code == KS_FMT_F32) {
        nbins = KS_BINS_F32;
        unit_base = 149;
    } else if (fmt_code >= KS_FMT_I64) {
        nbins = KS_BINS_INT;
        unit_base = 0;
    } else {
        nbins = KS_BINS;
        unit_base = 1074;
    }
    memset(bins, 0, (size_t)(order * (order + 1) / 2 * nbins) * sizeof(int64_t));
    int first = KS_MAX_SHIFT, last = 0;
    uint32_t digits[8];

    if (fmt_code == KS_FMT_F16) {
        const uint8_t *p = row_ptr;
        for (size_t i = 0; i < count; ++i) {
            uint16_t u16;
            memcpy(&u16, p, 2);
            p += byte_stride;
            uint16_t exp16 = (u16 >> 10) & 0x1fu;
            if (exp16 == 0x1fu) {
                return -1;
            }
            uint64_t m = u16 & 0x3ffu;
            int shift;
            if (exp16) {
                m |= 0x400u;
                shift = (int)exp16 - 1;
            } else {
                if (!m) continue;
                shift = 0;
            }
            int sign = 1 - 2 * (int)(u16 >> 15);
            if (shift < first) first = shift;
            if (shift > last) last = shift;
            digits[0] = (uint32_t)m;
            ks_bin_deposit(bins, digits, 1, shift, sign);
            if (order == 1) continue;
            uint64_t m2 = m * m;
            digits[0] = (uint32_t)m2;
            ks_bin_deposit(bins + nbins, digits, 1, 2 * shift, 1);
            if (order >= 3) {
                uint64_t m3 = m2 * m;
                digits[0] = (uint32_t)m3;
                digits[1] = (uint32_t)(m3 >> 32);
                ks_bin_deposit(bins + 3 * nbins, digits, 2, 3 * shift, sign);
            }
            if (order == 4) {
                uint64_t m4 = m2 * m2;
                digits[0] = (uint32_t)m4;
                digits[1] = (uint32_t)(m4 >> 32);
                ks_bin_deposit(bins + 6 * nbins, digits, 2, 4 * shift, 1);
            }
        }
    } else if (fmt_code == KS_FMT_F32) {
        const uint8_t *p = row_ptr;
        for (size_t i = 0; i < count; ++i) {
            uint32_t u32;
            memcpy(&u32, p, 4);
            p += byte_stride;
            uint32_t exp32 = (u32 >> 23) & 0xffu;
            if (exp32 == 0xffu) {
                return -1;
            }
            uint64_t m = u32 & 0x7fffffu;
            int shift;
            if (exp32) {
                m |= 0x800000u;
                shift = (int)exp32 - 1;
            } else {
                if (!m) continue;
                shift = 0;
            }
            int sign = 1 - 2 * (int)(u32 >> 31);
            if (shift < first) first = shift;
            if (shift > last) last = shift;
            digits[0] = (uint32_t)m;
            ks_bin_deposit(bins, digits, 1, shift, sign);
            if (order == 1) continue;
            uint64_t m2 = m * m;
            digits[0] = (uint32_t)m2;
            digits[1] = (uint32_t)(m2 >> 32);
            ks_bin_deposit(bins + nbins, digits, 2, 2 * shift, 1);
            if (order >= 3) {
                ks_bin_multiply(digits, 2, m);
                ks_bin_deposit(bins + 3 * nbins, digits, 3, 3 * shift, sign);
            }
            if (order == 4) {
                ks_bin_multiply(digits, 3, m);
                ks_bin_deposit(bins + 6 * nbins, digits, 3, 4 * shift, 1);
            }
        }
    } else {
        /* Each word has one consumer. Decode it at its source stride
         * and reuse its digits through the last requested power. */
        for (size_t i = 0; i < count; ++i) {
            uint64_t word, m;
            int sign;
            ks_load_tile64(row_ptr + (ptrdiff_t)i * byte_stride, 0, 1, fmt_code, &word);
            int shift = ks_decode_word64(word, fmt_code, &m, &sign);
            if (shift < 0) return -1;
            if (!m) continue;
            if (shift < first) first = shift;
            if (shift > last) last = shift;
            digits[0] = (uint32_t)m;
            digits[1] = (uint32_t)(m >> 32);
            ks_bin_deposit(bins, digits, 2, shift, sign);
            if (order == 1) continue;
            ks_bin_multiply(digits, 2, m);
            ks_bin_deposit(bins + nbins, digits, 4, 2 * shift, 1);
            if (order >= 3) {
                ks_bin_multiply(digits, 4, m);
                ks_bin_deposit(bins + 3 * nbins, digits, 6, 3 * shift, sign);
            }
            if (order == 4) {
                ks_bin_multiply(digits, 6, m);
                ks_bin_deposit(bins + 6 * nbins, digits, 8, 4 * shift, 1);
            }
        }
    }

    if (first > last) {
        return 0;
    }
    first &= ~31;
    *nbins_out = nbins;
    *unit_out = unit_base - first;
    *first_out = first;
    *last_out = last;
    return 1;
}

/* Classify nonfinite row: sets *warn_invalid = 1 iff infinities produce an
 * invalid result (centered orders >= 2, or order 1 with both +inf and -inf)
 * and no NaN is present. Returns target-format qNaN / +-Inf bit pattern. */
static inline uint64_t ks_nonfinite_bits_c17(const uint8_t *row_ptr,
                                             ptrdiff_t byte_stride, size_t n,
                                             int fmt_code, int order,
                                             int out_bits, int *warn_invalid)
{
    *warn_invalid = 0;
    const uint8_t *p = row_ptr;
    int signs = 0, has_nan = 0;
    uint64_t qnan = (out_bits == 16 ? (uint64_t)0x7e00u
                     : (out_bits == 32 ? (uint64_t)0x7fc00000u
                        : (uint64_t)0x7ff8000000000000ull));
    uint64_t pinf = (out_bits == 16 ? (uint64_t)0x7c00u
                     : (out_bits == 32 ? (uint64_t)0x7f800000u
                        : (uint64_t)0x7ff0000000000000ull));
    uint64_t sbit = (uint64_t)1 << (out_bits - 1);

    if (fmt_code == KS_FMT_F16) {
        for (size_t j = 0; j < n; ++j) {
            uint16_t u16;
            memcpy(&u16, p, 2);
            p += byte_stride;
            uint16_t mag = u16 & 0x7fffu;
            if (mag > 0x7c00u) { has_nan = 1; break; }
            if (mag == 0x7c00u) signs |= 1 << (u16 >> 15);
        }
    } else if (fmt_code == KS_FMT_F32) {
        for (size_t j = 0; j < n; ++j) {
            uint32_t u32;
            memcpy(&u32, p, 4);
            p += byte_stride;
            uint32_t mag = u32 & 0x7fffffffu;
            if (mag > 0x7f800000u) { has_nan = 1; break; }
            if (mag == 0x7f800000u) signs |= 1 << (u32 >> 31);
        }
    } else {
        for (size_t j = 0; j < n; ++j) {
            uint64_t u64;
            memcpy(&u64, p, 8);
            p += byte_stride;
            uint64_t mag = u64 & 0x7fffffffffffffffull;
            if (mag > 0x7ff0000000000000ull) { has_nan = 1; break; }
            if (mag == 0x7ff0000000000000ull) signs |= 1 << (u64 >> 63);
        }
    }
    if (has_nan) {
        return qnan;
    }
    if (order == 1 && signs != 3) {
        return signs == 1 ? pinf : (pinf | sbit);
    }
    *warn_invalid = 1;
    return qnan;
}

/* === 4. Portable C17 128-bit and 320-bit fixed-width arithmetic === */

#if defined(__SIZEOF_INT128__) && !defined(KSTAT_PORTABLE)
typedef unsigned __int128 ks_u128;
static inline ks_u128 ks_u128_make(uint64_t hi, uint64_t lo)
{
    return ((ks_u128)hi << 64) | lo;
}
static inline ks_u128 ks_u128_from64(uint64_t lo) { return (ks_u128)lo; }
static inline ks_u128 ks_u128_from_i64(int64_t v)
{
    return (ks_u128)(__int128)v;
}
static inline uint64_t ks_u128_lo(ks_u128 a) { return (uint64_t)a; }
static inline uint64_t ks_u128_hi(ks_u128 a) { return (uint64_t)(a >> 64); }
static inline int ks_u128_neg_bit(ks_u128 a) { return (int)(a >> 127); }
static inline ks_u128 ks_u128_add(ks_u128 a, ks_u128 b) { return a + b; }
static inline ks_u128 ks_u128_sub(ks_u128 a, ks_u128 b) { return a - b; }
static inline ks_u128 ks_u128_neg(ks_u128 a) { return -a; }
static inline ks_u128 ks_u128_shl(ks_u128 a, int s) { return a << s; }
static inline ks_u128 ks_u128_shr(ks_u128 a, int s) { return a >> s; }
static inline ks_u128 ks_u128_mul64(uint64_t a, uint64_t b)
{
    return (ks_u128)a * b;
}
static inline ks_u128 ks_u128_mul_u64(ks_u128 a, uint64_t b)
{
    return a * b;
}
static inline uint64_t ks_u128_div64(ks_u128 p, uint64_t den, uint64_t *rem)
{
    uint64_t q = (uint64_t)(p / den);
    *rem = (uint64_t)(p - (ks_u128)q * den);
    return q;
}
#else
typedef struct {
    uint64_t lo;
    uint64_t hi;
} ks_u128;

static inline ks_u128 ks_u128_make(uint64_t hi, uint64_t lo)
{
    ks_u128 r = {lo, hi};
    return r;
}
static inline ks_u128 ks_u128_from64(uint64_t lo)
{
    ks_u128 r = {lo, 0};
    return r;
}
static inline ks_u128 ks_u128_from_i64(int64_t v)
{
    ks_u128 r = {(uint64_t)v, v < 0 ? ~0ull : 0ull};
    return r;
}
static inline uint64_t ks_u128_lo(ks_u128 a) { return a.lo; }
static inline uint64_t ks_u128_hi(ks_u128 a) { return a.hi; }
static inline int ks_u128_neg_bit(ks_u128 a) { return (int)(a.hi >> 63); }
static inline ks_u128 ks_u128_add(ks_u128 a, ks_u128 b)
{
    uint64_t lo = a.lo + b.lo;
    ks_u128 r = {lo, a.hi + b.hi + (lo < a.lo)};
    return r;
}
static inline ks_u128 ks_u128_sub(ks_u128 a, ks_u128 b)
{
    ks_u128 r = {a.lo - b.lo, a.hi - b.hi - (a.lo < b.lo)};
    return r;
}
static inline ks_u128 ks_u128_neg(ks_u128 a)
{
    return ks_u128_sub(ks_u128_from64(0), a);
}
static inline ks_u128 ks_u128_shl(ks_u128 a, int s)
{
    if (s == 0) return a;
    if (s >= 64) return ks_u128_make(a.lo << (s - 64), 0);
    return ks_u128_make((a.hi << s) | (a.lo >> (64 - s)), a.lo << s);
}
static inline ks_u128 ks_u128_shr(ks_u128 a, int s)
{
    if (s == 0) return a;
    if (s >= 64) return ks_u128_from64(a.hi >> (s - 64));
    return ks_u128_make(a.hi >> s, (a.lo >> s) | (a.hi << (64 - s)));
}
static inline ks_u128 ks_u128_mul64(uint64_t a, uint64_t b)
{
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    uint64_t lo = (p00 & 0xffffffffull) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return ks_u128_make(hi, lo);
}
static inline ks_u128 ks_u128_mul_u64(ks_u128 a, uint64_t b)
{
    ks_u128 p = ks_u128_mul64(a.lo, b);
    p.hi += a.hi * b;
    return p;
}
/* Precondition: p.hi < den (guaranteed by ks_round since p < den * 2**56). */
static inline uint64_t ks_u128_div64(ks_u128 p, uint64_t den, uint64_t *rem)
{
    uint64_t r = p.hi, lo = p.lo, q = 0;
    for (int i = 0; i < 64; ++i) {
        uint64_t top = r >> 63;
        r = (r << 1) | (lo >> 63);
        lo <<= 1;
        q <<= 1;
        if (top || r >= den) {
            r -= den;
            q |= 1;
        }
    }
    *rem = r;
    return q;
}
#endif

typedef struct { uint64_t x[5]; } ks_int;

static inline void ks_addmul(ks_int *r, const ks_int *a, int len,
                             uint64_t b, int offset)
{
    ks_u128 carry = ks_u128_from64(0);
    for (int i = 0; i < len; ++i) {
        ks_u128 prod = ks_u128_mul64(a->x[i], b);
        ks_u128 sum = ks_u128_add(ks_u128_add(carry, prod),
                                  ks_u128_from64(r->x[i + offset]));
        r->x[i + offset] = ks_u128_lo(sum);
        carry = ks_u128_from64(ks_u128_hi(sum));
    }
    for (int i = len + offset; i < 5 && ks_u128_lo(carry); ++i) {
        ks_u128 sum = ks_u128_add(carry, ks_u128_from64(r->x[i]));
        r->x[i] = ks_u128_lo(sum);
        carry = ks_u128_from64(ks_u128_hi(sum));
    }
}

static inline ks_int ks_times_word(ks_int a, uint64_t b, int len)
{
    ks_int r = {{0}};
    /* The low product writes a fresh result. No previous digits or
     * second carry chain need to be merged into it. */
    uint64_t carry = 0;
    for (int i = 0; i < len; ++i) {
        ks_u128 p = ks_u128_mul64(a.x[i], b);
        p = ks_u128_add(p, ks_u128_from64(carry));
        r.x[i] = ks_u128_lo(p);
        carry = ks_u128_hi(p);
    }
    if (len < 5) r.x[len] = carry;
    return r;
}

static inline ks_int ks_mul(ks_int a, ks_u128 b, int len)
{
    ks_int r = ks_times_word(a, ks_u128_lo(b), len);
    uint64_t bhi = ks_u128_hi(b);
    if (bhi) {
        ks_addmul(&r, &a, len == 5 ? 4 : len, bhi, 1);
    }
    return r;
}

static inline ks_int ks_difference(ks_int a, ks_int b)
{
    uint64_t borrow = 0;
    for (int i = 0; i < 5; ++i) {
        uint64_t ai = a.x[i], bi = b.x[i];
        uint64_t d1 = ai - bi, b1 = ai < bi;
        uint64_t d2 = d1 - borrow, b2 = d1 < borrow;
        a.x[i] = d2;
        borrow = b1 | b2;
    }
    return a;
}

static inline ks_int ks_extend(ks_u128 value)
{
    uint64_t ext = -(uint64_t)ks_u128_neg_bit(value);
    ks_int a = {{ks_u128_lo(value), ks_u128_hi(value), ext, ext, ext}};
    return a;
}

/* Encode the requested binary format directly from the retained quotient,
 * remainder and discarded numerator. The binary64 caller uses the same
 * operation; no intermediate binary64 value is needed for a narrower one. */
static inline uint64_t ks_finish_bits(ks_u128 p, uint64_t tail, uint64_t den,
                                      int dbits, int scale, int neg, int out_bits)
{
    int precision = out_bits == 16 ? 11 : (out_bits == 32 ? 24 : 53);
    int emin = out_bits == 16 ? -14 : (out_bits == 32 ? -126 : -1022);
    int emax = out_bits == 16 ? 15 : (out_bits == 32 ? 127 : 1023);
    uint64_t rem = 0, q;
    if (dbits <= 10 && ks_u128_hi(p) == 0) {
        uint64_t plo = ks_u128_lo(p);
        q = plo / den;
        rem = plo - q * den;
    } else {
        q = ks_u128_div64(p, den, &rem);
    }
    int guard = 1 + (int)(q >> 54);
    int exponent = guard + 52 + scale;
    uint64_t sign = (uint64_t)neg << (out_bits - 1);
    if (exponent < emin - precision || exponent > emax) {
        return sign | (exponent > emax
                       ? ((uint64_t)(2 * emax + 1) << (precision - 1)) : 0);
    }
    guard += 53 - precision;
    if (exponent < emin) {
        guard += emin - exponent;
        exponent = emin;
    }
    uint64_t half = (q >> (guard - 1)) & 1;
    uint64_t sticky = tail | rem | (q & ((UINT64_C(1) << (guard - 1)) - 1));
    q >>= guard;
    q += half && (sticky || (q & 1));
    /* A carry can produce the first normal or infinity. Exact zero
     * returned earlier. A nonzero value rounding to zero keeps its sign. */
    return sign | (((uint64_t)(exponent + emax - 1) << (precision - 1)) + q);
}

static inline int ks_finish(ks_u128 p, uint64_t tail, uint64_t den,
                            int dbits, int scale, int neg, double *out)
{
    *out = ks_real(ks_finish_bits(p, tail, den, dbits, scale, neg, 64));
    return 1;
}

static inline uint64_t ks_round_bits(ks_int a, uint64_t den, int dbits,
                                     int scale, int out_bits)
{
    int neg = (int)(a.x[4] >> 63);
    if (neg) {
        ks_int zero = {{0}};
        a = ks_difference(zero, a);
    }
    int top = 4;
    while (top >= 0 && !a.x[top]) --top;
    if (top < 0) {
        return 0;
    }
    int bits = 64 * top + 64 - ks_clz64(a.x[top]);
    int cut = bits - dbits - 54;
    uint64_t tail = 0;
    ks_u128 p;
    if (cut <= 0) {
        p = ks_u128_shl(ks_u128_make(a.x[1], a.x[0]), -cut);
    } else {
        int j = cut / 64, s = cut % 64;
        uint64_t p_lo = a.x[j], p_hi = j < 4 ? a.x[j + 1] : 0;
        p = ks_u128_shr(ks_u128_make(p_hi, p_lo), s);
        if (j < 3 && s) {
            p = ks_u128_add(p, ks_u128_shl(ks_u128_from64(a.x[j + 2]), 128 - s));
        }
        tail = s ? (a.x[j] & (((uint64_t)1 << s) - 1)) : 0;
        for (int i = 0; i < j; ++i) tail |= a.x[i];
    }
    return ks_finish_bits(p, tail, den, dbits, scale + cut, neg, out_bits);
}

static inline int ks_round(ks_int a, uint64_t den, int dbits, int scale,
                           double *out)
{
    *out = ks_real(ks_round_bits(a, den, dbits, scale, 64));
    return 1;
}

/* Return a target word only when the whole enclosure selects it. */
static inline int ks_target_interval(ks_int lower, ks_int upper, uint64_t den,
                                     int dbits, int scale, int bits,
                                     uint64_t *target)
{
    uint64_t lo = ks_round_bits(lower, den, dbits, scale, bits);
    uint64_t hi = ks_round_bits(upper, den, dbits, scale, bits);
    if (lo != hi) return 0;
    *target = lo;
    return 2;
}

static inline int ks_mean_round_u128(ks_u128 sum, uint64_t den, int dbits,
                                     int scale, double *out)
{
    int neg = ks_u128_neg_bit(sum);
    ks_u128 a = neg ? ks_u128_neg(sum) : sum;
    uint64_t ahi = ks_u128_hi(a), alo = ks_u128_lo(a);
    if (!ahi && !alo) {
        *out = 0.0;
        return 1;
    }
    int bits = ahi ? (128 - ks_clz64(ahi)) : (64 - ks_clz64(alo));
#if defined(__SIZEOF_INT128__) && !defined(KSTAT_PORTABLE)
    /* A power-of-two denominator changes only the scale. Keep one
     * rounding bit and whether any lower bit is set. */
    if (!(den & (den - 1))) {
        ks_u128 aligned = a << (128 - bits);
        int e = scale + bits - dbits;
        if (e >= -1022 && e <= 1023) {
            /* Remove the leading one before adding a half step less
             * one, plus the retained parity. The resulting carry
             * belongs to the exponent, even at the last finite bin. */
            ks_u128 fraction = aligned ^ ((ks_u128)1 << 127);
            fraction += (((ks_u128)1 << 74) - 1) + ((aligned >> 75) & 1);
            uint64_t head = ((uint64_t)neg << 63) | ((uint64_t)(e+1023) << 52);
            *out = ks_real(head + (uint64_t)(fraction >> 75));
            return 1;
        }
        return ks_finish(aligned >> 74, (aligned << 54) != 0, 1, 1,
                         scale + bits - 54 - (dbits - 1), neg, out);
    }
#endif
    int cut = bits - dbits - 54;
    uint64_t tail = 0;
    ks_u128 p;
    if (cut <= 0) {
        p = ks_u128_shl(a, -cut);
    } else {
        if (cut < 64) {
            tail = alo & (((uint64_t)1 << cut) - 1);
        } else {
            tail = alo | (ahi & (((uint64_t)1 << (cut - 64)) - 1));
        }
        p = ks_u128_shr(a, cut);
    }
    return ks_finish(p, tail, den, dbits, scale + cut, neg, out);
}

static inline uint64_t ks_mean_narrow_bits(ks_u128 sum, uint64_t den, int dbits,
                                            int scale, int out_bits)
{
#if defined(__SIZEOF_INT128__) && !defined(KSTAT_PORTABLE)
    if (!(den & (den - 1))) {
        int neg = ks_u128_neg_bit(sum);
        ks_u128 magnitude = neg ? ks_u128_neg(sum) : sum;
        uint64_t hi = ks_u128_hi(magnitude), lo = ks_u128_lo(magnitude);
        if (!hi && !lo) return 0;
        int bits = hi ? 128 - ks_clz64(hi) : 64 - ks_clz64(lo);
        int precision = out_bits == 16 ? 11 : 24;
        int emin = out_bits == 16 ? -14 : -126;
        int emax = out_bits == 16 ? 15 : 127;
        int e = scale + bits - dbits;
        if (e >= emin && e <= emax) {
            ks_u128 aligned = magnitude << (128 - bits);
            ks_u128 fraction = aligned ^ ((ks_u128)1 << 127);
            fraction += (((ks_u128)1 << (127 - precision)) - 1)
                        + ((aligned >> (128 - precision)) & 1);
            uint64_t head = ((uint64_t)neg << (out_bits - 1))
                            | ((uint64_t)(e + emax) << (precision - 1));
            return head + (uint64_t)(fraction >> (128 - precision));
        }
    }
#endif
    return ks_round_bits(ks_extend(sum), den, dbits, scale, out_bits);
}

static inline ks_u128 ks_join(uint64_t hi, uint64_t lo)
{
    ks_u128 h = ks_u128_from_i64((int64_t)hi);
    ks_u128 l = ks_u128_from_i64((int64_t)lo);
    return ks_u128_add(ks_u128_shl(h, 43), l);
}

static inline double ks_offset(int e)
{
    return ks_real(((uint64_t)(e + 1023) << 52) | ((uint64_t)1 << 51));
}

/* === 5. Portable Dekker / FMA exact TwoProd helpers & certified C17 path === */

/* Inline branchless exact product / square without software libm fma() calls
 * on baseline x86-64 wheels or MSVC. Overflow-free for |x|, |y| < 2**995
 * (all callers enforce |e| <= 470). */
static inline void ks_twoprod_sq(double x, double *sq_out, double *err_out)
{
#ifdef KS_USE_HW_FMA
    double sq = x * x;
    *sq_out = sq;
    *err_out = fma(x, x, -sq);
#else
    double c = 134217729.0 * x;
    double xh = c - (c - x);
    double xl = x - xh;
    double sq = x * x;
    *sq_out = sq;
    *err_out = ((xh * xh - sq) + 2.0 * xh * xl) + xl * xl;
#endif
}

static inline void ks_twoprod(double x, double y, double *p_out, double *err_out)
{
#ifdef KS_USE_HW_FMA
    double p = x * y;
    *p_out = p;
    *err_out = fma(x, y, -p);
#else
    double cx = 134217729.0 * x, xh = cx - (cx - x), xl = x - xh;
    double cy = 134217729.0 * y, yh = cy - (cy - y), yl = y - yh;
    double p = x * y;
    *p_out = p;
    *err_out = (((xh * yh - p) + xh * yl) + xl * yh) + xl * yl;
#endif
}

static inline void ks_add_sq_fields(double x, double p, double q, double pq,
                                    uint64_t *c_acc, uint64_t *d_acc)
{
#ifdef KS_USE_HW_FMA
    (void)q;
    double first = fma(x, x, p);
    *c_acc += ks_bits(first);
    *d_acc += ks_bits(fma(x, x, pq - first));
#else
    (void)pq;
    double sq, err;
    ks_twoprod_sq(x, &sq, &err);
    double first = p + sq;
    double rem = ((p - first) + sq) + err;
    *c_acc += ks_bits(first);
    *d_acc += ks_bits(q + rem);
#endif
}

static inline uint64_t ks_decode_fword(const uint8_t *p, int fmt_code)
{
    if (fmt_code == KS_FMT_F64) {
        uint64_t u;
        memcpy(&u, p, 8);
        return u;
    }
    if (fmt_code == KS_FMT_F32) {
        uint32_t u;
        memcpy(&u, p, 4);
        return ks_f32_to_f64_bits(u);
    }
    uint16_t u;
    memcpy(&u, p, 2);
    return ks_f16_to_f64_bits(u);
}

/* Given verified finite bounds [xmin, xmax], compute a Sterbenz-exact
 * shift c if it reduces magnitude by at least 4x. */
static inline int ks_sterbenz_from_bounds(double xmin, double xmax,
                                          double *shift, int *shifted_e)
{
    if (!(xmax > xmin)) {
        return 0;
    }
    if ((xmin > 0.0 && xmax > 0.0) || (xmin < 0.0 && xmax < 0.0)) {
        double c = 0.5 * xmin + 0.5 * xmax;
        if (!isfinite(c)) return 0;
        int cexp = (int)((ks_bits(c) >> 52) & 2047);
        if (cexp <= 1 || cexp >= 2046) return 0;
        int ok = xmin > 0.0 ? (0.5 * c <= xmin && xmax <= 2.0 * c)
                            : (2.0 * c <= xmin && xmax <= 0.5 * c);
        if (!ok) return 0;
        double d0 = fabs(xmin - c), d1 = fabs(xmax - c);
        double span = d0 > d1 ? d0 : d1;
        if (!(span > 0.0) || span >= 0.25 * fabs(c)) return 0;
        *shift = c;
        *shifted_e = (int)((ks_bits(span) >> 52) & 2047) - 1023 + 1;
        return 1;
    }
    return 0;
}

/* Propose a Sterbenz shift from up to 64 strided float64 positions when they
 * cluster tightly around a nonzero mean (span < 0.125*|c|). Every element is
 * validated against exact Sterbenz bounds inside ks_fields_var_shifted_c17. */
static inline int ks_sample_sterbenz_strided(const uint8_t *row_ptr,
                                             ptrdiff_t byte_stride, int n,
                                             double *shift, int *shifted_e)
{
    uint64_t w0;
    memcpy(&w0, row_ptr, 8);
    if (((w0 >> 52) & 2047) == 2047) return 0;
    double smin = ks_real(w0), smax = smin;
    if (smin == 0.0) return 0;
    int step = n > 64 ? (n >> 6) : 1;
    for (int idx = step; idx < n - 1; idx += step) {
        uint64_t w;
        memcpy(&w, row_ptr + (ptrdiff_t)idx * byte_stride, 8);
        if (((w >> 52) & 2047) == 2047) return 0;
        double x = ks_real(w);
        if (x < smin) smin = x;
        if (x > smax) smax = x;
        if (smin <= 0.0 && smax >= 0.0) return 0;
    }
    uint64_t wl;
    memcpy(&wl, row_ptr + (ptrdiff_t)(n - 1) * byte_stride, 8);
    if (((wl >> 52) & 2047) == 2047) return 0;
    double xl = ks_real(wl);
    if (xl < smin) smin = xl;
    if (xl > smax) smax = xl;
    if (!(smax > smin)) return 0;
    if ((smin > 0.0 && smax > 0.0) || (smin < 0.0 && smax < 0.0)) {
        double c = 0.5 * smin + 0.5 * smax;
        if (!isfinite(c)) return 0;
        int cexp = (int)((ks_bits(c) >> 52) & 2047);
        if (cexp <= 1 || cexp >= 2046) return 0;
        double d0 = fabs(smin - c), d1 = fabs(smax - c);
        double span = d0 > d1 ? d0 : d1;
        if (!(span > 0.0) || span >= 0.125 * fabs(c)) return 0;
        int es = (int)((ks_bits(span) >> 52) & 2047) - 1023 + 3;
        if (es < -470 || es > 470) return 0;
        *shift = c;
        *shifted_e = es;
        return 1;
    }
    return 0;
}

static inline int ks_fields_var_shifted_c17(const uint8_t *row_ptr,
                                            ptrdiff_t byte_stride, int n,
                                            double shift, int e, uint64_t den,
                                            int dbits, int prior_fp, double *out)
{
    if (e < -470 || e > 470 || !isfinite(shift) || shift == 0.0) return 0;
    int shift_exp = (int)((ks_bits(shift) >> 52) & 2047);
    if (shift_exp <= 1 || shift_exp >= 2046) return 0;
    const double hi_lim = ks_real((uint64_t)(e + 1023 + 1) << 52);
    const double half_s = 0.5 * fabs(shift);
    const double guard_lim = half_s < hi_lim ? half_s : hi_lim;
    const double lo_lim = ks_real((uint64_t)(e + 1023 - 31) << 52);
    const double h = ks_offset(e + 11), l = ks_offset(e - 32), hl = h + l;
    const double p = ks_offset(2 * e + 12), q = ks_offset(2 * e - 31), pq = p + q;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    int tails = 0;
    const int contig = (byte_stride == 8 && (((uintptr_t)row_ptr & 7u) == 0));
    for (int start = 0; start < n; start += 4096) {
        int len = n - start < 4096 ? n - start : 4096;
        int bad = 0;
        if (contig) {
            const double *xp = (const double *)(row_ptr + (ptrdiff_t)start * 8);
            for (int i = 0; i < len; ++i) {
                double x = xp[i] - shift;
                double ax = fabs(x);
                bad |= !(ax < guard_lim);
                tails += (ax > 0.0) & (ax < lo_lim);
                double hi = h + x;
                a += ks_bits(hi);
                b += ks_bits((hl - hi) + x);
                ks_add_sq_fields(x, p, q, pq, &c, &d);
            }
        } else {
            const uint8_t *cur = row_ptr + (ptrdiff_t)start * byte_stride;
            for (int i = 0; i < len; ++i) {
                uint64_t u;
                memcpy(&u, cur, 8);
                cur += byte_stride;
                double x = ks_real(u) - shift;
                double ax = fabs(x);
                bad |= !(ax < guard_lim);
                tails += (ax > 0.0) & (ax < lo_lim);
                double hi = h + x;
                a += ks_bits(hi);
                b += ks_bits((hl - hi) + x);
                ks_add_sq_fields(x, p, q, pq, &c, &d);
            }
        }
        if (bad) {
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
    }
    ks_u128 sum = ks_join(a - (uint64_t)n * ks_bits(h),
                          b - (uint64_t)n * ks_bits(l));
    ks_u128 sq = ks_join(c - (uint64_t)n * ks_bits(p),
                         d - (uint64_t)n * ks_bits(q));
    ks_int squares = {{0, ks_u128_lo(ks_u128_shl(sq, 21)),
                       ks_u128_lo(ks_u128_shr(sq, 43)), 0, 0}};
    ks_u128 mag = ks_u128_neg_bit(sum) ? ks_u128_neg(sum) : sum;
    ks_int center = ks_difference(ks_mul(squares, ks_u128_from64((uint64_t)n), 3),
                                  ks_mul(ks_extend(mag), mag, 2));
#ifdef KS_USE_HW_FMA
    ks_u128 err = ks_u128_shl(ks_u128_from64((uint64_t)n * (uint64_t)n), 84);
#else
    ks_u128 err = ks_u128_shl(ks_u128_from64((uint64_t)n * (uint64_t)n), 85);
#endif
    err = ks_u128_add(err, ks_u128_add(
        ks_u128_mul_u64(mag, (uint64_t)tails),
        ks_u128_from64(((uint64_t)tails * (uint64_t)tails + 3) / 4)));
    ks_int bound = {{ks_u128_lo(err), ks_u128_hi(err), 0, 0, 0}};
    ks_int lower = ks_difference(center, bound);
    if (!(lower.x[4] >> 63)) {
        ks_int upper = center;
        ks_addmul(&upper, &bound, 2, 1, 0);
        double other;
        if (ks_round(lower, den, dbits, 2 * (e - 84), out)
                && ks_round(upper, den, dbits, 2 * (e - 84), &other)
                && ks_bits(*out) == ks_bits(other)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
    }
    ks_restore_speculative_fp(prior_fp);
    return 0;
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__) \
        && !defined(KSTAT_PORTABLE) && !defined(__FAST_MATH__)
#include <arm_neon.h>
#define KS_PACKED_GUARD 1
/* base and limit are exponent boundaries. The same loads that build
 * the sum fields also retain a nonzero lower-tail count and the largest
 * magnitude's high bits. Neither requires a second read of a block. */
static inline int ks_mean_guard8(const uint64_t *buf, int len, uint64_t base,
                                 double h, double hl, uint64_t *a, uint64_t *b,
                                 uint64_t *peak, int *tails)
{
    uint64x2_t hi[4] = {0}, lo[4] = {0};
    uint16x8_t maxima = vdupq_n_u16(0);
    uint32x4_t lows = vdupq_n_u32(0);
    uint16x8_t origin = vdupq_n_u16((uint16_t)(base >> 48));
    int i = 0;
    for (; i + 8 <= len; i += 8) {
        uint32x4_t words[4];
        for (int j = 0; j < 4; ++j) {
            uint64x2_t u = vld1q_u64(buf + i + 2*j);
            uint64x2_t magnitude = vandq_u64(u, vdupq_n_u64(UINT64_MAX >> 1));
            uint64x2_t zero = vceqq_u64(magnitude, vdupq_n_u64(0));
            words[j] = vreinterpretq_u32_u64(vbslq_u64(zero, vdupq_n_u64(base), u));
            float64x2_t x = vreinterpretq_f64_u64(u);
            float64x2_t y = vaddq_f64(x, vdupq_n_f64(h));
            float64x2_t z = vsubq_f64(vdupq_n_f64(hl), y);
            hi[j] = vaddq_u64(hi[j], vreinterpretq_u64_f64(y));
            lo[j] = vaddq_u64(lo[j], vreinterpretq_u64_f64(vaddq_f64(z, x)));
        }
        uint32x4_t left = vuzp2q_u32(words[0], words[1]);
        uint32x4_t right = vuzp2q_u32(words[2], words[3]);
        uint16x8_t top = vuzp2q_u16(vreinterpretq_u16_u32(left),
                                     vreinterpretq_u16_u32(right));
        uint16x8_t magnitude = vandq_u16(top, vdupq_n_u16(0x7fff));
        maxima = vmaxq_u16(maxima, magnitude);
        lows = vpadalq_u16(lows, vshrq_n_u16(vcgtq_u16(origin, magnitude), 15));
    }
    for (int j = 1; j < 4; ++j) {
        hi[0] = vaddq_u64(hi[0], hi[j]);
        lo[0] = vaddq_u64(lo[0], lo[j]);
    }
    *a += vaddvq_u64(hi[0]);
    *b += vaddvq_u64(lo[0]);
    *peak = (uint64_t)vmaxvq_u16(maxima) << 48;
    *tails = (int)vaddvq_u32(lows);
    return i;
}
#endif

/* Portable C17 certified order-1/2 path across float64, float32, and float16
 * for all n >= order (n < 2**21), arbitrary positive byte_stride, and O(1)
 * stack scratch. Includes pure-C17 Sterbenz shift for order-2 float64 and a
 * pure-C17 single-field exact float32 mean loop (auto-vectorized on GCC,
 * Clang, and MSVC without SIMD intrinsics). */
static inline int ks_fields_c17_result(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                       int n, int fmt_code, int order, uint64_t den,
                                       int dbits, double *out, uint64_t *target)
{
#if defined(__FAST_MATH__)
    (void)row_ptr; (void)byte_stride; (void)n; (void)fmt_code;
    (void)order; (void)den; (void)dbits; (void)out; (void)target;
    return 0;
#else
    if (n < order || n >= (1 << 21) || (order != 1 && order != 2)
            || fmt_code > KS_FMT_F16 || fegetround() != FE_TONEAREST) {
        return 0;
    }
    int prior_fp = ks_enter_speculative_fp();

    /* Fast Sterbenz-shifted float64 order-2 check (handles #27022 1e6 + N(0,1)). */
    if (fmt_code == KS_FMT_F64 && order == 2 && n >= 4) {
        double shift = 0.0;
        int es = 0;
        if (ks_sample_sterbenz_strided(row_ptr, byte_stride, n, &shift, &es)
                && ks_fields_var_shifted_c17(row_ptr, byte_stride, n, shift,
                                             es, den, dbits, prior_fp, out)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
        ks_restore_speculative_fp(prior_fp);
    }

    uint64_t peak = 0;
    int exact_peak = 0;
    if (n <= 64) {
        exact_peak = 1;
        for (int i = 0; i < n; ++i) {
            uint64_t w = ks_decode_fword(row_ptr + (ptrdiff_t)i * byte_stride,
                                         fmt_code) << 1;
            if (w > peak) peak = w;
        }
        if (!peak) {
            *out = 0.0;
            return 1;
        }
    } else {
        /* Follow record increases at expanding source positions.
         * A return proposes a scale; the field pass still admits every
         * observation and corrects a missed upper exponent. */
        for (size_t i = 0; i < (size_t)n;) {
            uint64_t w = ks_decode_fword(
                row_ptr + (ptrdiff_t)i * byte_stride, fmt_code) << 1;
            if (w) {
                if (peak && w <= peak) break;
                peak = w;
            }
            if (i >= ((size_t)n - 1) / 2) break;
            i = 2*i + 1;
        }
        if (!peak) {
            /* A sample of zeros does not establish an all-zero row.
             * The first nonzero is enough to propose a scale; the
             * field pass will detect and correct a larger exponent. */
            for (int i = 0; i < n; ++i) {
                uint64_t w = ks_decode_fword(
                    row_ptr + (ptrdiff_t)i * byte_stride, fmt_code) << 1;
                if (w) { peak = w; break; }
            }
            if (!peak) {
                *out = 0.0;
                return 1;
            }
        }
    }

    int e = (int)(peak >> 53) - 1023 + (exact_peak ? 1 : 4);
    if ((e < -470 || e > 470) && !exact_peak) {
        exact_peak = 1;
        peak = 0;
        for (int i = 0; i < n; ++i) {
            uint64_t w = ks_decode_fword(row_ptr + (ptrdiff_t)i * byte_stride,
                                         fmt_code) << 1;
            if (w > peak) peak = w;
        }
        if (!peak) {
            *out = 0.0;
            return 1;
        }
        e = (int)(peak >> 53) - 1023 + 1;
    }

    /* Pure-C17 single-field exact binary32 mean (0 B heap, auto-vectorized):
     * With H = 1.5 * 2^(e + 2) (ulp = 2^(e - 50)), every normal float32 in
     * [2^(e-27), 2^e) (27 octaves, >= 2^-125) and +-0.0f adds to H with ZERO
     * rounding error. Any out-of-band element falls through cleanly. */
    if (fmt_code == KS_FMT_F32 && byte_stride == 4
            && (((uintptr_t)row_ptr & 3u) == 0) && order == 1 && e >= -98 && e <= 128) {
        const uint32_t *s32 = (const uint32_t *)row_ptr;
        const double H = ks_offset(e + 2);
        const uint64_t H_bits = ks_bits(H);
        const uint32_t lo_exp = (uint32_t)(e - 27 + 127);
        const uint32_t hi_exp = (uint32_t)(e + 127);
        const uint32_t span_exp = hi_exp - lo_exp;
        ks_u128 total_sum = ks_u128_from64(0);
        int ok_direct = 1;
        for (int start = 0; start < n; start += 4096) {
            int len = n - start < 4096 ? n - start : 4096;
            const uint32_t *su = s32 + start;
            uint32_t bad_f32 = 0;
            uint64_t chunk_acc = 0;
            for (int i = 0; i < len; ++i) {
                uint32_t u = su[i];
                uint32_t mag = u & 0x7fffffffu;
                uint32_t ex_m = (mag >> 23) - lo_exp;
                bad_f32 |= (mag != 0u) & (ex_m >= span_exp);
                float fv; memcpy(&fv, &u, sizeof(fv));
                double y = H + (double)fv;
                chunk_acc += ks_bits(y);
            }
            if (bad_f32) {
                ok_direct = 0;
                ks_restore_speculative_fp(prior_fp);
                break;
            }
            int64_t chunk_s = (int64_t)(chunk_acc - (uint64_t)len * H_bits);
            total_sum = ks_u128_add(total_sum, ks_u128_from_i64(chunk_s));
        }
        if (ok_direct) {
            if (target) {
                *target = ks_mean_narrow_bits(total_sum, den, dbits, e - 50, 32);
                ks_restore_speculative_fp(prior_fp);
                return 2;
            }
            if (ks_mean_round_u128(total_sum, den, dbits, e - 50, out)) {
                ks_restore_speculative_fp(prior_fp);
                return 1;
            }
        }
        ks_restore_speculative_fp(prior_fp);
    }

retry_c17:
    if (e < -470 || e > 470) {
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    const uint64_t base = (uint64_t)(e + 1023 - 31) << 52;
    const uint64_t limit = base + ((uint64_t)32 << 52);
    const double h = ks_offset(e + 11), l = ks_offset(e - 32), hl = h + l;
    const double p = ks_offset(2 * e + 12), q = ks_offset(2 * e - 31), pq = p + q;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    int tails = 0;
    const int contig_f64 = (fmt_code == KS_FMT_F64 && byte_stride == 8 && (((uintptr_t)row_ptr & 7u) == 0));
    /* Contiguous binary64 uses the source directly. Batching other
     * conversions lets the field, exception and square loops share them. */
    uint64_t tile[KS_WIDEN];
    int block = contig_f64 ? 4096 : KS_WIDEN;
#ifdef KS_PACKED_GUARD
    if (contig_f64 && order == 1) block = n;
#endif
    for (int start = 0; start < n; start += block) {
        int len = n - start < block ? n - start : block;
        const uint64_t *buf;
        if (contig_f64) {
            buf = (const uint64_t *)(row_ptr + (ptrdiff_t)start * 8);
        } else {
            ks_load_tile64(row_ptr + (ptrdiff_t)start * byte_stride,
                           byte_stride, (size_t)len, fmt_code, tile);
            buf = tile;
        }
        uint64_t bad = 0;
        uint64_t direct_peak = 0;
        int direct_tails = 0;
        int first = 0;
#ifdef KS_PACKED_GUARD
        if (contig_f64 && order == 1) {
            first = ks_mean_guard8(buf, len, base, h, hl, &a, &b,
                                   &direct_peak, &direct_tails);
        }
#endif
        for (int i = first; i < len; ++i) {
            uint64_t w = buf[i];
            if (first) {
                uint64_t aw = w & (UINT64_MAX >> 1);
                if (aw > direct_peak) direct_peak = aw;
                direct_tails += (aw != 0) & (aw < base);
            } else {
                bad |= (w << 1) ? w - base : 0;
            }
            double x = ks_real(w);
            double hi = h + x;
            a += ks_bits(hi);
            b += ks_bits((hl - hi) + x);
        }
        if (first ? (direct_tails || direct_peak >= limit)
                  : (bad & ((uint64_t)0x7e0 << 52))) {
            uint64_t block_peak = direct_peak;
            if (first) {
                tails += direct_tails;
            } else {
                for (int i = 0; i < len; ++i) {
                    uint64_t aw = buf[i] & (UINT64_MAX >> 1);
                    if (aw > block_peak) block_peak = aw;
                    tails += (aw != 0) & (aw < base);
                }
            }
            if (block_peak >= limit) {
                if (!exact_peak) {
                    /* All earlier blocks were below limit. Only the
                     * unvisited suffix can exceed this block's peak. */
                    exact_peak = 1;
                    peak = block_peak << 1;
                    for (int i = start + len; i < n; ++i) {
                        uint64_t w = ks_decode_fword(
                            row_ptr + (ptrdiff_t)i * byte_stride, fmt_code) << 1;
                        if (w > peak) peak = w;
                    }
                    e = (int)(peak >> 53) - 1023 + 1;
                    ks_restore_speculative_fp(prior_fp);
                    goto retry_c17;
                }
                ks_restore_speculative_fp(prior_fp);
                return 0;
            }
        }
        if (order == 2) {
            for (int i = 0; i < len; ++i) {
                double x = ks_real(buf[i]);
                ks_add_sq_fields(x, p, q, pq, &c, &d);
            }
        }
    }
    ks_u128 sum = ks_join(a - (uint64_t)n * ks_bits(h),
                          b - (uint64_t)n * ks_bits(l));
    if (order == 1) {
        if (tails) {
            ks_u128 two_sum = ks_u128_shl(sum, 1);
            ks_u128 t128 = ks_u128_from64((uint64_t)tails);
            if (target) {
                int bits = fmt_code == KS_FMT_F16 ? 16 : 32;
                int result = ks_target_interval(ks_extend(ks_u128_sub(two_sum, t128)),
                                                ks_extend(ks_u128_add(two_sum, t128)),
                                                den, dbits, e - 85, bits, target);
                ks_restore_speculative_fp(prior_fp);
                return result;
            }
            double other;
            if (ks_round(ks_extend(ks_u128_sub(two_sum, t128)),
                         den, dbits, e - 85, out)
                    && ks_round(ks_extend(ks_u128_add(two_sum, t128)),
                                den, dbits, e - 85, &other)
                    && ks_bits(*out) == ks_bits(other)) {
                ks_restore_speculative_fp(prior_fp);
                return 1;
            }
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
        if (target) {
            *target = ks_mean_narrow_bits(sum, den, dbits, e - 84,
                                          fmt_code == KS_FMT_F16 ? 16 : 32);
            ks_restore_speculative_fp(prior_fp);
            return 2;
        }
        if (ks_round(ks_extend(sum), den, dbits, e - 84, out)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    ks_u128 sq = ks_join(c - (uint64_t)n * ks_bits(p),
                         d - (uint64_t)n * ks_bits(q));
    ks_int squares = {{0, ks_u128_lo(ks_u128_shl(sq, 21)),
                       ks_u128_lo(ks_u128_shr(sq, 43)), 0, 0}};
    ks_u128 mag = ks_u128_neg_bit(sum) ? ks_u128_neg(sum) : sum;
    ks_int center = ks_difference(ks_mul(squares, ks_u128_from64((uint64_t)n), 3),
                                  ks_mul(ks_extend(mag), mag, 2));
#ifdef KS_USE_HW_FMA
    ks_u128 err = ks_u128_shl(ks_u128_from64((uint64_t)n * (uint64_t)n), 84);
#else
    ks_u128 err = ks_u128_shl(ks_u128_from64((uint64_t)n * (uint64_t)n), 85);
#endif
    err = ks_u128_add(err, ks_u128_add(
        ks_u128_mul_u64(mag, (uint64_t)tails),
        ks_u128_from64(((uint64_t)tails * (uint64_t)tails + 3) / 4)));
    ks_int bound = {{ks_u128_lo(err), ks_u128_hi(err), 0, 0, 0}};
    ks_int lower = ks_difference(center, bound);
    if (!(lower.x[4] >> 63)) {
        ks_int upper = center;
        ks_addmul(&upper, &bound, 2, 1, 0);
        if (target) {
            int bits = fmt_code == KS_FMT_F16 ? 16 : 32;
            int result = ks_target_interval(lower, upper, den, dbits,
                                            2 * (e - 84), bits, target);
            ks_restore_speculative_fp(prior_fp);
            return result;
        }
        double other;
        if (ks_round(lower, den, dbits, 2 * (e - 84), out)
                && ks_round(upper, den, dbits, 2 * (e - 84), &other)
                && ks_bits(*out) == ks_bits(other)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
    }
    ks_restore_speculative_fp(prior_fp);
    return 0;
#endif
}

static inline int ks_fields_c17(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                int n, int fmt_code, int order, uint64_t den,
                                int dbits, double *out)
{
    return ks_fields_c17_result(row_ptr, byte_stride, n, fmt_code, order,
                                den, dbits, out, NULL);
}

/* === 6. Stage 2 support-adaptive, 384-bit final-diff, & SIMD accelerators === */

typedef struct { uint64_t x[6]; } ks_int6;

static inline ks_int6 ks_mul6_u64(ks_int a, uint64_t m)
{
    ks_int6 r = {{0}};
    uint64_t carry = 0;
    for (int i = 0; i < 5; ++i) {
        ks_u128 prod = ks_u128_add(ks_u128_mul64(a.x[i], m),
                                   ks_u128_from64(carry));
        r.x[i] = ks_u128_lo(prod);
        carry = ks_u128_hi(prod);
    }
    r.x[5] = carry;
    return r;
}

/* Overflow-free 384-bit unsigned multiply-subtract-round for (left * f - right * dd)
 * where f >= 0 and dd >= 0 are exact unsigned 320-bit central quantities. At
 * n <= 128 and span = 17, max(left * f, right * dd) < 2**323 << 2**384. */
static inline int ks_round_diff6(ks_int f, uint64_t left, ks_int dd,
                                 uint64_t right, uint64_t den, int dbits,
                                 int scale, double *out)
{
    ks_int6 lhs = ks_mul6_u64(f, left);
    ks_int6 rhs = ks_mul6_u64(dd, right);
    ks_int6 mag = {{0}};
    /* Subtraction already gives the ordering in its final borrow. */
    uint64_t borrow = 0;
    for (int i = 0; i < 6; ++i) {
        uint64_t ai = lhs.x[i], bi = rhs.x[i];
        uint64_t d1 = ai - bi, b1 = ai < bi;
        uint64_t d2 = d1 - borrow, b2 = d1 < borrow;
        mag.x[i] = d2;
        borrow = b1 | b2;
    }
    int neg = (int)borrow;
    if (neg) {
        uint64_t carry = 1;
        for (int i = 0; i < 6; ++i) {
            mag.x[i] = ~mag.x[i] + carry;
            carry &= mag.x[i] == 0;
        }
    }
    int top = 5;
    while (top >= 0 && !mag.x[top]) --top;
    if (top < 0) {
        *out = 0.0;
        return 1;
    }
    int bits = 64 * top + 64 - ks_clz64(mag.x[top]);
    /* The exact numerator's existing bit extent and the denominator's
     * extent can already settle a signed zero. Keep the numerator in the
     * caller's state; only this requested floating result is emitted. */
    if (bits - dbits + scale <= -1076) {
        *out = ks_real((uint64_t)neg << 63);
        return 1;
    }
    int cut = bits - dbits - 54;
    uint64_t tail = 0;
    ks_u128 p;
    if (cut <= 0) {
        p = ks_u128_shl(ks_u128_make(mag.x[1], mag.x[0]), -cut);
    } else {
        int j = cut / 64, s = cut % 64;
        uint64_t p_lo = mag.x[j], p_hi = j < 5 ? mag.x[j + 1] : 0;
        p = ks_u128_shr(ks_u128_make(p_hi, p_lo), s);
        if (j < 4 && s) {
            p = ks_u128_add(p, ks_u128_shl(ks_u128_from64(mag.x[j + 2]), 128 - s));
        }
        tail = s ? (mag.x[j] & (((uint64_t)1 << s) - 1)) : 0;
        for (int i = 0; i < j; ++i) tail |= mag.x[i];
    }
    return ks_finish(p, tail, den, dbits, scale + cut, neg, out);
}

/* Count up to four distinct bit patterns (canonicalizing -0.0 to +0.0 for
 * floats only, never collapsing INT64_MIN). Returns m in 1..4, or 0 if >4. */
static inline int ks_count_few(const uint64_t *row, size_t stride, size_t n,
                               int floating, uint64_t *vals, size_t *counts)
{
    int m = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t w = row[i * stride];
        if (floating && w == ((uint64_t)1 << 63)) {
            w = 0;
        }
        int found = 0;
        for (int j = 0; j < m; ++j) {
            if (vals[j] == w) {
                ++counts[j];
                found = 1;
                break;
            }
        }
        if (!found) {
            if (m == 4) {
                return 0;
            }
            vals[m] = w;
            counts[m] = 1;
            ++m;
        }
    }
    return m;
}

/* Direct zero-copy few-level scan for binary32 / binary16 across arbitrary
 * byte_stride. Widens only the <= 4 distinct values into binary64 bits. */
static inline int ks_count_few_narrow(const uint8_t *row_ptr,
                                      ptrdiff_t byte_stride, int is_f16,
                                      size_t n, uint64_t *vals, size_t *counts)
{
    uint32_t raw_vals[4];
    int m = 0;
    const uint8_t *p = row_ptr;
    if (is_f16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t u16;
            memcpy(&u16, p, 2);
            p += byte_stride;
            uint32_t w = u16 == 0x8000u ? 0u : (uint32_t)u16;
            int found = 0;
            for (int j = 0; j < m; ++j) {
                if (raw_vals[j] == w) {
                    ++counts[j];
                    found = 1;
                    break;
                }
            }
            if (!found) {
                if (m == 4) return 0;
                raw_vals[m] = w;
                counts[m] = 1;
                ++m;
            }
        }
        for (int j = 0; j < m; ++j) {
            vals[j] = ks_f16_to_f64_bits((uint16_t)raw_vals[j]);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u32;
            memcpy(&u32, p, 4);
            p += byte_stride;
            uint32_t w = u32 == 0x80000000u ? 0u : u32;
            int found = 0;
            for (int j = 0; j < m; ++j) {
                if (raw_vals[j] == w) {
                    ++counts[j];
                    found = 1;
                    break;
                }
            }
            if (!found) {
                if (m == 4) return 0;
                raw_vals[m] = w;
                counts[m] = 1;
                ++m;
            }
        }
        for (int j = 0; j < m; ++j) {
            vals[j] = ks_f32_to_f64_bits(raw_vals[j]);
        }
    }
    return m;
}

/* Portable exact translated 32-bit-span reduction (works on GCC, Clang, MSVC). */
static inline int ks_translated(const uint64_t *row, size_t stride, size_t n,
                                int order, int kind, int *scale, uint64_t *words)
{
    if (n >= (1u << 31)) {
        return 0;
    }
    uint64_t mask = kind == 1 ? (uint64_t)1 << 63 : 0;
    uint64_t base = UINT64_MAX;
    *scale = 0;
    if (kind) {
        uint64_t peak = 0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t v = row[i * stride] ^ mask;
            base = v < base ? v : base;
            peak = v > peak ? v : peak;
        }
        if ((peak - base) >> 32) {
            return 0;
        }
    } else {
        int e = (int)((row[0] >> 52) & 2047);
        if (e == 2047) {
            return 0;
        }
        mask = row[0] >> 63 ? UINT32_MAX : 0;
        base = row[0] & ~(uint64_t)UINT32_MAX;
        *scale = e ? 1075 - e : 1074;
        for (size_t i = 0; i < n; ++i) {
            if ((row[i * stride] ^ base) >> 32) {
                return 0;
            }
        }
    }
    uint64_t a = 0, carry = 0;
    ks_u128 b = ks_u128_from64(0), c = ks_u128_from64(0), h = ks_u128_from64(0);
    for (size_t i = 0; i < n; ++i) {
        uint64_t x = (row[i * stride] ^ mask) - base;
        uint64_t xx = x * x;
        a += x;
        b = ks_u128_add(b, ks_u128_from64(xx));
        c = ks_u128_add(c, ks_u128_mul64(xx, x));
        if (order == 4) {
            ks_u128 fourth = ks_u128_mul64(xx, xx);
            ks_u128 next_h = ks_u128_add(h, fourth);
            carry += (ks_u128_hi(next_h) < ks_u128_hi(h))
                  || (ks_u128_hi(next_h) == ks_u128_hi(h)
                      && ks_u128_lo(next_h) < ks_u128_lo(h));
            h = next_h;
        }
    }
    words[0] = a;
    words[1] = ks_u128_lo(b);
    words[2] = ks_u128_hi(b);
    words[3] = ks_u128_lo(c);
    words[4] = ks_u128_hi(c);
    words[5] = ks_u128_lo(h);
    words[6] = ks_u128_hi(h);
    words[7] = carry;
    /* Return the reference already used by this reduction. The caller's
     * nine-word buffer otherwise discarded it after emitting the answer. */
    words[8] = kind ? base ^ mask : base | mask;
    return 1;
}

#if !defined(__FAST_MATH__)
/* Portable high-order two-field power accumulation (hardware FMA when
 * available; exact inline Veltkamp-Dekker splitting otherwise so software
 * libm fma() is never called on baseline x86-64 wheels or MSVC). */
static inline void ks_powers(const uint64_t *row, size_t stride, int n,
                             int order, int e, int shifted, double shift,
                             ks_u128 *sums)
{
    const double h1 = ks_offset(e + 11), l1 = ks_offset(e - 32), hl1 = h1 + l1;
    const double h2 = ks_offset(2 * e + 11), l2 = ks_offset(2 * e - 32), hl2 = h2 + l2;
    const double h3 = ks_offset(3 * e + 11), l3 = ks_offset(3 * e - 32), hl3 = h3 + l3;
    const double h4 = ks_offset(4 * e + 11), l4 = ks_offset(4 * e - 32), hl4 = h4 + l4;
    uint64_t a = 0, b = 0, c = 0, d = 0, f = 0, g = 0, h = 0, k = 0;
    for (int i = 0; i < n; ++i) {
        double x = ks_real(row[i * stride]);
        if (shifted) {
            x -= shift;
        }
        double y1 = h1 + x;
        a += ks_bits(y1);
        b += ks_bits((hl1 - y1) + x);
#ifdef KS_USE_HW_FMA
        double p = x * x, r = fma(x, x, -p);
        double y2 = fma(x, x, h2);
        c += ks_bits(y2);
        d += ks_bits(fma(x, x, hl2 - y2));
        double y3 = fma(p, x, h3);
        f += ks_bits(y3);
        g += ks_bits(fma(r, x, fma(p, x, hl3 - y3)));
        if (order == 4) {
            double y4 = fma(p, p, h4);
            h += ks_bits(y4);
            k += ks_bits(fma(p + p, r, fma(p, p, hl4 - y4)));
        }
#else
        (void)hl2; (void)hl3; (void)hl4;
        double p, r;
        ks_twoprod_sq(x, &p, &r);
        double y2 = h2 + p;
        c += ks_bits(y2);
        d += ks_bits(l2 + (((h2 - y2) + p) + r));
        double px, px_err;
        ks_twoprod(p, x, &px, &px_err);
        double y3 = h3 + px;
        f += ks_bits(y3);
        g += ks_bits(l3 + ((((h3 - y3) + px) + px_err) + r * x));
        if (order == 4) {
            double pp, pp_err;
            ks_twoprod_sq(p, &pp, &pp_err);
            double y4 = h4 + pp;
            h += ks_bits(y4);
            k += ks_bits(l4 + ((((h4 - y4) + pp) + pp_err) + (p + p) * r));
        }
#endif
    }
    uint64_t words[8] = {
        a - (uint64_t)n * ks_bits(h1), b - (uint64_t)n * ks_bits(l1),
        c - (uint64_t)n * ks_bits(h2), d - (uint64_t)n * ks_bits(l2),
        f - (uint64_t)n * ks_bits(h3), g - (uint64_t)n * ks_bits(l3),
        h - (uint64_t)n * ks_bits(h4), k - (uint64_t)n * ks_bits(l4)
    };
    for (int j = 0; j < order; ++j) {
        sums[j] = ks_u128_add(sums[j], ks_join(words[2 * j], words[2 * j + 1]));
    }
}

static inline int ks_high(const uint64_t *row, size_t stride, size_t n,
                          int order, int *scale, double *shift_out,
                          int64_t *parts)
{
    *shift_out = 0.0;
    if (n <= 128 || n >= (1u << 31) || order < 3 || order > 4
            || fegetround() != FE_TONEAREST) {
        return 0;
    }
    int prior_fp = ks_enter_speculative_fp();
    int lo = 2047, hi = 0;
    double xmin = ks_real(row[0]), xmax = xmin;
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = row[i * stride];
        uint64_t w = u << 1;
        int exponent = (int)(w >> 53);
        hi = exponent > hi ? exponent : hi;
        lo = w && exponent < lo ? exponent : lo;
        double x = ks_real(u);
        xmin = x < xmin ? x : xmin;
        xmax = x > xmax ? x : xmax;
    }
    int e = hi - 1023 + 1;
    /* A NaN or infinity makes hi=2047, hence e=1025. */
    if (e < -200 || e > 200 || lo < 1023 - 450) {
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    double shift = 0.0;
    int shifted = 0;
    if (hi - lo <= 2 && lo >= 1023 - 398) {
        int es = 0;
        if (ks_sterbenz_from_bounds(xmin, xmax, &shift, &es)
                && es >= -200 && es <= 200) {
            e = es;
            shifted = 1;
            *shift_out = shift;
        }
    }
    *scale = 84 - e;
    ks_u128 sums[4];
    for (int j = 0; j < 4; ++j) sums[j] = ks_u128_from64(0);
    const size_t tile = 1u << 20;
    for (size_t i = 0; i < n; i += tile) {
        int len = (int)(n - i < tile ? n - i : tile);
        ks_powers(row + i * stride, stride, len, order, e, shifted, shift, sums);
    }
    for (int j = 0; j < order; ++j) {
        uint64_t words[2] = {ks_u128_hi(sums[j]), ks_u128_lo(sums[j])};
        memcpy(parts + 2 * j, words, sizeof(words));
    }
    ks_restore_speculative_fp(prior_fp);
    return 1;
}

/* The first pass establishes the exponent range and exact translation.
 * Widen up to KS_WIDEN observations (1 KiB) per call to ks_powers. */
static inline int ks_high_narrow(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                 int is_f16, size_t n, int order, int *scale,
                                 double *shift_out, int64_t *parts)
{
    *shift_out = 0.0;
    if (n <= 128 || n >= (1u << 31) || order < 3 || order > 4
            || fegetround() != FE_TONEAREST) {
        return 0;
    }
    int prior_fp = ks_enter_speculative_fp();
    int fmt = is_f16 ? KS_FMT_F16 : KS_FMT_F32;
    int lo = 2047, hi = 0;
    uint64_t u0 = ks_decode_fword(row_ptr, fmt);
    double xmin = ks_real(u0), xmax = xmin;
    const uint8_t *p = row_ptr;
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = ks_decode_fword(p, fmt);
        p += byte_stride;
        uint64_t w = u << 1;
        int exponent = (int)(w >> 53);
        hi = exponent > hi ? exponent : hi;
        lo = w && exponent < lo ? exponent : lo;
        double x = ks_real(u);
        xmin = x < xmin ? x : xmin;
        xmax = x > xmax ? x : xmax;
    }
    int e = hi - 1023 + 1;
    /* The maximum exponent already excludes nonfinite values. */
    if (e < -200 || e > 200 || lo < 1023 - 450) {
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    double shift = 0.0;
    int shifted = 0;
    if (hi - lo <= 2 && lo >= 1023 - 398) {
        int es = 0;
        if (ks_sterbenz_from_bounds(xmin, xmax, &shift, &es)
                && es >= -200 && es <= 200) {
            e = es;
            shifted = 1;
            *shift_out = shift;
        }
    }
    *scale = 84 - e;
    ks_u128 sums[4];
    for (int j = 0; j < 4; ++j) sums[j] = ks_u128_from64(0);
    uint64_t tile[KS_WIDEN];
    for (size_t i = 0; i < n; i += KS_WIDEN) {
        int len = (int)(n - i < KS_WIDEN ? n - i : KS_WIDEN);
        for (int k = 0; k < len; ++k) {
            tile[k] = ks_decode_fword(row_ptr + (ptrdiff_t)(i+k) * byte_stride, fmt);
        }
        ks_powers(tile, 1, len, order, e, shifted, shift, sums);
    }
    for (int j = 0; j < order; ++j) {
        uint64_t words[2] = {ks_u128_hi(sums[j]), ks_u128_lo(sums[j])};
        memcpy(parts + 2 * j, words, sizeof(words));
    }
    ks_restore_speculative_fp(prior_fp);
    return 1;
}

static inline ks_u128 ks_product84(ks_u128 u, ks_u128 v)
{
    int negative = ks_u128_neg_bit(u) ^ ks_u128_neg_bit(v);
    if (ks_u128_neg_bit(u)) u = ks_u128_neg(u);
    if (ks_u128_neg_bit(v)) v = ks_u128_neg(v);
    uint64_t ulo = ks_u128_lo(u), uhi = ks_u128_hi(u);
    uint64_t vlo = ks_u128_lo(v), vhi = ks_u128_hi(v);
    ks_u128 p_ll = ks_u128_mul64(ulo, vlo);
    ks_u128 p_hl = ks_u128_mul64(uhi, vlo);
    ks_u128 p_lh = ks_u128_mul64(ulo, vhi);
    ks_u128 mid = ks_u128_add(ks_u128_from64(ks_u128_hi(p_ll)),
                              ks_u128_add(p_hl, p_lh));
    ks_u128 p_hh = ks_u128_mul64(uhi, vhi);
    ks_u128 mag = ks_u128_add(ks_u128_shr(mid, 20), ks_u128_shl(p_hh, 44));
    return negative ? ks_u128_neg(mag) : mag;
}

/* Let Q be the least power of two >= n. Retain the homogeneous terms
 * n^(j-1) sum(x^j) / Q^j for j=1..4. No division by the count is
 * needed until the final ratio. The normalized |x| is at most one.
 *
 * In units of 2^-84 the input radii are <= 1.502 (0.502 from ks_powers
 * and <1 from shifting), or 2.502 for the twice-shifted fourth term.
 * Products of two quantities bounded by one, with radii r,s, cost at
 * most r+s+r*s*2^-84+1. Thus aa, ab, ac cost <4.01, aaa and aab <6.52,
 * aaaa <9.03, d <5.52 and d*d <12.05. The cubic costs <27 and the
 * fourth polynomial <86. All shifted products fit: Q <= 2^13, the
 * largest pre-shift magnitude is <= 2^84 Q^3 plus rounding error.
 * The final coefficients are below 3 Q^2. */
static inline int ks_enclose(const int64_t *parts, size_t length, int order,
                             int variance, int scale, double *out)
{
    if (length > 8192) {
        return 0;
    }
    uint64_t n = (uint64_t)length;
    int k = 64 - ks_clz64(n - 1);
    uint64_t weight = 1;
    ks_u128 s[4];
    for (int j = 0; j < order; ++j) {
        ks_u128 raw = ks_u128_make((uint64_t)parts[2 * j],
                                   (uint64_t)parts[2 * j + 1]);
        int neg = ks_u128_neg_bit(raw);
        ks_u128 mag = neg ? ks_u128_neg(raw) : raw;
        int shift = (j + 1) * k;
        if (j == 3) {
            mag = ks_u128_shr(mag, k);
            shift -= k;
        }
        ks_u128 q = ks_u128_shr(ks_u128_mul_u64(mag, weight), shift);
        s[j] = neg ? ks_u128_neg(q) : q;
        weight *= n;
    }
    ks_u128 a = s[0], b = s[1], c = s[2], aa = ks_product84(a, a);
    ks_u128 num, err;
    uint64_t den = n * (n - 1) * (n - 2);
    uint64_t den_hi = den;
    int unit = order * (84 - scale + k) - 84;
    if (order == 3) {
        ks_u128 ab3 = ks_u128_mul_u64(ks_product84(a, b), 3);
        ks_u128 aaa2 = ks_u128_mul_u64(ks_product84(a, aa), 2);
        num = ks_u128_add(ks_u128_sub(c, ab3), aaa2);
        err = ks_u128_from64(28);
    } else {
        ks_u128 d = ks_u128_sub(b, aa);
        ks_u128 ac4 = ks_u128_mul_u64(ks_product84(a, c), 4);
        ks_u128 aab6 = ks_u128_mul_u64(ks_product84(aa, b), 6);
        ks_u128 aaaa3 = ks_u128_mul_u64(ks_product84(aa, aa), 3);
        ks_u128 f = ks_u128_sub(ks_u128_add(ks_u128_sub(s[3], ac4), aab6), aaaa3);
        uint64_t left = variance ? (n - 1) * (n - 1) : n + 1;
        uint64_t right = variance ? n * n - 3 : 3 * (n - 1);
        num = ks_u128_sub(ks_u128_mul_u64(f, left),
                          ks_u128_mul_u64(ks_product84(d, d), right));
        err = ks_u128_add(ks_u128_mul64(left, 87), ks_u128_mul64(right, 13));
        /* Keep both bounds when a denominator needs more than one
         * word. Discarded low bits matter only through the final ratio. */
        uint64_t factor = n * (n - 3);
        if (variance) factor *= n * (n - 1);
        ks_u128 wide = ks_u128_mul64(den, factor);
        uint64_t high = ks_u128_hi(wide);
        int cut = high ? 65 - ks_clz64(high) : 0;
        den = ks_u128_lo(ks_u128_shr(wide, cut));
        den_hi = den + ((ks_u128_lo(wide) & (((uint64_t)1 << cut) - 1)) != 0);
        unit -= cut;
    }
    ks_u128 low = ks_u128_sub(num, err), high = ks_u128_add(num, err);
    uint64_t dl = ks_u128_neg_bit(low) ? den : den_hi;
    uint64_t dh = ks_u128_neg_bit(high) ? den_hi : den;
    double other;
    return ks_round(ks_extend(low), dl, 64 - ks_clz64(dl), unit, out)
        && ks_round(ks_extend(high), dh, 64 - ks_clz64(dh), unit, &other)
        && *out == other && *out != 0.0;
}
#else
static inline int ks_high(const uint64_t *row, size_t stride, size_t n,
                          int order, int *scale, double *shift_out,
                          int64_t *parts)
{
    (void)row; (void)stride; (void)n; (void)order; (void)scale; (void)parts;
    *shift_out = 0.0;
    return 0;
}
static inline int ks_high_narrow(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                 int is_f16, size_t n, int order, int *scale,
                                 double *shift_out, int64_t *parts)
{
    (void)row_ptr; (void)byte_stride; (void)is_f16; (void)n; (void)order;
    (void)scale; (void)parts;
    *shift_out = 0.0;
    return 0;
}
static inline int ks_enclose(const int64_t *parts, size_t length, int order,
                             int variance, int scale, double *out)
{
    (void)parts; (void)length; (void)order; (void)variance;
    (void)scale; (void)out;
    return 0;
}
#endif

/* === 7. Native 128-bit & NEON SIMD accelerators (all 64-bit GCC/Clang) === */
#if defined(__SIZEOF_INT128__) && !defined(KSTAT_PORTABLE)
typedef unsigned __int128 ks_pair;

#if !defined(__FAST_MATH__) && (defined(__clang__) || defined(__GNUC__))
#define KS_HAVE_FIELDS 1
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
#include <arm_neon.h>
#define KS_MEAN8 1
#endif

static inline int ks_tails(const uint64_t *row, int n, uint64_t base)
{
    uint64_t limit = base + ((uint64_t)32 << 52);
    int count = 0, high = 0;
    for (int i = 0; i < n; ++i) {
        uint64_t w = row[i] & (UINT64_MAX >> 1);
        high |= w >= limit;
        count += w != 0 && w < base;
    }
    return high ? -1 : count;
}

static inline uint64_t ks_sample_peak(const uint64_t *data, size_t n)
{
    uint64_t peak = 0;
    if (n <= 64) {
        for (size_t i = 0; i < n; ++i) {
            uint64_t w = data[i] << 1;
            peak = w > peak ? w : peak;
        }
        return peak;
    }
    for (size_t i = 0; i < n;) {
        uint64_t w = data[i] << 1;
        if (w) {
            if (peak && w <= peak) break;
            peak = w;
        }
        if (i >= (n-1)/2) break;
        i = 2*i+1;
    }
    return peak;
}

static inline int ks_sample_sterbenz(const uint64_t *row, size_t n,
                                     double *shift, int *shifted_e)
{
    uint64_t w0 = row[0];
    if (((w0 >> 52) & 2047) == 2047) return 0;
    double smin = ks_real(w0), smax = smin;
    if (smin == 0.0) return 0;
    size_t step = n >> 6;
    if (step == 0) step = 1;
    for (size_t i = 1; i < 63; ++i) {
        size_t idx = i * step;
        if (idx >= n) break;
        uint64_t w = row[idx];
        if (((w >> 52) & 2047) == 2047) return 0;
        double x = ks_real(w);
        smin = x < smin ? x : smin;
        smax = x > smax ? x : smax;
        if (smin <= 0.0 && smax >= 0.0) return 0;
    }
    uint64_t wl = row[n - 1];
    if (((wl >> 52) & 2047) == 2047) return 0;
    double xl = ks_real(wl);
    smin = xl < smin ? xl : smin;
    smax = xl > smax ? xl : smax;
    if (!(smax > smin)) return 0;
    if ((smin > 0.0 && smax > 0.0) || (smin < 0.0 && smax < 0.0)) {
        double c = 0.5 * smin + 0.5 * smax;
        if (!isfinite(c)) return 0;
        int cexp = (int)((ks_bits(c) >> 52) & 2047);
        if (cexp <= 1 || cexp >= 2046) return 0;
        double d0 = fabs(smin - c), d1 = fabs(smax - c);
        double span = d0 > d1 ? d0 : d1;
        if (!(span > 0.0) || span >= 0.125 * fabs(c)) return 0;
        int es = (int)((ks_bits(span) >> 52) & 2047) - 1023 + 3;
        if (es < -470 || es > 470) return 0;
        *shift = c;
        *shifted_e = es;
        return 1;
    }
    return 0;
}

static inline int ks_sterbenz_shift(const uint64_t *row, size_t stride,
                                    size_t n, double *shift, int *shifted_e)
{
    uint64_t w0 = row[0];
    if (((w0 >> 52) & 2047) == 2047) return 0;
    double xmin = ks_real(w0), xmax = xmin;
    uint64_t nonfin = 0;
    for (size_t i = 1; i < n; ++i) {
        uint64_t w = row[i * stride];
        nonfin |= ((w >> 52) & 2047) == 2047;
        double x = ks_real(w);
        xmin = x < xmin ? x : xmin;
        xmax = x > xmax ? x : xmax;
    }
    if (nonfin) return 0;
    return ks_sterbenz_from_bounds(xmin, xmax, shift, shifted_e);
}

static inline int ks_fields_var_shifted(const uint64_t *row, int n,
                                        double shift, int e, uint64_t den,
                                        int dbits, double *out)
{
    if (e < -470 || e > 470 || !isfinite(shift) || shift == 0.0) return 0;
    int shift_exp = (int)((ks_bits(shift) >> 52) & 2047);
    if (shift_exp <= 1 || shift_exp >= 2046) return 0;
    int prior_fp = ks_enter_speculative_fp();
    const double hi_lim = ks_real((uint64_t)(e + 1023 + 1) << 52);
    const double half_s = 0.5 * fabs(shift);
    const double guard_lim = half_s < hi_lim ? half_s : hi_lim;
    const double lo_lim = ks_real((uint64_t)(e + 1023 - 31) << 52);
    const double h = ks_offset(e + 11), l = ks_offset(e - 32), hl = h + l;
    const double p = ks_offset(2 * e + 12), q = ks_offset(2 * e - 31), pq = p + q;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    int tails = 0;
    const int tile = 4096;
    for (int start = 0; start < n; start += tile) {
        int end = start + tile < n ? start + tile : n;
        int pos = start;
#if defined(KS_MEAN8) && defined(KS_USE_HW_FMA)
        pos = end & ~7;
        {
            uint64x2_t va[4] = {0}, vb[4] = {0};
            uint64x2_t all_ok[2] = {vdupq_n_u64(~(uint64_t)0),
                                    vdupq_n_u64(~(uint64_t)0)};
            uint64x2_t tail_v[2] = {0};
            const float64x2_t v_shift = vdupq_n_f64(shift);
            const float64x2_t v_guard = vdupq_n_f64(guard_lim);
            const float64x2_t v_lolim = vdupq_n_f64(lo_lim);
            const float64x2_t v_zero = vdupq_n_f64(0.0);
            const float64x2_t v_h = vdupq_n_f64(h), v_hl = vdupq_n_f64(hl);
            for (int i = start; i < pos; i += 8) {
                for (int j = 0; j < 4; ++j) {
                    float64x2_t raw = vreinterpretq_f64_u64(vld1q_u64(row + i + 2 * j));
                    float64x2_t x = vsubq_f64(raw, v_shift);
                    float64x2_t ax = vabsq_f64(x);
                    all_ok[j & 1] = vandq_u64(all_ok[j & 1], vcltq_f64(ax, v_guard));
                    tail_v[j & 1] = vsubq_u64(tail_v[j & 1],
                                              vandq_u64(vcgtq_f64(ax, v_zero),
                                                        vcltq_f64(ax, v_lolim)));
                    float64x2_t hi = vaddq_f64(v_h, x);
                    va[j] = vaddq_u64(va[j], vreinterpretq_u64_f64(hi));
                    vb[j] = vaddq_u64(vb[j], vreinterpretq_u64_f64(
                                                 vaddq_f64(vsubq_f64(v_hl, hi), x)));
                }
            }
            uint64x2_t ok_all = vandq_u64(all_ok[0], all_ok[1]);
            if ((vgetq_lane_u64(ok_all, 0) & vgetq_lane_u64(ok_all, 1)) != ~(uint64_t)0) {
                ks_restore_speculative_fp(prior_fp);
                return 0;
            }
            for (int j = 1; j < 4; ++j) {
                va[0] = vaddq_u64(va[0], va[j]);
                vb[0] = vaddq_u64(vb[0], vb[j]);
            }
            a += vaddvq_u64(va[0]);
            b += vaddvq_u64(vb[0]);
            tails += (int)vaddvq_u64(vaddq_u64(tail_v[0], tail_v[1]));
        }
        {
            uint64x2_t vc[4] = {0}, vd[4] = {0};
            const float64x2_t v_shift = vdupq_n_f64(shift);
            const float64x2_t v_p = vdupq_n_f64(p), v_pq = vdupq_n_f64(pq);
            for (int i = start; i < pos; i += 8) {
                for (int j = 0; j < 4; ++j) {
                    float64x2_t raw = vreinterpretq_f64_u64(vld1q_u64(row + i + 2 * j));
                    float64x2_t x = vsubq_f64(raw, v_shift);
                    float64x2_t first = vfmaq_f64(v_p, x, x);
                    vc[j] = vaddq_u64(vc[j], vreinterpretq_u64_f64(first));
                    vd[j] = vaddq_u64(vd[j], vreinterpretq_u64_f64(
                                                 vfmaq_f64(vsubq_f64(v_pq, first), x, x)));
                }
            }
            for (int j = 1; j < 4; ++j) {
                vc[0] = vaddq_u64(vc[0], vc[j]);
                vd[0] = vaddq_u64(vd[0], vd[j]);
            }
            c += vaddvq_u64(vc[0]);
            d += vaddvq_u64(vd[0]);
        }
#endif
        int bad = 0;
        for (int i = pos; i < end; ++i) {
            double x = ks_real(row[i]) - shift;
            double ax = fabs(x);
            bad |= !(ax < guard_lim);
            tails += (ax > 0.0) & (ax < lo_lim);
            double hi = h + x;
            a += ks_bits(hi);
            b += ks_bits((hl - hi) + x);
            ks_add_sq_fields(x, p, q, pq, &c, &d);
        }
        if (bad) {
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
    }
    ks_pair sum = ks_join(a - (uint64_t)n * ks_bits(h),
                          b - (uint64_t)n * ks_bits(l));
    ks_pair sq = ks_join(c - (uint64_t)n * ks_bits(p),
                         d - (uint64_t)n * ks_bits(q));
    ks_int squares = {{0, (uint64_t)(sq << 21), (uint64_t)(sq >> 43)}};
    ks_pair mag = (sum >> 127) ? -sum : sum;
    ks_int center = ks_difference(ks_mul(squares, n, 3),
                                  ks_mul(ks_extend(mag), mag, 2));
#ifdef KS_USE_HW_FMA
    ks_pair err = ((ks_pair)n * n) << 84;
#else
    ks_pair err = ((ks_pair)n * n) << 85;
#endif
    err += mag * tails + ((ks_pair)tails * tails + 3) / 4;
    ks_int bound = {{(uint64_t)err, (uint64_t)(err >> 64)}};
    ks_int lower = ks_difference(center, bound);
    if (lower.x[4] >> 63) {
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    ks_int upper = center;
    ks_addmul(&upper, &bound, 2, 1, 0);
    double other;
    if (ks_round(lower, den, dbits, 2 * (e - 84), out)
            && ks_round(upper, den, dbits, 2 * (e - 84), &other)
            && ks_bits(*out) == ks_bits(other)) {
        ks_restore_speculative_fp(prior_fp);
        return 1;
    }
    ks_restore_speculative_fp(prior_fp);
    return 0;
}

static inline int ks_fields(const uint64_t *row, int n, int order,
                            uint64_t den, int dbits, double *out)
{
    int prior_fp = ks_enter_speculative_fp();
    uint64_t peak = ks_sample_peak(row, (size_t)n);
    int exact_peak = (n <= 64);
    if (!peak) {
        if (!exact_peak) {
            for (int i = 0; i < n; ++i) {
                uint64_t w = row[i] << 1;
                if (w) { peak = w; break; }
            }
        }
        if (!peak) {
            *out = 0.0;
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
    }
    int e = (int)(peak >> 53) - 1023 + (exact_peak ? 1 : 4);
    if ((e < -470 || e > 470) && !exact_peak) {
        exact_peak = 1;
        peak = 0;
        for (int i = 0; i < n; ++i) {
            uint64_t w = row[i] << 1;
            peak = w > peak ? w : peak;
        }
        if (!peak) {
            *out = 0.0;
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
        e = (int)(peak >> 53) - 1023 + 1;
    }
retry_fields:
    if (e < -470 || e > 470) {
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    const uint64_t base = (uint64_t)(e + 1023 - 31) << 52;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    const double h = ks_offset(e + 11), l = ks_offset(e - 32), hl = h + l;
    const double p = ks_offset(2 * e + 12), q = ks_offset(2 * e - 31), pq = p + q;
    int tails = 0;
    const int tile = order == 1 ? 32768 : 4096;
    for (int start = 0; start < n; start += tile) {
        int end = start + tile < n ? start + tile : n;
#ifdef KS_MEAN8
        const uint64_t limit = base + ((uint64_t)32 << 52);
        int pos = end & ~7;
        uint64_t block_peak = 0;
        int m_tails = 0;
        ks_mean_guard8(row + start, pos - start, base, h, hl, &a, &b,
                       &block_peak, &m_tails);
        int high_exc = block_peak >= limit;
        tails += m_tails;
        for (int i = pos; i < end; ++i) {
            uint64_t w = row[i];
            uint64_t aw = w & (UINT64_MAX >> 1);
            high_exc |= aw >= limit;
            block_peak = aw > block_peak ? aw : block_peak;
            tails += (aw != 0) & (aw < base);
            double x = ks_real(w);
            double hi = h + x;
            a += ks_bits(hi);
            b += ks_bits((hl - hi) + x);
        }
        if (high_exc) {
            if (!exact_peak) {
                exact_peak = 1;
                /* The current block's admitted loads already supplied its
                 * peak exponent; only an unvisited suffix can exceed it. */
                peak = block_peak << 1;
                for (int i = end; i < n; ++i) {
                    uint64_t w = row[i] << 1;
                    peak = w > peak ? w : peak;
                }
                e = (int)(peak >> 53) - 1023 + 1;
                ks_restore_speculative_fp(prior_fp);
                goto retry_fields;
            }
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
#else
        uint64_t bad = 0;
        for (int i = start; i < end; ++i) {
            uint64_t w = row[i];
            bad |= w - base;
            double x = ks_real(w);
            double hi = h + x;
            a += ks_bits(hi);
            b += ks_bits((hl - hi) + x);
        }
        if (bad & ((uint64_t)0x7e0 << 52)) {
            int extra = ks_tails(row + start, end - start, base);
            if (extra < 0) {
                if (!exact_peak) {
                    exact_peak = 1;
                    peak = 0;
                    /* Earlier blocks passed the same upper limit. */
                    for (int i = start; i < n; ++i) {
                        uint64_t w = row[i] << 1;
                        peak = w > peak ? w : peak;
                    }
                    e = (int)(peak >> 53) - 1023 + 1;
                    ks_restore_speculative_fp(prior_fp);
                    goto retry_fields;
                }
                ks_restore_speculative_fp(prior_fp);
                return 0;
            }
            tails += extra;
        }
#endif
        if (order == 2) {
            for (int i = start; i < end; ++i) {
                ks_add_sq_fields(ks_real(row[i]), p, q, pq, &c, &d);
            }
        }
    }
    ks_pair sum = ks_join(a - (uint64_t)n * ks_bits(h),
                          b - (uint64_t)n * ks_bits(l));
    if (order == 1) {
        if (tails) {
            double other;
            if (ks_round(ks_extend(2 * sum - tails), den, dbits, e - 85, out)
                    && ks_round(ks_extend(2 * sum + tails), den, dbits, e - 85, &other)
                    && ks_bits(*out) == ks_bits(other)) {
                ks_restore_speculative_fp(prior_fp);
                return 1;
            }
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
        if (ks_round(ks_extend(sum), den, dbits, e - 84, out)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    ks_pair sq = ks_join(c - (uint64_t)n * ks_bits(p),
                         d - (uint64_t)n * ks_bits(q));
    ks_int squares = {{0, (uint64_t)(sq << 21), (uint64_t)(sq >> 43)}};
    ks_pair mag = (sum >> 127) ? -sum : sum;
    ks_int center = ks_difference(ks_mul(squares, n, 3),
                                  ks_mul(ks_extend(mag), mag, 2));
#ifdef KS_USE_HW_FMA
    ks_pair err = ((ks_pair)n * n) << 84;
#else
    ks_pair err = ((ks_pair)n * n) << 85;
#endif
    err += mag * tails + ((ks_pair)tails * tails + 3) / 4;
    ks_int bound = {{(uint64_t)err, (uint64_t)(err >> 64)}};
    ks_int lower = ks_difference(center, bound);
    double other;
    if (!(lower.x[4] >> 63)) {
        ks_int upper = center;
        ks_addmul(&upper, &bound, 2, 1, 0);
        if (ks_round(lower, den, dbits, 2 * (e - 84), out)
                && ks_round(upper, den, dbits, 2 * (e - 84), &other)
                && ks_bits(*out) == ks_bits(other)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
    }
    ks_restore_speculative_fp(prior_fp);
    return 0;
}

static inline int ks_mean_round(ks_pair sum, uint64_t den, int dbits,
                                int scale, double *out)
{
    return ks_mean_round_u128(sum, den, dbits, scale, out);
}

static inline int ks_cube_grid(const uint64_t *row, size_t stride, size_t n,
                               int e, double shift, uint64_t *words)
{
    int prior_fp = ks_enter_speculative_fp();
    const double factor = ks_real((uint64_t)(1023 + 62 - e) << 52);
    ks_pair a = 0, b = 0, c = 0, top = 0;
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        double y = (ks_real(row[i * stride]) - shift) * factor;
        if (!(fabs(y) < 0x1p62)) {
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
        int64_t v = (int64_t)y;
        if ((double)v != y) {
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
        uint64_t x = (uint64_t)v + ((uint64_t)1 << 62);
        ks_pair xx = (ks_pair)x * x;
        ks_pair low = (ks_pair)(uint64_t)xx * x;
        ks_pair high = (xx >> 64) * x + (low >> 64);
        ks_pair part = (high << 64) | (uint64_t)low;
        a += x;
        b += xx;
        carry += b < xx;
        c += part;
        top += (high >> 64) + (c < part);
    }
    words[0] = (uint64_t)a;
    words[1] = (uint64_t)(a >> 64);
    words[2] = (uint64_t)b;
    words[3] = (uint64_t)(b >> 64);
    words[4] = carry;
    words[5] = (uint64_t)c;
    words[6] = (uint64_t)(c >> 64);
    words[7] = (uint64_t)top;
    words[8] = (uint64_t)(top >> 64);
    ks_restore_speculative_fp(prior_fp);
    return 1;
}

/* The raw word total already contains the low word of the exact sum.
 * n bounds its lower-field sum below 2^64, so the jointly accumulated upper
 * field recovers the high word, including signed borrow, without a rescan. */
static inline double ks_mean_integer_emit(uint64_t raw, uint64_t upper,
                                           int n, int dbits)
{
    int split = 64 - dbits;
    uint64_t lower = raw - (upper << split);
    uint64_t high = (uint64_t)((int64_t)(upper + (lower >> split)) >> dbits);
    ks_u128 sum = ks_u128_make(high, raw);
    int neg = ks_u128_neg_bit(sum);
    ks_u128 magnitude = neg ? ks_u128_neg(sum) : sum;
    if ((magnitude >> 53) == 0) {
        double value = (double)(uint64_t)magnitude;
        return (neg ? -value : value) / n;
    }
    double result;
    ks_mean_round_u128(sum, (uint64_t)n, dbits, 0, &result);
    return result;
}

static inline void ks_mean_integer_batch(const uint64_t *data, size_t count,
                                          int n, int columns, int kind,
                                          double *out)
{
    int dbits = 64 - ks_clz64((uint64_t)(unsigned)n);
    int split = 64 - dbits;
    size_t j = 0;
#ifdef KS_MEAN8
    if (columns) {
        for (; count - j >= 8; j += 8) {
            uint64x2_t low[4] = {0}, high[4] = {0};
            int64x2_t shift = vdupq_n_s64(-split);
            for (int i = 0; i < n; ++i) {
                const uint64_t *row = data + i * count + j;
                for (int k = 0; k < 4; ++k) {
                    uint64x2_t w = vld1q_u64(row + 2*k);
                    low[k] = vaddq_u64(low[k], w);
                    uint64x2_t upper = kind == 1
                        ? vreinterpretq_u64_s64(vshlq_s64(
                            vreinterpretq_s64_u64(w), shift))
                        : vshlq_u64(w, shift);
                    high[k] = vaddq_u64(high[k], upper);
                }
            }
            for (int k = 0; k < 4; ++k) {
                out[j + 2*k] = ks_mean_integer_emit(vgetq_lane_u64(low[k], 0),
                    vgetq_lane_u64(high[k], 0), n, dbits);
                out[j + 2*k + 1] = ks_mean_integer_emit(vgetq_lane_u64(low[k], 1),
                    vgetq_lane_u64(high[k], 1), n, dbits);
            }
        }
    }
#endif
    for (; j < count; ++j) {
        const uint64_t *row = data + (columns ? j : j * n);
        size_t stride = columns ? count : 1;
        uint64_t raw = 0, upper = 0;
        for (int i = 0; i < n; ++i) {
            uint64_t w = row[i * stride];
            raw += w;
            upper += kind == 1 ? (uint64_t)((int64_t)w >> split) : w >> split;
        }
        out[j] = ks_mean_integer_emit(raw, upper, n, dbits);
    }
}

/* Outputs before the returned row are already complete. A later refusal
 * leaves them in the caller's result storage for the remaining reduction. */
static __attribute__((noinline)) size_t ks_mean_float_batch(const uint64_t *data, size_t count,
                                          int n, int columns, double *out)
{
    int prior_fp = ks_enter_speculative_fp();
    int e = 0, dbits = 64 - ks_clz64((uint64_t)(unsigned)n);
    uint64_t base = 0, bad = 0;
    double h = 0, hl = 0;
    uint64_t ah = 0, bl = 0;
    {
        uint64_t peak = ks_sample_peak(data, count * (size_t)n);
        e = (int)(peak >> 53) - 1023 + 2;
        if (e < -470 || e > 470) {
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
        base = (uint64_t)(e + 1023 - 31) << 52;
        h = ks_offset(e + 11);
        double l = ks_offset(e - 32);
        hl = h + l;
        ah = (uint64_t)n * ks_bits(h);
        bl = (uint64_t)n * ks_bits(l);
    }
    if (n == 2) {
        for (size_t i = 0; i < 2 * count; ++i) bad |= data[i] - base;
        if (bad & ((uint64_t)0x7e0 << 52)) {
            uint64_t nz_bad = 0;
            for (size_t i = 0; i < 2 * count; ++i) {
                uint64_t w = data[i];
                if (w << 1) nz_bad |= w - base;
            }
            if (nz_bad & ((uint64_t)0x7e0 << 52)) {
                ks_restore_speculative_fp(prior_fp);
                return 0;
            }
        }
        for (size_t j = 0; j < count; ++j) {
            size_t i = columns ? j : 2 * j;
            out[j] = (ks_real(data[i]) + ks_real(data[i + (columns ? count : 1)])) * 0.5 + 0.0;
        }
        ks_restore_speculative_fp(prior_fp);
        return count;
    }
    for (size_t start = 0; start < count; start += 128) {
        size_t width = count - start < 128 ? count - start : 128;
        uint64_t a[128], b[128];
        if (columns) {
            memset(a, 0, width * sizeof(*a));
            memset(b, 0, width * sizeof(*b));
            for (int i = 0; i < n; ++i) {
                const uint64_t *row = data + i * count + start;
                for (size_t j = 0; j < width; ++j) {
                    uint64_t w = row[j];
                    bad |= w - base;
                    double x = ks_real(w), y = h + x;
                    a[j] += ks_bits(y);
                    b[j] += ks_bits((hl - y) + x);
                }
            }
        } else {
            for (size_t j = 0; j < width; ++j) {
                const uint64_t *row = data + (start + j) * n;
                uint64_t s = 0, t = 0;
                for (int i = 0; i < n; ++i) {
                    uint64_t w = row[i];
                    bad |= w - base;
                    double x = ks_real(w), y = h + x;
                    s += ks_bits(y);
                    t += ks_bits((hl - y) + x);
                }
                a[j] = s;
                b[j] = t;
            }
        }
        if (bad & ((uint64_t)0x7e0 << 52)) {
            uint64_t nz_bad = 0;
            if (columns) {
                for (int i = 0; i < n; ++i) {
                    const uint64_t *row = data + i * count + start;
                    for (size_t j = 0; j < width; ++j) {
                        uint64_t w = row[j];
                        if (w << 1) nz_bad |= w - base;
                    }
                }
            } else {
                for (size_t j = 0; j < width; ++j) {
                    const uint64_t *row = data + (start + j) * n;
                    for (int i = 0; i < n; ++i) {
                        uint64_t w = row[i];
                        if (w << 1) nz_bad |= w - base;
                    }
                }
            }
            if (nz_bad & ((uint64_t)0x7e0 << 52)) {
                ks_restore_speculative_fp(prior_fp);
                return start;
            }
            bad = 0;
        }
        for (size_t j = 0; j < width; ++j) {
            ks_pair sum = ks_join(a[j] - ah, b[j] - bl);
            if (!ks_mean_round(sum, (uint64_t)n, dbits, e - 84, out + start + j)) {
                ks_restore_speculative_fp(prior_fp);
                return start + j;
            }
        }
    }
    ks_restore_speculative_fp(prior_fp);
    return count;
}

static inline size_t ks_mean_batch(const uint64_t *data, size_t count, int n,
                                    int columns, int kind, double *out)
{
    if (fegetround() != FE_TONEAREST) return 0;
    if (kind) {
        ks_mean_integer_batch(data, count, n, columns, kind, out);
        return count;
    }
    return ks_mean_float_batch(data, count, n, columns, out);
}
#else
static inline int ks_cube_grid(const uint64_t *row, size_t stride, size_t n,
                               int e, double shift, uint64_t *words)
{
    (void)row; (void)stride; (void)n; (void)e; (void)shift; (void)words;
    return 0;
}

static inline size_t ks_mean_batch(const uint64_t *data, size_t count, int n,
                                int columns, int kind, double *out)
{
    (void)data; (void)count; (void)n; (void)columns; (void)kind; (void)out;
    return 0;
}
#endif

#ifdef KS_MEAN8
/* All lanes have exponent zero. Widen their attained fractions and signs
 * together; a zero fraction retains only its sign. */
static inline void ks_widen_subnormal4(uint32x4_t source, uint64_t *out,
                                       int fbits, int signbit, int bias)
{
    uint32x4_t mask = vdupq_n_u32(((uint32_t)1 << fbits) - 1);
    uint32x4_t frac = vandq_u32(source, mask);
    uint32x4_t nonzero = vcgtq_u32(frac, vdupq_n_u32(0));
    uint32x4_t shift = vsubq_u32(vclzq_u32(frac), vdupq_n_u32(31 - fbits));
    uint32x4_t sig = vandq_u32(vshlq_u32(frac, vreinterpretq_s32_u32(shift)), mask);
    uint32x4_t exp = vandq_u32(vsubq_u32(vdupq_n_u32(1024 - bias), shift), nonzero);
    uint32x4_t sign = vandq_u32(source, vdupq_n_u32((uint32_t)1 << signbit));
    uint64x2_t sign_shift = vdupq_n_u64(63 - signbit);
    uint64x2_t sig_shift = vdupq_n_u64(52 - fbits);
    for (int half = 0; half < 2; ++half) {
        uint32x2_t s = half ? vget_high_u32(sign) : vget_low_u32(sign);
        uint32x2_t e = half ? vget_high_u32(exp) : vget_low_u32(exp);
        uint32x2_t m = half ? vget_high_u32(sig) : vget_low_u32(sig);
        uint64x2_t result = vorrq_u64(
            vshlq_u64(vmovl_u32(s), vreinterpretq_s64_u64(sign_shift)),
            vorrq_u64(vshlq_n_u64(vmovl_u32(e), 52),
                      vshlq_u64(vmovl_u32(m), vreinterpretq_s64_u64(sig_shift))));
        vst1q_u64(out + 2 * half, result);
    }
}
#endif

static inline void ks_widen_f32(const uint32_t *src, uint64_t *dst, size_t n)
{
    size_t i = 0;
#ifdef KS_MEAN8
    const uint32x4_t v_sign = vdupq_n_u32(0x80000000u);
    const uint32x4_t v_mag = vdupq_n_u32(0x7fffffffu);
    const uint32x4_t v_one = vdupq_n_u32(1u);
    const uint64x2_t v_bias = vdupq_n_u64((uint64_t)(1023 - 127) << 52);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t u = vld1q_u32(src + i);
        uint32x4_t mag = vandq_u32(u, v_mag);
        uint32x4_t exp_m1 = vsubq_u32(vshrq_n_u32(mag, 23), v_one);
        if (vmaxvq_u32(exp_m1) < 254u) {
            uint32x4_t sgn = vandq_u32(u, v_sign);
            uint64x2_t lo = vorrq_u64(
                vshlq_n_u64(vmovl_u32(vget_low_u32(sgn)), 32),
                vaddq_u64(vshll_n_u32(vget_low_u32(mag), 29), v_bias));
            uint64x2_t hi = vorrq_u64(
                vshlq_n_u64(vmovl_u32(vget_high_u32(sgn)), 32),
                vaddq_u64(vshll_n_u32(vget_high_u32(mag), 29), v_bias));
            vst1q_u64(dst + i, lo);
            vst1q_u64(dst + i + 2, hi);
        } else if (vminvq_u32(exp_m1) == UINT32_MAX) {
            ks_widen_subnormal4(u, dst + i, 23, 31, 127);
        } else {
            dst[i] = ks_f32_to_f64_bits(src[i]);
            dst[i + 1] = ks_f32_to_f64_bits(src[i + 1]);
            dst[i + 2] = ks_f32_to_f64_bits(src[i + 2]);
            dst[i + 3] = ks_f32_to_f64_bits(src[i + 3]);
        }
    }
#endif
    for (; i < n; ++i) dst[i] = ks_f32_to_f64_bits(src[i]);
}

static inline void ks_widen_f16(const uint16_t *src, uint64_t *dst, size_t n)
{
    size_t i = 0;
#ifdef KS_MEAN8
    const uint16x8_t v_sign = vdupq_n_u16(0x8000u);
    const uint16x8_t v_mag = vdupq_n_u16(0x7fffu);
    const uint16x8_t v_one = vdupq_n_u16(1u);
    const uint64x2_t v_bias = vdupq_n_u64((uint64_t)(1023 - 15) << 52);
    for (; i + 8 <= n; i += 8) {
        uint16x8_t u = vld1q_u16(src + i);
        uint16x8_t mag = vandq_u16(u, v_mag);
        uint16x8_t exp_m1 = vsubq_u16(vshrq_n_u16(mag, 10), v_one);
        if (vmaxvq_u16(exp_m1) < 30u) {
            uint16x8_t sgn = vandq_u16(u, v_sign);
            uint32x4_t m0 = vmovl_u16(vget_low_u16(mag));
            uint32x4_t m1 = vmovl_u16(vget_high_u16(mag));
            uint32x4_t s0 = vmovl_u16(vget_low_u16(sgn));
            uint32x4_t s1 = vmovl_u16(vget_high_u16(sgn));
            vst1q_u64(dst + i, vorrq_u64(
                vshlq_n_u64(vmovl_u32(vget_low_u32(s0)), 48),
                vaddq_u64(vshlq_n_u64(vmovl_u32(vget_low_u32(m0)), 42), v_bias)));
            vst1q_u64(dst + i + 2, vorrq_u64(
                vshlq_n_u64(vmovl_u32(vget_high_u32(s0)), 48),
                vaddq_u64(vshlq_n_u64(vmovl_u32(vget_high_u32(m0)), 42), v_bias)));
            vst1q_u64(dst + i + 4, vorrq_u64(
                vshlq_n_u64(vmovl_u32(vget_low_u32(s1)), 48),
                vaddq_u64(vshlq_n_u64(vmovl_u32(vget_low_u32(m1)), 42), v_bias)));
            vst1q_u64(dst + i + 6, vorrq_u64(
                vshlq_n_u64(vmovl_u32(vget_high_u32(s1)), 48),
                vaddq_u64(vshlq_n_u64(vmovl_u32(vget_high_u32(m1)), 42), v_bias)));
        } else if (vminvq_u16(exp_m1) == UINT16_MAX) {
            ks_widen_subnormal4(vmovl_u16(vget_low_u16(u)), dst + i, 10, 15, 15);
            ks_widen_subnormal4(vmovl_u16(vget_high_u16(u)), dst + i + 4, 10, 15, 15);
        } else {
            for (size_t k = 0; k < 8; ++k) dst[i + k] = ks_f16_to_f64_bits(src[i + k]);
        }
    }
#endif
    for (; i < n; ++i) dst[i] = ks_f16_to_f64_bits(src[i]);
}

/* Zero-heap certified order-1/2 narrow-float path across arbitrary byte_stride. */
/* Return 2 when target contains certified bits in the requested format,
 * 1 when out contains a binary64 result, and 0 when neither is established. */
static inline int ks_fields_narrow_result(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                          int is_f16, int n, int order, uint64_t den,
                                          int dbits, double *out, uint64_t *target)
{
    if (n <= 128 || n >= (1 << 21) || (order != 1 && order != 2)
            || fegetround() != FE_TONEAREST) {
        return 0;
    }
    int elem_size = is_f16 ? 2 : 4;
    if (byte_stride != elem_size || (((uintptr_t)row_ptr & (uintptr_t)(elem_size - 1)) != 0)) {
        return ks_fields_c17_result(row_ptr, byte_stride, n,
                                    is_f16 ? KS_FMT_F16 : KS_FMT_F32,
                                    order, den, dbits, out, target);
    }
#ifdef KS_HAVE_FIELDS
    int prior_fp = ks_enter_speculative_fp();
    const uint16_t *s16 = (const uint16_t *)row_ptr;
    const uint32_t *s32 = (const uint32_t *)row_ptr;
    uint32_t raw_peak = 0;
    for (size_t i = 0; i < (size_t)n;) {
        uint32_t u = is_f16 ? (uint32_t)(s16[i] & 0x7fffu)
                            : (s32[i] & 0x7fffffffu);
        if (u) {
            if (raw_peak && u <= raw_peak) break;
            raw_peak = u;
        }
        if (i >= ((size_t)n-1)/2) break;
        i = 2*i+1;
    }
    int exact_peak = 0;
    if (!raw_peak) {
        if (is_f16) {
            for (int i = 0; i < n; ++i) {
                uint32_t u = (uint32_t)(s16[i] & 0x7fffu);
                if (u) { raw_peak = u; break; }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                uint32_t u = s32[i] & 0x7fffffffu;
                if (u) { raw_peak = u; break; }
            }
        }
        if (!raw_peak) {
            *out = 0.0;
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
    }
    uint64_t peak = (is_f16 ? ks_f16_to_f64_bits((uint16_t)raw_peak)
                            : ks_f32_to_f64_bits(raw_peak)) << 1;
    int e = (int)(peak >> 53) - 1023 + (exact_peak ? 1 : 4);
retry_narrow:
    if (e < -470 || e > 470) {
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    const uint64_t base = (uint64_t)(e + 1023 - 31) << 52;
    const uint64_t limit = base + ((uint64_t)32 << 52);
    const double h = ks_offset(e + 11), l = ks_offset(e - 32), hl = h + l;
    const double p = ks_offset(2 * e + 12), q = ks_offset(2 * e - 31), pq = p + q;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    int tails = 0;
#ifdef KS_MEAN8
    if (!is_f16 && order == 1 && e >= -98 && e <= 128) {
        const double H = ks_offset(e + 2);
        const uint64_t H_bits = ks_bits(H);
        const uint32_t lo_exp = (uint32_t)(e - 27 + 127);
        const uint32_t hi_exp = (uint32_t)(e + 127);
        const uint32x4_t v_mag = vdupq_n_u32(0x7fffffffu);
        const uint32x4_t v_lo = vdupq_n_u32(lo_exp);
        const uint32x4_t v_span = vdupq_n_u32(hi_exp - lo_exp);
        const uint32x4_t v_zero = vdupq_n_u32(0u);
        const float64x2_t vH = vdupq_n_f64(H);
        ks_pair total_sum = 0;
        int ok_direct = 1;
        for (int start = 0; start < n; start += 4096) {
            int end = start + 4096 < n ? start + 4096 : n;
            int pos = start + ((end - start) & ~7);
            uint64x2_t acc0 = vdupq_n_u64(0), acc1 = vdupq_n_u64(0);
            uint64x2_t acc2 = vdupq_n_u64(0), acc3 = vdupq_n_u64(0);
            uint32x4_t bad0 = vdupq_n_u32(0), bad1 = vdupq_n_u32(0);
            for (int i = start; i < pos; i += 8) {
                uint32x4_t u0 = vld1q_u32(s32 + i);
                uint32x4_t u1 = vld1q_u32(s32 + i + 4);
                uint32x4_t m0 = vandq_u32(u0, v_mag);
                uint32x4_t m1 = vandq_u32(u1, v_mag);
                uint32x4_t e0 = vshrq_n_u32(m0, 23);
                uint32x4_t e1 = vshrq_n_u32(m1, 23);
                bad0 = vorrq_u32(bad0, vandq_u32(vcgtq_u32(m0, v_zero),
                                                 vcgeq_u32(vsubq_u32(e0, v_lo), v_span)));
                bad1 = vorrq_u32(bad1, vandq_u32(vcgtq_u32(m1, v_zero),
                                                 vcgeq_u32(vsubq_u32(e1, v_lo), v_span)));
                float32x4_t f0 = vreinterpretq_f32_u32(u0);
                float32x4_t f1 = vreinterpretq_f32_u32(u1);
                acc0 = vaddq_u64(acc0, vreinterpretq_u64_f64(vaddq_f64(vH, vcvt_f64_f32(vget_low_f32(f0)))));
                acc1 = vaddq_u64(acc1, vreinterpretq_u64_f64(vaddq_f64(vH, vcvt_high_f64_f32(f0))));
                acc2 = vaddq_u64(acc2, vreinterpretq_u64_f64(vaddq_f64(vH, vcvt_f64_f32(vget_low_f32(f1)))));
                acc3 = vaddq_u64(acc3, vreinterpretq_u64_f64(vaddq_f64(vH, vcvt_high_f64_f32(f1))));
            }
            if (vmaxvq_u32(vorrq_u32(bad0, bad1)) != 0) {
                ok_direct = 0;
                break;
            }
            uint64_t chunk_acc = vaddvq_u64(vaddq_u64(vaddq_u64(acc0, acc1),
                                                      vaddq_u64(acc2, acc3)));
            for (int i = pos; i < end; ++i) {
                uint32_t u = s32[i];
                uint32_t mag = u & 0x7fffffffu;
                if (mag) {
                    uint32_t ex = mag >> 23;
                    if (ex < lo_exp || ex >= hi_exp) {
                        ok_direct = 0;
                        break;
                    }
                }
                double x = ks_real(ks_f32_to_f64_bits(u));
                chunk_acc += ks_bits(H + x);
            }
            if (!ok_direct) break;
            int64_t chunk_signed = (int64_t)(chunk_acc - (uint64_t)(end - start) * H_bits);
            total_sum += (ks_pair)(__int128)chunk_signed;
        }
        if (ok_direct) {
            if (target) {
                *target = ks_mean_narrow_bits(total_sum, den, dbits, e - 50,
                                              is_f16 ? 16 : 32);
                ks_restore_speculative_fp(prior_fp);
                return 2;
            }
            if (ks_mean_round(total_sum, den, dbits, e - 50, out)) {
                ks_restore_speculative_fp(prior_fp);
                return 1;
            }
        }
        ks_restore_speculative_fp(prior_fp);
    }
#endif
    uint64_t buf[KS_WIDEN];
    for (int start = 0; start < n; start += KS_WIDEN) {
        int len = n - start < KS_WIDEN ? n - start : KS_WIDEN;
        if (is_f16) ks_widen_f16(s16 + start, buf, (size_t)len);
        else ks_widen_f32(s32 + start, buf, (size_t)len);
#ifdef KS_MEAN8
        uint64_t block_peak = 0;
        int pos = len & ~7;
        int m_tails = 0;
        ks_mean_guard8(buf, pos, base, h, hl, &a, &b, &block_peak, &m_tails);
        int high_exc = block_peak >= limit;
        tails += m_tails;
        for (int i = pos; i < len; ++i) {
            uint64_t w = buf[i];
            uint64_t aw = w & (UINT64_MAX >> 1);
            high_exc |= aw >= limit;
            block_peak = aw > block_peak ? aw : block_peak;
            tails += (aw != 0) & (aw < base);
            double x = ks_real(w);
            double hi = h + x;
            a += ks_bits(hi);
            b += ks_bits((hl - hi) + x);
        }
#else
        int high_exc = 0;
        for (int i = 0; i < len; ++i) {
            uint64_t w = buf[i];
            uint64_t aw = w & (UINT64_MAX >> 1);
            high_exc |= aw >= limit;
            tails += (aw != 0) & (aw < base);
            double x = ks_real(w);
            double hi = h + x;
            a += ks_bits(hi);
            b += ks_bits((hl - hi) + x);
        }
#endif
        if (high_exc) {
            if (!exact_peak) {
                exact_peak = 1;
#ifdef KS_MEAN8
                /* The widened block has already supplied its peak exponent.
                 * Earlier accepted blocks are below this block's outlier. */
                peak = block_peak << 1;
                for (int i = start+len; i < n; ++i) {
                    uint64_t w = (is_f16 ? ks_f16_to_f64_bits(s16[i])
                                         : ks_f32_to_f64_bits(s32[i])) << 1;
                    if (w > peak) peak = w;
                }
#else
                raw_peak = 0;
                if (is_f16) {
                    for (int i = start; i < n; ++i) {
                        uint32_t u = (uint32_t)(s16[i] & 0x7fffu);
                        if (u > raw_peak) raw_peak = u;
                    }
                } else {
                    for (int i = start; i < n; ++i) {
                        uint32_t u = s32[i] & 0x7fffffffu;
                        if (u > raw_peak) raw_peak = u;
                    }
                }
                peak = (is_f16 ? ks_f16_to_f64_bits((uint16_t)raw_peak)
                               : ks_f32_to_f64_bits(raw_peak)) << 1;
#endif
                e = (int)(peak >> 53) - 1023 + 1;
                ks_restore_speculative_fp(prior_fp);
                goto retry_narrow;
            }
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
        if (order == 2) {
            for (int i = 0; i < len; ++i) {
                ks_add_sq_fields(ks_real(buf[i]), p, q, pq, &c, &d);
            }
        }
    }
    ks_pair sum = ks_join(a - (uint64_t)n * ks_bits(h),
                          b - (uint64_t)n * ks_bits(l));
    if (order == 1) {
        if (tails) {
            if (target) {
                int bits = is_f16 ? 16 : 32;
                int result = ks_target_interval(ks_extend(2 * sum - tails),
                                                ks_extend(2 * sum + tails),
                                                den, dbits, e - 85, bits, target);
                ks_restore_speculative_fp(prior_fp);
                return result;
            }
            double other;
            if (ks_round(ks_extend(2 * sum - tails), den, dbits, e - 85, out)
                    && ks_round(ks_extend(2 * sum + tails), den, dbits, e - 85, &other)
                    && ks_bits(*out) == ks_bits(other)) {
                ks_restore_speculative_fp(prior_fp);
                return 1;
            }
            ks_restore_speculative_fp(prior_fp);
            return 0;
        }
        if (target) {
            *target = ks_mean_narrow_bits(sum, den, dbits, e - 84,
                                          is_f16 ? 16 : 32);
            ks_restore_speculative_fp(prior_fp);
            return 2;
        }
        if (ks_round(ks_extend(sum), den, dbits, e - 84, out)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
        ks_restore_speculative_fp(prior_fp);
        return 0;
    }
    ks_pair sq = ks_join(c - (uint64_t)n * ks_bits(p),
                         d - (uint64_t)n * ks_bits(q));
    ks_int squares = {{0, (uint64_t)(sq << 21), (uint64_t)(sq >> 43)}};
    ks_pair mag = (sum >> 127) ? -sum : sum;
    ks_int center = ks_difference(ks_mul(squares, n, 3),
                                  ks_mul(ks_extend(mag), mag, 2));
#ifdef KS_USE_HW_FMA
    ks_pair err = ((ks_pair)n * n) << 84;
#else
    ks_pair err = ((ks_pair)n * n) << 85;
#endif
    err += mag * tails + ((ks_pair)tails * tails + 3) / 4;
    ks_int bound = {{(uint64_t)err, (uint64_t)(err >> 64)}};
    ks_int lower = ks_difference(center, bound);
    if (!(lower.x[4] >> 63)) {
        ks_int upper = center;
        ks_addmul(&upper, &bound, 2, 1, 0);
        if (target) {
            int bits = is_f16 ? 16 : 32;
            int result = ks_target_interval(lower, upper, den, dbits,
                                            2 * (e - 84), bits, target);
            ks_restore_speculative_fp(prior_fp);
            return result;
        }
        double other;
        if (ks_round(lower, den, dbits, 2 * (e - 84), out)
                && ks_round(upper, den, dbits, 2 * (e - 84), &other)
                && ks_bits(*out) == ks_bits(other)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
        }
    }
    ks_restore_speculative_fp(prior_fp);
    return 0;
#else
    return ks_fields_c17_result(row_ptr, byte_stride, n,
                                is_f16 ? KS_FMT_F16 : KS_FMT_F32,
                                order, den, dbits, out, target);
#endif
}

static inline int ks_fields_narrow(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                   int is_f16, int n, int order, uint64_t den,
                                   int dbits, double *out)
{
    return ks_fields_narrow_result(row_ptr, byte_stride, is_f16, n, order,
                                   den, dbits, out, NULL);
}

/* Exact low-order and short-row (n <= 128) fixed-width kernels. */
static inline int ks_narrow_int(const uint64_t *row, int n, int kind,
                                uint64_t den, int dbits, double *out)
{
    uint64_t mask = kind == 1 ? (uint64_t)1 << 63 : 0;
    uint64_t base = UINT64_MAX;
    int scale = 0;
    if (kind) {
        uint64_t peak = 0;
        for (int i = 0; i < n; ++i) {
            uint64_t v = row[i] ^ mask;
            base = v < base ? v : base;
            peak = v > peak ? v : peak;
        }
        if ((peak - base) >> 32) return 0;
    } else {
        int e = (int)((row[0] >> 52) & 2047);
        if (e == 2047) return 0;
        base = row[0] & ~(uint64_t)UINT32_MAX;
        scale = e ? e - 1075 : -1074;
        for (int i = 0; i < n; ++i) {
            if ((row[i] ^ base) >> 32) return 0;
        }
    }
    uint64_t a = 0;
    ks_pair b = 0;
    for (int i = 0; i < n; ++i) {
        uint64_t x = (row[i] ^ mask) - base;
        a += x;
        b += x * x;
    }
    ks_int sq = {{(uint64_t)b, (uint64_t)(b >> 64)}};
    ks_pair aa = (ks_pair)a * a;
    ks_int sq_a = {{(uint64_t)aa, (uint64_t)(aa >> 64)}};
    return ks_round(ks_difference(ks_mul(sq, n, 2), sq_a),
                    den, dbits, 2 * scale, out);
}

static inline ks_pair ks_word(uint64_t w, int kind, int unit);

static inline int ks_low(const uint64_t *row, int n, int order, int kind,
                         int unit, uint64_t den, int dbits, double *out)
{
    /* At order two |x| < 2^95. Split at 48 bits. Even for a
     * 31-bit count, the three columns fit in 127, 127 and 126
     * bits with incoming carries. Propagate once, after the row. */
    ks_pair a = 0, low = 0, mid = 0, high = 0;
    ks_pair mask = ((ks_pair)1 << 48) - 1;
    for (int i = 0; i < n; ++i) {
        if (order == 2 && !row[i]) continue;
        ks_pair x = ks_word(row[i], kind, unit);
        a += x;
        if (order == 2) {
            if (x >> 127) x = -x;
            ks_pair l = x & mask, h = x >> 48;
            low += l*l;
            mid += l*h;
            high += h*h;
        }
    }
    if (order == 1) return ks_mean_round_u128(a, den, dbits, unit, out);
    mid = 2*mid + (low >> 48);
    high += mid >> 48;
    ks_int squares = {{(uint64_t)((low & mask) | (mid << 48)),
                       (uint64_t)(((mid & mask) >> 16) | (high << 32)),
                       (uint64_t)(high >> 32), (uint64_t)(high >> 96)}};
    if (a >> 127) a = -a;
    ks_int aa = ks_mul(ks_extend(a), a, 2);
    return ks_round(ks_difference(ks_times_word(squares, n, 4), aa),
                    den, dbits, 2 * unit, out);
}

/* Overflow-free 18-bit-span short-row kernel (n <= 128, x_i < 2**18):
 *   a < 2**25, b < 2**43, c < 2**61, d < 2**48, h < 2**79.
 *   Signed 128-bit e satisfies |e| < 2**73 << 2**127 and |4*e| < 2**75, while
 *   u = 4*n^2*c - 6*n*a*b + 3*a^3 >= 0 (since 4t^3 - 6t^2 + 3t >= 0 for t >= 0)
 *   satisfies 0 <= u < 2**77 << 2**128. */
static inline int ks_compact(const ks_pair *values, int n, ks_pair variable,
                             int order, int unit, uint64_t den, int dbits,
                             uint64_t left, uint64_t right, double *out)
{
    int shift = ks_ctz64((uint64_t)variable);
    uint64_t mask = (uint64_t)variable >> shift;
    uint64_t a = 0, b = 0, c = 0;
    ks_pair h = 0;
    for (int i = 0; i < n; ++i) {
        uint64_t x = ((uint64_t)values[i] >> shift) & mask;
        uint64_t xx = x * x;
        a += x;
        b += xx;
        c += xx * x;
        if (order == 4) h += (ks_pair)xx * xx;
    }
    uint64_t d = (uint64_t)n * b - a * a;
    __int128 e = (__int128)((ks_pair)n * (ks_pair)n * c)
               - (__int128)((ks_pair)a * (3 * d + a * a));
    if (order == 3) {
        return ks_round(ks_extend((ks_pair)e), den, dbits,
                        3 * (unit + shift), out);
    }
    ks_pair u = (ks_pair)a * (6 * d + a * a) + (ks_pair)(4 * e);
    ks_int f = ks_difference(ks_mul(ks_extend(h), (ks_pair)n * n * n, 2),
                             ks_mul(ks_extend(u), a, 2));
    ks_pair dd = (ks_pair)d * d;
    ks_int dd_i = {{(uint64_t)dd, (uint64_t)(dd >> 64)}};
    return ks_round_diff6(f, left, dd_i, right, den, dbits,
                          4 * (unit + shift), out);
}

/* A finite word uses at most 53 + span bits. The signed sum also
 * needs ceil(log2(n)) bits. Count a window, not its whole backing row. */
static inline int ks_span(int order, size_t n)
{
    if (order == 1) return 74 - (n > 1 ? 64 - ks_clz64(n - 1) : 0);
    return order == 2 ? 42 : 17;
}

/* Align a newly attained same-field displacement run to the requested
 * source starts. The scan retains only its current run, not a tile table. */
static inline size_t ks_run_return(const uint64_t *row, size_t i,
                                   size_t width, size_t stride,
                                   size_t *run, size_t *target, uint64_t *delta)
{
    if (!stride || !i) return 0;
    uint64_t u = row[i-1], v = row[i], d = v-u;
    if (((u^v) >> 52) || !d) {
        *run = 1; *target = 0;
        return 0;
    }
    if (*run > 1 && d == *delta) ++*run;
    else { *run = 2; *target = 0; }
    *delta = d;
    if (*run == width) {
        size_t start = i+1-width, phase = start % stride;
        *target = width + (phase ? stride-phase : 0);
    }
    if (*target && *run >= *target) {
        size_t start = i+1-width;
        if (start) return start+width-stride;
        *target += stride;
    }
    return 0;
}

static inline size_t ks_prefix(const uint64_t *row, size_t n, int span,
                               int kind, int *unit, int *nan_at_end, uint64_t *vary,
                               size_t width, size_t stride, ks_pair *gap, int *highest)
{
    *unit = 0;
    if (!kind) {
        int lo = 2047, hi = 0;
        size_t i = 0, run = 1, target = 0;
        uint64_t displacement = 0;
        if (width && row[0] == row[1] && ((row[0] >> 52) & 2047) != 2047) {
            i = 2;
            while (i < n && row[i] == row[0]) ++i;
            int e = (int)((row[0] >> 52) & 2047);
            if (row[0] << 1) lo = hi = e ? e : 1;
            *vary = 0;
            if (i >= width) {
                *highest = hi;
                *unit = hi ? lo-1075 : 0;
                if (i < n && ((row[i] >> 52) & 2047) == 2047) {
                    *nan_at_end = (row[i] << 12) != 0;
                }
                return i;
            }
        }
        /* For even-order rolling statistics, keep an exact displacement only while
         * the same translation or two-place repetition continues. A
         * failed short prefix feeds its exponent bounds into the normal
         * scan. A complete one settles every start ending inside it. */
        if (width && row[0] != row[1] && ((row[0] >> 52) & 2047) != 2047) {
            uint64_t first = row[0];
            int e = (int)((first >> 52) & 2047);
            if (first << 1) lo = hi = e ? e : 1;
            int alternate = first == row[2];
            ks_pair g = 0;
            *vary = 0;
            i = 1;
            while (i < n) {
                uint64_t u = row[i-1], v = row[i];
                e = (int)((v >> 52) & 2047);
                if (e == 2047) break;
                int lower = lo, upper = hi;
                if (v << 1) {
                    if (!e) e = 1;
                    if (e < lower) lower = e;
                    if (e > upper) upper = e;
                    if (upper - lower > span) break;
                }
                int scale = upper ? lower - 1075 : 0;
                ks_pair delta;
                uint64_t small = u < v ? u : v, large = u < v ? v : u;
                int low = (int)((small >> 52) & 2047);
                int high = (int)((large >> 52) & 2047);
                if (!((u ^ v) >> 63) && high <= low + 1) {
                    /* The exponent step already contributes 2^52.
                     * Across adjacent normal fields only the upper
                     * fraction needs its second copy. Fields 0 and 1
                     * instead share the minimum subnormal spacing. */
                    delta = large - small;
                    if (high != low && low) {
                        delta += large & ((UINT64_C(1) << 52) - 1);
                    }
                    if (delta) delta <<= (low ? low : 1) - lower;
                    if ((u > v) != (u >> 63)) delta = -delta;
                } else {
                    delta = ((v << 1) ? ks_word(v, 0, scale) : 0)
                          - ((u << 1) ? ks_word(u, 0, scale) : 0);
                }
                if (i > 1 && (!g || delta != (g << (lo - lower)))) break;
                g = delta;
                lo = lower;
                hi = upper;
                *vary |= first ^ v;
                ++i;
                if (alternate) {
                    while (i < n && row[i] == row[i-2]) ++i;
                    break;
                }
                /* Once two consecutive words occupy the same field,
                 * each further word difference is on that exact scale. */
                if (!((u ^ v) >> 52)) {
                    while (i < n && !((row[i] ^ v) >> 52)
                           && row[i] - row[i-1] == v - u) ++i;
                    if (i < n && !((row[i] ^ v) >> 52)) break;
                }
            }
            if (i >= width && g) {
                *gap = g;
                *highest = hi;
                *unit = lo - 1075;
                if (i < n && ((row[i] >> 52) & 2047) == 2047) {
                    *nan_at_end = (row[i] << 12) != 0;
                }
                return i;
            }
        }
        /* A common finite sign and exponent already give the grid.
         * Stop comparing words when that evidence ends. If the next
         * word is rejected, the earlier prefix keeps its evidence. */
        if (vary && n && (!i || !(*vary >> 52)) && ((row[0] >> 52) & 2047) != 2047) {
            uint64_t first = row[0], changed = i ? *vary : 0;
            if (!i) i = 1;
            for (; i < n; ++i) {
                uint64_t bits = first ^ row[i];
                if (bits >> 52) break;
                changed |= bits;
                size_t stop = ks_run_return(row, i, width, stride,
                                             &run, &target, &displacement);
                if (stop) { n = i = stop; break; }
            }
            if ((first << 1) || changed) {
                int e = (int)((first >> 52) & 2047);
                lo = hi = e ? e : 1;
            }
            *vary = changed;
        }
        size_t shared = i;
        for (; i < n; ++i) {
            uint64_t w = row[i] << 1;
            int e = (int)(w >> 53);
            if (!w) { run = 1; target = 0; continue; }
            e = e ? e : 1;
            int lower = e < lo ? e : lo, upper = e > hi ? e : hi;
            if (e == 2047 || upper - lower > span) {
                if (nan_at_end) *nan_at_end = e == 2047 && (w << 11) != 0;
                break;
            }
            lo = lower;
            hi = upper;
            size_t stop = ks_run_return(row, i, width, stride,
                                         &run, &target, &displacement);
            if (stop) {
                if (vary) *vary = UINT64_MAX;
                i = stop;
                break;
            }
        }
        if (vary && i != shared) *vary = UINT64_MAX;
        if (highest) *highest = hi;
        *unit = hi ? lo - 1075 : 0;
        return i;
    }
    return n;
}

static inline int ks_grid(const uint64_t *row, size_t n, int order, int kind,
                          int *unit)
{
    return ks_prefix(row, n, ks_span(order, n), kind, unit, NULL, NULL, 0, 0, NULL, NULL) == n;
}

/* Distinct zero words have the same power contributions for this consumer.
 * The source words and their positions remain available at the next slide. */
static inline int ks_same_power_contribution(uint64_t a, uint64_t b)
{
    return a == b || ((a | b) << 1) == 0;
}

static inline int ks_boundary_count(const uint64_t *old, const uint64_t *new,
                                    size_t count, size_t budget)
{
    /* Even the first distinct word needs 2*count-1 comparisons. */
    if (count > budget/2 + (budget & 1)) return 0;
    for (size_t i = 0; i < count; ++i) {
        uint64_t word = old[i];
        size_t j, left = 1, right = 0;
        for (j = 0; j < i; ++j) {
            if (!budget) return 0;
            --budget;
            if (ks_same_power_contribution(old[j], word)) break;
        }
        if (j < i) continue;
        for (j = i+1; j < count; ++j) {
            if (!budget) return 0;
            --budget;
            left += ks_same_power_contribution(old[j], word);
        }
        for (j = 0; j < count; ++j) {
            if (!budget) return 0;
            --budget;
            right += ks_same_power_contribution(new[j], word);
        }
        if (left != right) return 0;
    }
    return 1;
}

/* Return only when the boundaries have matching power contributions.
 * Each matched pair leaves the remaining boundary question unchanged. The
 * unmatched interior can therefore continue directly to the count check;
 * the original source and its positions remain intact for the next slide. */
static __attribute__((noinline)) int
ks_boundary_powers_return(const uint64_t *old, const uint64_t *new,
                          size_t count, size_t budget)
{
    const uint64_t *a = old, *b = new;
    size_t left = count;
    int matched_front = 0;
    if (!budget && left) return 0;
    size_t remaining = budget > SIZE_MAX-count ? SIZE_MAX : budget+count;
    while (left && remaining) {
        --remaining;
        if (ks_same_power_contribution(a[0], b[0])) {
            ++a; ++b; --left; matched_front = 1; continue;
        }
        if (left == 1) return 0;
        /* A matching front has already established an aligned contact.
         * Try its opposite end before crossing to a different pairing. */
        if (matched_front) {
            if (!remaining) break;
            --remaining;
            if (ks_same_power_contribution(a[left-1], b[left-1])) { --left; continue; }
        }
        if (!remaining) break;
        --remaining;
        if (ks_same_power_contribution(a[0], b[left-1])) {
            ++a; --left;
            /* The attained cross-end match already establishes a possible
             * continuation. Consume it until the actual next pair differs;
             * then return to the general unmatched-interior operation. */
            while (left && remaining) {
                --remaining;
                if (!ks_same_power_contribution(a[0], b[left-1])) break;
                ++a; --left;
            }
            continue;
        }
        if (!remaining) break;
        --remaining;
        if (ks_same_power_contribution(a[left-1], b[0])) {
            ++b; --left;
            while (left && remaining) {
                --remaining;
                if (!ks_same_power_contribution(a[left-1], b[0])) break;
                ++b; --left;
            }
            continue;
        }
        if (!matched_front) {
            if (!remaining) break;
            --remaining;
            if (ks_same_power_contribution(a[left-1], b[left-1])) { --left; continue; }
        }
        break;
    }
    return left ? ks_boundary_count(a, b, left, budget) : 1;
}

/* The relation between windows does not inherit the short accumulator's
 * width bound. The reuse result is 0 = separate rows, 1 = translation,
 * 2 = alternation, 3 = supplied zero, 4 = unchanged boundary multiset.
 * Independently retain the relation,
 * signed gap, scale and full source extent, also when its output is zero.
 * Crossing rows continue that exact relation at its attained endpoint. */
static inline size_t ks_long_window_prefix(const uint64_t *data, size_t count,
                                           size_t step, size_t n, int variance,
                                           int *reuse, double *answer,
                                           uint64_t *gap_words, int *unit,
                                           size_t *extent, int *relation,
                                           int *value_bits)
{
    int highest = 2047, nan_at_end = 0;
    uint64_t vary = UINT64_MAX;
    ks_pair gap = 0;
    /* A 53-bit significand plus the exponent spread and a subtraction
     * carry must fit below the signed bit of the existing gap witness.
     * Fourth-power accumulator bounds do not apply to this scan. */
    int spread = (int)(8*sizeof(ks_pair)) - 55;
    size_t span = ks_prefix(data, n + (count-1)*step, spread, 0, unit,
                            &nan_at_end, &vary, n, step, &gap, &highest);
    size_t finite = span < n ? 0 : 1 + (span-n)/step;
    /* This bound belongs to the entire admitted source, not to a chosen
     * first window. Reuse the exponent evidence already obtained above. */
    *value_bits = highest ? highest-1022-*unit : 0;
    *extent = span;
    *relation = gap ? (data[0] == data[2] ? 2 : 1) : 0;
    gap_words[0] = (uint64_t)gap;
    gap_words[1] = (uint64_t)(gap >> 64);
    *reuse = 0;
    if (!finite) {
        /* A rejected adjacent pair belongs jointly to every requested
         * membership up to its actual departure. Those memberships cannot
         * pass this scan's grid or displacement test by being rescanned.
         * Return their existing extent, without a second detector/table. */
        if (span) {
            uint64_t a = data[span-1] << 1, b = data[span] << 1;
            int ea = (int)(a >> 53), eb = (int)(b >> 53);
            int delta = (ea ? ea : 1) - (eb ? eb : 1);
            if (a && b && ea < 2047 && eb < 2047
                    && (delta > spread || delta < -spread)) {
                size_t excluded = 1+(span-1)/step;
                return excluded < count ? excluded : count;
            }
        }
        return 1;
    }
    if (highest && !gap && vary && finite > 1) {
        size_t equal = 1;
        while (equal < finite) {
            const uint64_t *old = data+(equal-1)*step;
            if (!ks_boundary_powers_return(old, old+n, step, n)) break;
            ++equal;
        }
        if (equal > 1) {
            *reuse = 4;
            return equal;
        }
    }
    if (!highest || !vary || (gap && highest <= 752)) {
        *answer = ks_real((uint64_t)(gap && (!variance || data[0] == data[2])) << 63);
        *reuse = 3;
    } else if (gap) {
        *reuse = *relation;
    }
    return finite;
}

static inline ks_pair ks_word(uint64_t w, int kind, int unit)
{
    if (!kind) {
        int e = (int)((w >> 52) & 2047);
        uint64_t hidden = (uint64_t)1 << 52;
        uint64_t m = w & (hidden - 1);
        ks_pair x = e ? ((ks_pair)(m | hidden) << ((e - 1075 - unit) & 127)) : m;
        return (w >> 63) ? -x : x;
    }
    return (ks_pair)w - ((ks_pair)(kind == 1 && w >> 63) << 64);
}

typedef struct {
    ks_pair sum;
    ks_int b, c, h;
} ks_state;

/* Split x at bit 64. Both cross terms are the same product.
 * The middle column needs at most 103 bits for these grid values. */
static inline ks_int ks_square_pair(ks_pair x)
{
    ks_pair lo = (uint64_t)x, hi = x >> 64, low = lo*lo;
    ks_pair middle = (low >> 64) + 2*lo*hi;
    ks_pair high = hi*hi + (middle >> 64);
    ks_int square = {{(uint64_t)low, (uint64_t)middle,
                      (uint64_t)high, (uint64_t)(high >> 64), 0}};
    return square;
}

static inline void ks_update(ks_state *s, ks_pair v, int order, int remove)
{
    s->sum += remove ? -v : v;
    if (order == 1) return;
    int negative = (int)(v >> 127);
    if (negative) v = -v;
    ks_int square = ks_square_pair(v);
    if (remove) s->b = ks_difference(s->b, square);
    else ks_addmul(&s->b, &square, 3, 1, 0);
    if (order == 2) return;
    ks_int cube = ks_mul(square, v, 3);
    if (negative ^ remove) s->c = ks_difference(s->c, cube);
    else ks_addmul(&s->c, &cube, 5, 1, 0);
    if (order == 4) {
        ks_int fourth = ks_mul(cube, v, 4);
        if (remove) s->h = ks_difference(s->h, fourth);
        else ks_addmul(&s->h, &fourth, 5, 1, 0);
    }
}

/* For D < 2^154, the high digit has only 26 bits. Each off-diagonal
 * product occurs twice. Split a*b and b*b before the column additions
 * so that the middle columns cannot overflow 128 bits. */
static inline ks_int ks_square_d(ks_int d)
{
    ks_pair a = d.x[0], b = d.x[1], c = d.x[2];
    ks_pair aa = a*a, ab = a*b, bb = b*b;
    ks_pair m = (aa >> 64) + 2*(ks_pair)(uint64_t)ab;
    ks_pair p = (m >> 64) + 2*(ab >> 64) + (uint64_t)bb + 2*a*c;
    ks_pair q = (p >> 64) + (bb >> 64) + 2*b*c;
    ks_int result = {{(uint64_t)aa, (uint64_t)m, (uint64_t)p,
                      (uint64_t)q, (uint64_t)((q >> 64) + c*c)}};
    return result;
}

/* At n <= 128 and span = 17 (|v_i| < 2**70), 0 <= f < 2**309 and
 * 0 <= dd <= 2**308 fit inside unsigned 320-bit ks_int, while the final
 * linear combination left * f - right * dd (up to 323 bits) is rounded in
 * 6 unsigned 64-bit limbs (384 bits) via ks_round_diff6. */
static inline int ks_emit(const ks_state *state, int n, int order, int unit,
                          uint64_t den, int dbits, uint64_t left, uint64_t right,
                          double *out)
{
    ks_pair sum = state->sum;
    if (order == 1) return ks_round(ks_extend(sum), den, dbits, unit, out);
    ks_int zero = {{0}};
    int reflect = (int)(sum >> 127);
    ks_pair a = reflect ? -sum : sum;
    ks_int aa = ks_square_pair(a);
    /* At order two, 128 squares of 95-bit values can need 197 bits.
     * One square fits three limbs, but the sum needs a fourth. */
    ks_int d = ks_difference(ks_times_word(state->b, n, order == 2 ? 4 : 3), aa);
    if (order == 2) return ks_round(d, den, dbits, 2 * unit, out);
    ks_int c = reflect ? ks_difference(zero, state->c) : state->c;
    if (order == 3) {
        ks_int u = aa;
        ks_addmul(&u, &d, 3, 3, 0);
        ks_int e = ks_difference(ks_times_word(c, (uint64_t)n*n, 5), ks_mul(u, a, 3));
        return ks_round(reflect ? ks_difference(zero, e) : e,
                        den, dbits, 3 * unit, out);
    }
    /* F = n^3 H - a (4 n^2 C - 3 a (2 D + a^2)).
     * Reflect C together with the sum and skip the third numerator. */
    ks_int u = aa;
    ks_addmul(&u, &d, 3, 2, 0);
    ks_int v = ks_difference(ks_times_word(c, (uint64_t)4*n*n, 5), ks_mul(u, 3*a, 3));
    ks_int f = ks_difference(ks_times_word(state->h, (uint64_t)n*n*n, 5), ks_mul(v, a, 5));
    ks_int dd = ks_square_d(d);
    return ks_round_diff6(f, left, dd, right, den, dbits, 4 * unit, out);
}

/* Decode on the carried exact lattice. A lower bit is an extension request,
 * not permission to round. The caller retains the exact state on refusal. */
static inline int ks_contact_value(uint64_t word, ks_pair origin, int unit,
                                    int bound, ks_pair *value)
{
    uint64_t m;
    int sign;
    int e = ks_decode_word64(word, KS_FMT_F64, &m, &sign);
    if (e < 0) return 0;
    int shift = e-1074-unit;
    ks_pair x = 0;
    if (m) {
        if (shift < 0) {
            if (shift <= -64 || ((m >> -shift) << -shift) != m) return 0;
            m >>= -shift;
            shift = 0;
        }
        if (64-ks_clz64(m)+shift > 126) return 0;
        x = (ks_pair)m << shift;
        if (sign < 0) x = -x;
    }
    x -= origin;
    ks_pair magnitude = x >> 127 ? -x : x;
    if (magnitude >> bound) return 0;
    *value = x;
    return 1;
}

/* Continue the existing ks_state; no parallel exception carrier. The
 * seed's fourth power sum certifies its members' bound. Subsequent source
 * replacements are checked on that same lattice before being applied.
 * For L = bit_length(n) and B <= min(70,77-L), |v| < 2^B gives
 * D < n^2*2^(2B) < 2^154 and |F| < 16*n^4*2^(4B) < 2^312.
 * Thus ks_square_d's 26-bit high digit and ks_emit's 320-bit intermediates
 * remain valid. The caller separately proves the denominator fits one word;
 * this also bounds the scalar n^3 and final coefficient products.
 * On an extension request undo only the unfinished replacement step and
 * export the last complete exact state, never reconstructing its row. */
static inline size_t ks_contact_windows(const uint64_t *source, size_t count,
                                         size_t step, int n, size_t inside,
                                         uint64_t *words, int unit, int bound,
                                         int scan_unit, int value_bits,
                                         uint64_t den, int dbits, uint64_t left,
                                         uint64_t right, double *out, int retain)
{
    ks_state state = {0};
    ks_pair origin = 0;
    if (words) {
        state.sum = (ks_pair)words[0] | ((ks_pair)words[1] << 64);
        memcpy(state.b.x, words+2, 5*sizeof(uint64_t));
        memcpy(state.c.x, words+7, 5*sizeof(uint64_t));
        memcpy(state.h.x, words+12, 5*sizeof(uint64_t));
        origin = (ks_pair)words[17] | ((ks_pair)words[18] << 64);
    }
    /* The same source scan supplies the lattice and magnitude. Translate
     * its evidence using the already imported reference, once per interval.
     * Nonzero reference and source each fit below half the admitted bound. */
    if (bound > 0 && scan_unit >= unit
            && value_bits + scan_unit-unit + (origin != 0) <= bound) {
        ks_pair magnitude = origin >> 127 ? -origin : origin;
        if (!(magnitude >> (bound-1))) bound = -bound;
    }
    size_t i = 0;
    for (; i < count; ++i) {
        const uint64_t *old = i ? source+(i-1)*step
                               : (inside > (size_t)n ? source-step : NULL);
        const uint64_t *new = old ? old+n : source+inside;
        size_t amount = old ? step : (size_t)n-inside, j = 0;
        int same = old != NULL;
        int whole_step = old != NULL && amount > 1;
        ks_state before;
        if (whole_step) before = state;
        for (; j < amount; ++j) {
            if (old && old[j] == new[j]) continue;
            ks_pair a = 0, b;
            if (bound < 0) {
                /* The attained interval and retained reference jointly
                 * certify these values. Only the first departures can
                 * precede that interval; they keep their own check. */
                b = ks_word(new[j], 0, unit) - origin;
                if (old) {
                    if (!i && inside > (size_t)n) {
                        if (!ks_contact_value(old[j], origin, unit, -bound, &a)) break;
                    } else a = ks_word(old[j], 0, unit) - origin;
                }
            } else if (!ks_contact_value(new[j], origin, unit, bound, &b)
                || (old && !ks_contact_value(old[j], origin, unit, bound, &a))) break;
            if (old && a == b) continue;
            same = 0;
            if (old) ks_update(&state, a, 4, 1);
            ks_update(&state, b, 4, 0);
        }
        if (j != amount) {
            if (whole_step) state = before;
            else {
                while (j) {
                    --j;
                    if (old && old[j] == new[j]) continue;
                    ks_pair a = 0, b = 0;
                    ks_contact_value(new[j], origin, unit, bound < 0 ? -bound : bound, &b);
                    ks_update(&state, b, 4, 1);
                    if (old) {
                        ks_contact_value(old[j], origin, unit, bound < 0 ? -bound : bound, &a);
                        ks_update(&state, a, 4, 0);
                    }
                }
            }
            break;
        }
        /* The previous output is already present. Equal words or an
         * equal whole-step state preserve it; addresses still advance. */
        if (same || (whole_step && state.sum == before.sum
                && !memcmp(&state.b, &before.b, sizeof(state.b))
                && !memcmp(&state.c, &before.c, sizeof(state.c))
                && !memcmp(&state.h, &before.h, sizeof(state.h))))
            out[i] = out[(ptrdiff_t)i-1];
        else ks_emit(&state, n, 4, unit, den, dbits, left, right, out+i);
    }
    if (retain || i < count) {
        words[0] = (uint64_t)state.sum;
        words[1] = (uint64_t)(state.sum >> 64);
        memcpy(words+2, state.b.x, 5*sizeof(uint64_t));
        memcpy(words+7, state.c.x, 5*sizeof(uint64_t));
        memcpy(words+12, state.h.x, 5*sizeof(uint64_t));
    }
    return i;
}

static inline ks_int ks_collect(ks_pair *columns, int width)
{
    ks_int value = {{0}};
    ks_pair carry = 0;
    for (int i = 0; i < width; ++i) {
        carry += columns[i];
        value.x[i] = (uint64_t)carry;
        carry >>= 64;
    }
    value.x[width] = (uint64_t)carry;
    return value;
}

static inline ks_state ks_word_powers(const ks_pair *values, int n, int order)
{
    ks_pair a = 0, b[2] = {0}, c[3] = {0}, h[4] = {0};
    for (int i = 0; i < n; ++i) {
        uint64_t x = (uint64_t)values[i] ^ ((uint64_t)1 << 63);
        ks_pair square = (ks_pair)x * x;
        uint64_t u = (uint64_t)square, v = (uint64_t)(square >> 64);
        a += x;
        b[0] += u;
        b[1] += v;
        ks_pair p = (ks_pair)u * x, q = (ks_pair)v * x;
        c[0] += (uint64_t)p;
        c[1] += (p >> 64) + (uint64_t)q;
        c[2] += q >> 64;
        if (order == 4) {
            ks_pair l = (ks_pair)u * u, m = (ks_pair)u * v, r = (ks_pair)v * v;
            h[0] += (uint64_t)l;
            h[1] += (l >> 64) + (ks_pair)2 * (uint64_t)m;
            h[2] += 2 * (m >> 64) + (uint64_t)r;
            h[3] += r >> 64;
        }
    }
    ks_state state = {a, ks_collect(b, 2), ks_collect(c, 3), ks_collect(h, 4)};
    return state;
}

static inline ks_pair ks_magnitude(ks_pair x)
{
    return x >> 127 ? -x : x;
}

static inline void ks_three_squares(ks_pair p, ks_pair q, ks_pair r,
                                    uint64_t den, int dbits, int scale, double *out)
{
    /* In base 2^62 all three squares can share one carry pass.
     * Low, middle and high columns fit in 126, 101 and 73 bits. */
    ks_pair mask = ((ks_pair)1 << 62) - 1;
    p = ks_magnitude(p);
    q = ks_magnitude(q);
    r = ks_magnitude(r);
    ks_pair u = p & mask, v = q & mask, w = r & mask;
    p >>= 62;
    q >>= 62;
    r >>= 62;
    ks_pair low = u*u + v*v + w*w;
    ks_pair mid = (low >> 62) + 2*(p*u + q*v + r*w);
    ks_pair high = (mid >> 62) + p*p + q*q + r*r;
    /* Keep the leading two base-2^62 digits. If a digit drops
     * out, the remaining magnitude has at least 63 bits. Even
     * denominator 48 needs only the top 60 plus a sticky bit. */
    ks_pair top;
    if (!high) {
        top = (mid << 62) | (low & mask);
    } else if (high <= mask) {
        top = (high << 62) | (mid & mask) | ((low & mask) != 0);
        scale += 62;
    } else {
        top = high | (((low | mid) & mask) != 0);
        scale += 124;
    }
    ks_mean_round_u128(top, den, dbits, scale, out);
}

/* For four observations, the three ways to split two against two
 * remove the common level. With consecutive signed gaps a,b,c, the
 * contrasts are a+2b+c, a+c, c-a. Their squares add to D, their
 * product times six is E, and F = 3D^2 - 2 sum(contrast^4). */
static inline void ks_four(const uint64_t *data, size_t count, int step,
                           int order, int kind, int unit, uint64_t den,
                           int dbits, uint64_t left, uint64_t right, double *out)
{
    ks_pair x = ks_word(*data++, kind, unit);
    ks_pair a = 0, b = 0, c = 0;
    for (size_t i = 0; i < count; ++i) {
        int same = 0;
        for (int j = i ? step : 3; j; --j) {
            ks_pair y = ks_word(*data++, kind, unit), d = y - x;
            if (i && step == 1 && order == 2) {
                /* The two replacement factors, expressed in the gaps. */
                same = !(a+b+c+d) || !(3*(d-a)+c-b);
            }
            a = b;
            b = c;
            c = d;
            x = y;
        }
        if (same) {
            out[i] = out[i-1];
            continue;
        }
        ks_pair p = a+2*b+c, q = a+c, r = c-a;
        if (order == 3) {
            if (!p || !q || !r) {
                out[i] = 0.0;
                continue;
            }
            ks_int e = ks_mul(ks_extend(ks_magnitude(p)), ks_magnitude(q), 2);
            e = ks_mul(e, 6*ks_magnitude(r), 3);
            if ((p ^ q ^ r) >> 127) {
                ks_int zero = {{0}};
                e = ks_difference(zero, e);
            }
            ks_round(e, den, dbits, 3*unit, out+i);
            continue;
        }
        if (order == 2) {
            ks_three_squares(p, q, r, den, dbits, 2*unit, out+i);
            continue;
        }
        ks_int pp = ks_square_pair(ks_magnitude(p));
        ks_int qq = ks_square_pair(ks_magnitude(q));
        ks_int rr = ks_square_pair(ks_magnitude(r));
        /* Add all three columns before passing the carry once. */
        ks_int d = {{0}};
        ks_pair carry = 0;
        for (int j = 0; j < 4; ++j) {
            carry += (ks_pair)pp.x[j] + qq.x[j] + rr.x[j];
            d.x[j] = (uint64_t)carry;
            carry >>= 64;
        }
        /* At fourth order |contrast| < 2^72. Squares and D fit
         * three limbs, and all fourth powers fit five. */
        ks_int dd = ks_square_d(d), fourth = {{0}};
        pp = ks_square_d(pp);
        qq = ks_square_d(qq);
        rr = ks_square_d(rr);
        carry = 0;
        for (int j = 0; j < 5; ++j) {
            carry += (ks_pair)pp.x[j] + qq.x[j] + rr.x[j];
            fourth.x[j] = (uint64_t)carry;
            carry >>= 64;
        }
        ks_round_diff6(dd, 3*left-right, fourth, 2*left, den, dbits, 4*unit, out+i);
    }
}

/* Two observations need only their gap. For three, a=y-x, b=z-y,
 * 2D=3(a+b)^2+(a-b)^2 and E=(2a+b)(b-a)(a+2b). The grid bounds
 * are 96 bits per gap at order two and 71 at order three. Slide
 * through the shared observations even when the output repeats. */
static inline void ks_gaps(const uint64_t *data, size_t count, int step,
                           int n, int order, int kind, int unit,
                           uint64_t den, int dbits, double *out)
{
    ks_pair x = ks_word(*data++, kind, unit);
    ks_pair a = 0, b = 0, previous = 0, bend = 0;
    for (size_t i = 0; i < count; ++i) {
        for (int j = i ? step : n - 1; j; --j) {
            ks_pair y = ks_word(*data++, kind, unit);
            a = b;
            b = y - x;
            x = y;
        }
        ks_pair r = ks_magnitude(n == 2 ? b : a + b);
        ks_pair t = n == 2 ? 0 : a - b;
        if (order == 2) t = ks_magnitude(t);
        if (i && r == previous && t == bend) {
            out[i] = out[i - 1];
            continue;
        }
        previous = r;
        bend = t;
        if (order == 2) {
            ks_int d = ks_mul(ks_extend(r), r, 2);
            if (n == 3) {
                ks_int v = ks_mul(ks_extend(t), t, 2);
                ks_addmul(&v, &d, 3, 3, 0);
                d = v;
            }
            ks_round(d, den, dbits, 2 * unit - (n == 3), out + i);
        } else {
            ks_pair p = 2*a + b, q = a + 2*b;
            if (!p || !q || !t) {
                out[i] = 0.0;
                continue;
            }
            ks_int e = ks_mul(ks_extend(ks_magnitude(p)), ks_magnitude(q), 2);
            e = ks_mul(e, ks_magnitude(t), 3);
            if ((p ^ q ^ -t) >> 127) {
                ks_int zero = {{0}};
                e = ks_difference(zero, e);
            }
            ks_round(e, den, dbits, 3 * unit, out + i);
        }
    }
}

static inline int ks_short(const uint64_t *row, int n, int order, int kind,
                           uint64_t den, int dbits, uint64_t left,
                           uint64_t right, double *out)
{
    if (order == 1 && kind) {
        return ks_low(row, n, order, kind, 0, den, dbits, out);
    }
    if (order >= 2 && n <= 4) {
        int unit;
        if (!ks_grid(row, (size_t)n, order, kind, &unit)) return 0;
        if (n == 4) ks_four(row, 1, 0, order, kind, unit, den, dbits, left, right, out);
        else ks_gaps(row, 1, 0, n, order, kind, unit, den, dbits, out);
        return 1;
    }
    if (order == 2 && kind && ks_narrow_int(row, n, kind, den, dbits, out)) {
        return 1;
    }
    if (n > 128 && order <= 2) {
        if (order == 2 && !kind && ((row[0] ^ row[n - 1]) >> 32) == 0
                && ((row[0] ^ row[n >> 1]) >> 32) == 0
                && ks_narrow_int(row, n, kind, den, dbits, out)) {
            return 1;
        }
#ifdef KS_HAVE_FIELDS
        if (!kind && fegetround() == FE_TONEAREST) {
            if (order == 2) {
                double shift = 0.0;
                int es = 0;
                if (ks_sample_sterbenz(row, (size_t)n, &shift, &es)
                        && ks_fields_var_shifted(row, n, shift, es, den, dbits, out)) {
                    return 1;
                }
            }
            if (order == 1 ? ks_fields(row, n, 1, den, dbits, out)
                           : ks_fields(row, n, 2, den, dbits, out)) {
                return 1;
            }
            if (order == 2) {
                double shift = 0.0;
                int es = 0;
                if (ks_sterbenz_shift(row, 1, (size_t)n, &shift, &es)
                        && ks_fields_var_shifted(row, n, shift, es, den, dbits, out)) {
                    return 1;
                }
            }
        }
#else
        if (!kind && ks_fields_c17((const uint8_t *)row, 8, n, KS_FMT_F64,
                                   order, den, dbits, out)) {
            return 1;
        }
#endif
        if (order == 2 && !kind && ks_narrow_int(row, n, kind, den, dbits, out)) {
            return 1;
        }
    }
    int unit;
    if (!ks_grid(row, (size_t)n, order, kind, &unit)) return 0;
    if (order <= 2) return ks_low(row, n, order, kind, unit, den, dbits, out);
    ks_pair values[128], common = ~(ks_pair)0, present = 0, range = 0;
    for (int i = 0; i < n; ++i) {
        ks_pair x = ks_word(row[i], kind, unit);
        values[i] = x;
        common &= x;
        present |= x;
        range |= x + ((ks_pair)1 << 63);
    }
    ks_pair variable = present ^ common;
    if (!variable) {
        *out = 0.0;
        return 1;
    }
    if (!(variable >> 64) &&
        ((uint64_t)variable >> ks_ctz64((uint64_t)variable)) < (1u << 18)) {
        return ks_compact(values, n, variable, order, unit, den, dbits,
                          left, right, out);
    }
    ks_state state = {0};
    if (!(range >> 64)) {
        state = ks_word_powers(values, n, order);
    } else {
        for (int i = 0; i < n; ++i) {
            ks_update(&state, values[i] & variable, order, 0);
        }
    }
    return ks_emit(&state, n, order, unit, den, dbits, left, right, out);
}

/* High half of a signed two-word value, extended as an unsigned residue. */
static inline ks_pair ks_signed_high(ks_pair x)
{
    return (x >> 64) | (-(x >> 127) << 64);
}

/* D += delta*factor. Split both factors into an unsigned low word
 * and a signed high word. Accumulate directly in D, including the
 * signed carry from the middle column. With |x| < 2^95 and n <= 128,
 * |delta| < 2^96 and |factor| < 2^104, so |middle| < 2^106.
 * D stays in [0,2^204). Its fifth word remains zero. */
static inline void ks_change(ks_int *d, ks_pair delta, ks_pair factor)
{
    ks_pair a = (uint64_t)delta, b = (uint64_t)factor;
    ks_pair u = ks_signed_high(delta), v = ks_signed_high(factor);
    ks_pair low = d->x[0] + a*b;
    ks_pair middle = d->x[1] + (low >> 64) + a*v + b*u;
    ks_pair high = ks_u128_make(d->x[3], d->x[2]) + u*v + ks_signed_high(middle);
    d->x[0] = (uint64_t)low;
    d->x[1] = (uint64_t)middle;
    d->x[2] = (uint64_t)high;
    d->x[3] = (uint64_t)(high >> 64);
}

static inline void ks_replace(ks_pair *sum, ks_int *d, int n, ks_pair u, ks_pair v)
{
    ks_pair delta = v - u;
    ks_pair next = *sum + delta;
    ks_pair factor = n * (u + v) - *sum - next;
    *sum = next;
    if (delta && factor) ks_change(d, delta, factor);
}

/* A balanced exchange u -> v supplies 2*S' = (n-1)*u + (n+1)*v.
 * Keep those endpoints through any equal replacements. For the next
 * distinct exchange a -> b the bracket is the difference between the
 * required and supplied sums. Only a departure needs the sum again. */
static size_t ks_balanced(const uint64_t *data, size_t i, size_t count,
                          int n, int kind, int unit, ks_pair u, ks_pair v,
                          ks_pair *sum, ks_int *d, double *out)
{
    for (;;) {
        out[i] = out[i-1];
        if (++i == count) return i;
        uint64_t x = data[i-1], y = data[i-1+n];
        if (x == y) continue;
        ks_pair a = ks_word(x, kind, unit), b = ks_word(y, kind, unit);
        if (a == b) continue;
        ks_pair l = a-v, r = b-u;
        ks_pair factor = n*(l+r) + (l-r);
        if (factor) {
            ks_change(d, b-a, factor);
            /* Exact signed half, including negative odd sums. */
            ks_pair twice = (n-1)*a + (n+1)*b - factor;
            *sum = (twice >> 1) | (twice & ((ks_pair)1 << 127));
            return i;
        }
        u = a;
        v = b;
    }
}

/* The original addresses still supply the outgoing labels. Only the
 * difference of the two boundary populations affects the next index.
 * Commit that change after checking the whole incoming block. */
static size_t ks_levels(const uint64_t *data, size_t count, int step,
                        int n, int order, int kind, int unit, uint64_t den,
                        int dbits, uint64_t left, uint64_t right, double *out,
                        ks_pair *last_sum)
{
    uint64_t low = data[0], other = low;
    double values[129];
    /* Finite inputs can give infinity, but never a NaN here. */
    memset(values, 0xff, (n+1)*sizeof(*values));
    ks_pair x = ks_word(low, kind, unit), gap = 0;
    ks_int power = {{0}};
    int c = 0;
    for (size_t i = 0; i < count; ++i) {
        int next = c;
        const uint64_t *row = data + i*(size_t)step;
        for (int j = i ? n-step : 0; j < n; ++j) {
            uint64_t w = row[j];
            if ((w != low) & (w != other)) {
                if (other != low) {
                    if (order == 1 && i) *last_sum = n*x + c*gap;
                    return i;
                }
                other = w;
                gap = ks_word(w, kind, unit) - x;
                if (order >= 2) {
                    ks_pair g = ks_magnitude(gap);
                    power = ks_square_pair(g);
                    /* Higher orders have |gap| < 2^71. */
                    if (order >= 3) power = ks_mul(power, g, 3);
                    if (order == 4) power = ks_mul(power, g, 4);
                }
            }
            next += (w != low) - (i && row[j-n] != low);
        }
        c = next;
        if (values[c] != values[c]) {
            uint64_t p = (uint64_t)c*(n-c);
            if (order == 1) {
                ks_mean_round_u128(n*x + c*gap, den, dbits, unit, values+c);
            } else if (!p || !gap) {
                values[c] = 0.0;
            } else if (order == 2) {
                ks_round(ks_times_word(power, p, 3), den, dbits, 2*unit, values+c);
            } else if (order == 3) {
                ks_int e = ks_times_word(power, p*abs(n-2*c), 4);
                if ((gap >> 127) != (c > n-c)) {
                    ks_int zero = {{0}};
                    e = ks_difference(zero, e);
                }
                ks_round(e, den, dbits, 3*unit, values+c);
            } else {
                ks_round_diff6(power, left*p*(n*n-3*p), power, right*p*p,
                               den, dbits, 4*unit, values+c);
            }
            if (!(order & 1)) values[n-c] = values[c];
            /* Only the nonzero exact odd statistic reverses sign.
             * A rounded zero may be signed after underflow. */
            if (order == 3 && c != n-c) {
                values[n-c] = p && gap ? -values[c] : 0.0;
            }
        }
        out[i] = values[c];
    }
    return count;
}

/* At most two requested windows contain a given position. The suffix
 * shared with the next row is disjoint from the preceding overlap.
 * For orders 3 and 4 form its powers only once. Identical boundaries
 * let us bypass the entire row, but move the next overlap as well. */
static void ks_disjoint(const uint64_t *data, size_t count, int step,
                        int n, int order, int kind, int unit, uint64_t den,
                        int dbits, uint64_t left, uint64_t right, double *out)
{
    ks_state shared = {0};
    int start = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t *row = data + i*(size_t)step;
        if (i && !memcmp(row-step, row+n-step, (size_t)step*sizeof(*row))) {
            out[i] = out[i-1];
            start = 0;
            continue;
        }
        if (order == 2) {
            ks_low(row, n, order, kind, unit, den, dbits, out+i);
            continue;
        }
        if (order == 1) {
            ks_pair total = start ? shared.sum : 0;
            for (int j = start; j < step; ++j) total += ks_word(row[j], kind, unit);
            shared.sum = 0;
            for (int j = step; j < n; ++j) shared.sum += ks_word(row[j], kind, unit);
            ks_mean_round_u128(total + shared.sum, den, dbits, unit, out+i);
        } else {
            ks_state local = start ? shared : (ks_state){0};
            for (int j = start; j < step; ++j) {
                ks_pair v = ks_word(row[j], kind, unit);
                if (v) ks_update(&local, v, order, 0);
            }
            shared = (ks_state){0};
            for (int j = step; j < n; ++j) {
                ks_pair v = ks_word(row[j], kind, unit);
                if (v) ks_update(&shared, v, order, 0);
            }
            local.sum += shared.sum;
            ks_addmul(&local.b, &shared.b, 3, 1, 0);
            ks_addmul(&local.c, &shared.c, 5, 1, 0);
            if (order == 4) ks_addmul(&local.h, &shared.h, 5, 1, 0);
            ks_emit(&local, n, order, unit, den, dbits, left, right, out+i);
        }
        start = n-step;
    }
}

static inline size_t ks_windows(const uint64_t *data, size_t count, int step,
                                int n, int order, int kind, uint64_t den,
                                int dbits, uint64_t left, uint64_t right,
                                double *out)
{
    int unit, highest = 2047, nan_at_end = 0;
    uint64_t vary = UINT64_MAX;
    ks_pair gap = 0;
    size_t span = ks_prefix(data, (size_t)n + (count - 1) * (size_t)step,
                            ks_span(order, (size_t)n), kind, &unit, &nan_at_end, &vary,
                            (order == 2 || order == 4) && n >= 4 ? (size_t)n : 0,
                            order == 4 ? (size_t)step : 0, &gap, &highest);
    /* Finish all windows ending before span. If span is a NaN, every
     * subsequent start through span contains it. Consume those outputs
     * now, without searching the same prefix again. */
    size_t finite = span < (size_t)n ? 0 : 1 + (span - (size_t)n) / (size_t)step;
    size_t covered = finite;
    if (nan_at_end) {
        covered = 1 + span / (size_t)step;
        if (covered > count) covered = count;
        for (size_t i = finite; i < covered; ++i) {
            out[i] = ks_real(UINT64_C(0x7ff8000000000000));
        }
    }
    if (!finite) return covered;
    /* |x| < 2^(highest-1022). Sample variance is at most twice
     * max |x|^2. At or below half a subnormal both outputs are +0.
     * Use the admitted extent only, leaving rejected words untouched. */
    if (order == 2 && highest <= 484) {
        memset(out, 0, finite*sizeof(*out));
        return covered;
    }
    if (gap) {
        /* This prefix already certifies every included window as a
         * translation of the first, or a two-level reflection. Both
         * even-order consumers therefore have one exact return. */
        uint64_t nn = (uint64_t)n * n;
        gap = ks_magnitude(gap);
        if (order == 4) {
            int cumulant = left == (uint64_t)n+1;
            int alternate = data[0] == data[2];
            if (highest <= 752) {
                /* For these whole windows, |result| <16*max|x|^4.
                 * The existing extent makes that <2^-1075 here.
                 * These nonconstant families also supply the sign
                 * before any power, division or normalization. */
                *out = ks_real((uint64_t)(cumulant || alternate) << 63);
            } else if (alternate) {
                ks_int power = ks_square_d(ks_square_pair(gap));
                uint64_t p = (uint64_t)(n/2) * (n-n/2);
                ks_round_diff6(power, left*p*(nn-3*p), power, right*p*p,
                               den, dbits, 4*unit, out);
            } else {
                /* For x_j=a+j*g, exact centered moments give
                 * k4=-n^2*(n+1)^2*g^4/120 and
                 * var(k2)=n*(n+1)*(2*n+3)*g^4/360. */
                ks_int power = ks_square_d(ks_square_pair(gap));
                uint64_t factor = cumulant ? nn*(n+1)*(n+1)
                                           : (uint64_t)n*(n+1)*(2*n+3);
                power = ks_times_word(power, factor, 5);
                if (cumulant) {
                    ks_int zero = {{0}};
                    power = ks_difference(zero, power);
                }
                ks_round(power, cumulant ? 120 : 360,
                         cumulant ? 7 : 9, 4*unit, out);
            }
        } else {
            /* |gap| < 2^96 and factor < 2^25 for n <= 128. */
            uint64_t factor = data[0] == data[2] ? nn / 4 : nn * (nn - 1) / 12;
            ks_round(ks_mul(ks_extend(gap), gap * factor, 2), den, dbits, 2 * unit, out);
        }
        for (size_t i = 1; i < finite; ++i) out[i] = out[0];
        return covered;
    }
    /* Compare all admitted words, including both encodings of zero. */
    if (!vary) {
        double value = order == 1 && (data[0] << 1) ? ks_real(data[0]) : 0.0;
        for (size_t i = 0; i < finite; ++i) out[i] = value;
        return covered;
    }
    int raw = !(vary >> 52);
    ks_pair sum = 0;
    int resume = 0;
    /* Three distinct first words already exclude a two-level run. */
    if (n > 4 && finite > 1 &&
        (data[0] == data[1] || data[0] == data[2] || data[1] == data[2])) {
        size_t done = ks_levels(data, finite, step, n, order, kind, unit,
                                den, dbits, left, right, out, &sum);
        if (done == finite) return covered;
        /* On a third level the previous population still supplies
         * the exact sum. Continue at that boundary without reloading. */
        if (order == 1 && done) {
            --done;
            resume = 1;
        }
        data += done*(size_t)step;
        out += done;
        finite -= done;
    }
    if (n > 4 && 2*step >= n && !resume) {
        ks_disjoint(data, finite, step, n, order, kind, unit, den, dbits, left, right, out);
        return covered;
    }
    if (order == 1) {
        /* The net boundary sum can vanish even if every pair differs.
         * The address of the next boundary still advances in that case. */
        if (!resume) {
            for (int j = 0; j < n; ++j) sum += ks_word(data[j], kind, unit);
            ks_mean_round_u128(sum, den, dbits, unit, out);
        }
        if (step == 1 && !raw) {
            for (size_t i = 1; i < finite; ++i) {
                uint64_t u = data[i - 1], v = data[i - 1 + n];
                ks_pair delta = u == v ? 0 : ks_word(v, kind, unit)
                                              - ks_word(u, kind, unit);
                if (!delta) out[i] = out[i - 1];
                else {
                    sum += delta;
                    ks_mean_round_u128(sum, den, dbits, unit, out + i);
                }
            }
            return covered;
        }
        for (size_t i = 1; i < finite; ++i) {
            const uint64_t *old = data + (i - 1) * (size_t)step;
            ks_pair delta = 0;
            for (int j = 0; j < step; ++j) {
                uint64_t u = old[j], v = old[n + j];
                if (u == v) continue;
                if (raw) delta += (ks_pair)v - u;
                else delta += ks_word(v, kind, unit) - ks_word(u, kind, unit);
            }
            if (raw && data[0] >> 63) delta = -delta;
            if (!delta) out[i] = out[i - 1];
            else {
                sum += delta;
                ks_mean_round_u128(sum, den, dbits, unit, out + i);
            }
        }
        return covered;
    }
    /* With a common sign and exponent the raw words differ from grid
     * values by translation and possibly reflection. A negative field
     * at odd order needs its original orientation. */
    if (raw && (order % 2 == 0 || !(data[0] >> 63))) kind = 2;
    if (n == 4) {
        ks_four(data, finite, step, order, kind, unit, den, dbits, left, right, out);
        return covered;
    }
    if (n <= 3) {
        ks_gaps(data, finite, step, n, order, kind, unit, den, dbits, out);
        return covered;
    }
    if (order == 2) {
        /* Fill an initially zero row using the same replacement law.
         * Only the final D of a whole step controls output reuse. */
        ks_int d = {{0}};
        for (int j = 0; j < n; ++j) {
            ks_replace(&sum, &d, n, 0, ks_word(data[j], kind, unit));
        }
        ks_round(d, den, dbits, 2 * unit, out);
        if (step == 1) {
            for (size_t i = 1; i < finite; ++i) {
                uint64_t u = data[i - 1], v = data[i - 1 + n];
                if (u == v) {
                    out[i] = out[i - 1];
                    continue;
                }
                ks_pair a = ks_word(u, kind, unit), b = ks_word(v, kind, unit);
                ks_pair delta = b-a, factor = n*(a+b) - 2*sum - delta;
                if (!delta) {
                    out[i] = out[i-1];
                    continue;
                }
                if (!factor) {
                    i = ks_balanced(data, i, finite, n, kind, unit, a, b, &sum, &d, out);
                    if (i == finite) break;
                } else {
                    sum += delta;
                    ks_change(&d, delta, factor);
                }
                ks_round(d, den, dbits, 2 * unit, out+i);
            }
            return covered;
        }
        for (size_t i = 1; i < finite; ++i) {
            const uint64_t *old = data + (i - 1) * (size_t)step;
            /* Several nonzero products can cancel over a longer step. */
            ks_int before = d;
            for (int j = 0; j < step; ++j) {
                uint64_t u = old[j], v = old[n + j];
                if (u != v) {
                    ks_replace(&sum, &d, n, ks_word(u, kind, unit),
                               ks_word(v, kind, unit));
                }
            }
            if (!memcmp(before.x, d.x, sizeof(d.x))) out[i] = out[i - 1];
            else ks_round(d, den, dbits, 2 * unit, out + i);
        }
        return covered;
    }
    ks_state state = {0};
    for (int j = 0; j < n; ++j) ks_update(&state, ks_word(data[j], kind, unit), order, 0);
    ks_emit(&state, n, order, unit, den, dbits, left, right, out);
    for (size_t i = 1; i < finite; ++i) {
        const uint64_t *old = data + (i - 1) * (size_t)step;
        /* For one replacement, equality of the exact sums forces
         * equality of the replaced values. Otherwise compare all
         * requested powers on this same grid. */
        int same = 1;
        ks_state before;
        if (step > 1) before = state;
        for (int j = 0; j < step; ++j) {
            uint64_t u = old[j], v = old[n + j];
            if (u == v) continue;
            ks_pair a = ks_word(u, kind, unit), b = ks_word(v, kind, unit);
            if (a == b) continue;
            same = 0;
            ks_update(&state, a, order, 1);
            ks_update(&state, b, order, 0);
        }
        if (!same && step > 1) {
            same = before.sum == state.sum
                && !memcmp(before.b.x, state.b.x, sizeof(state.b.x))
                && !memcmp(before.c.x, state.c.x, sizeof(state.c.x))
                && (order < 4 || !memcmp(before.h.x, state.h.x, sizeof(state.h.x)));
        }
        if (same) out[i] = out[i - 1];
        else ks_emit(&state, n, order, unit, den, dbits, left, right, out+i);
    }
    return covered;
}
#else
/* Portable fallback (MSVC / -DKSTAT_PORTABLE): order-1/2 float uses
 * ks_fields_c17; higher orders and integers use portable ks_high, ks_enclose,
 * ks_translated, ks_count_few, and _wide_row. */
static inline int ks_boundary_powers_return(const uint64_t *old, const uint64_t *new,
                                            size_t count, size_t budget)
{
    (void)old; (void)new; (void)count; (void)budget;
    return 0;
}

static inline size_t ks_long_window_prefix(const uint64_t *data, size_t count,
                                           size_t step, size_t n, int variance,
                                           int *reuse, double *answer,
                                           uint64_t *gap_words, int *unit,
                                           size_t *extent, int *relation,
                                           int *value_bits)
{
    (void)data; (void)step; (void)n; (void)variance; (void)answer;
    *reuse = *unit = *relation = 0;
    *value_bits = 2048;
    *extent = 0;
    gap_words[0] = gap_words[1] = 0;
    return count;
}

static inline size_t ks_contact_windows(const uint64_t *source, size_t count,
                                         size_t step, int n, size_t inside,
                                         uint64_t *words, int unit, int bound,
                                         int scan_unit, int value_bits,
                                         uint64_t den, int dbits, uint64_t left,
                                         uint64_t right, double *out, int retain)
{
    (void)source; (void)count; (void)step; (void)n; (void)inside; (void)words;
    (void)unit; (void)bound; (void)den; (void)dbits; (void)left; (void)right; (void)out;
    (void)retain; (void)scan_unit; (void)value_bits;
    return 0;
}

static inline int ks_short(const uint64_t *row, int n, int order, int kind,
                           uint64_t den, int dbits, uint64_t left,
                           uint64_t right, double *out)
{
    (void)left; (void)right;
    if (!kind && order <= 2 && n < (1 << 21)) {
        return ks_fields_c17((const uint8_t *)row, 8, n, KS_FMT_F64,
                             order, den, dbits, out);
    }
    return 0;
}

static inline size_t ks_windows(const uint64_t *data, size_t count, int step,
                                int n, int order, int kind, uint64_t den,
                                int dbits, uint64_t left, uint64_t right,
                                double *out)
{
    (void)data; (void)count; (void)step; (void)n; (void)order; (void)kind;
    (void)den; (void)dbits; (void)left; (void)right; (void)out;
    return 0;
}

static inline int ks_cube_grid(const uint64_t *row, size_t stride, size_t n,
                               int e, double shift, uint64_t *words)
{
    (void)row; (void)stride; (void)n; (void)e; (void)shift; (void)words;
    return 0;
}

static inline size_t ks_mean_batch(const uint64_t *data, size_t count, int n,
                                int columns, int kind, double *out)
{
    (void)data; (void)count; (void)n; (void)columns; (void)kind; (void)out;
    return 0;
}

static inline void ks_widen_f32(const uint32_t *src, uint64_t *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) dst[i] = ks_f32_to_f64_bits(src[i]);
}

static inline void ks_widen_f16(const uint16_t *src, uint64_t *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) dst[i] = ks_f16_to_f64_bits(src[i]);
}

static inline int ks_fields_narrow(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                   int is_f16, int n, int order, uint64_t den,
                                   int dbits, double *out)
{
    return ks_fields_c17(row_ptr, byte_stride, n,
                         is_f16 ? KS_FMT_F16 : KS_FMT_F32,
                         order, den, dbits, out);
}

static inline int ks_fields_narrow_result(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                          int is_f16, int n, int order, uint64_t den,
                                          int dbits, double *out, uint64_t *target)
{
    return ks_fields_c17_result(row_ptr, byte_stride, n,
                                is_f16 ? KS_FMT_F16 : KS_FMT_F32,
                                order, den, dbits, out, target);
}
#endif

#endif
