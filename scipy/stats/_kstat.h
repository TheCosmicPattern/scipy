/* Portable C17 exact exponent-bin accumulator and certified order-1/2 kernels
 * for scipy.stats.kstat / kstatvar (Stage 1).
 *
 * - Unified dtype encoding (`enum ks_fmt`) shared across Cython and C17.
 * - Zero SIMD intrinsics and zero mandatory 128-bit compiler extensions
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

static inline uint64_t ks_f32_to_f64_bits(uint32_t u)
{
    uint64_t sign = (uint64_t)(u >> 31) << 63;
    uint32_t exp = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if (exp == 0xffu) {
        return sign | ((uint64_t)0x7ffu << 52) | ((uint64_t)frac << 29);
    }
    if (exp == 0u) {
        if (frac == 0u) {
            return sign;
        }
        int shift = 0;
        while (!(frac & 0x800000u)) {
            frac <<= 1;
            ++shift;
        }
        uint64_t sig = (uint64_t)(frac & 0x7fffffu);
        uint64_t e64 = (uint64_t)(1023 - 126 - shift);
        return sign | (e64 << 52) | (sig << 29);
    }
    return sign | ((uint64_t)(exp + (1023 - 127)) << 52) | ((uint64_t)frac << 29);
}

static inline uint64_t ks_f16_to_f64_bits(uint16_t u)
{
    uint64_t sign = (uint64_t)(u >> 15) << 63;
    uint32_t exp = (u >> 10) & 0x1fu;
    uint32_t frac = u & 0x3ffu;
    if (exp == 0x1fu) {
        return sign | ((uint64_t)0x7ffu << 52) | ((uint64_t)frac << 42);
    }
    if (exp == 0u) {
        if (frac == 0u) {
            return sign;
        }
        int shift = 0;
        while (!(frac & 0x400u)) {
            frac <<= 1;
            ++shift;
        }
        uint64_t sig = (uint64_t)(frac & 0x3ffu);
        uint64_t e64 = (uint64_t)(1023 - 14 - shift);
        return sign | (e64 << 52) | (sig << 42);
    }
    return sign | ((uint64_t)(exp + (1023 - 15)) << 52) | ((uint64_t)frac << 42);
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

static inline ks_int ks_mul(ks_int a, ks_u128 b, int len)
{
    ks_int r = {{0}};
    ks_addmul(&r, &a, len, ks_u128_lo(b), 0);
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

static inline int ks_finish(ks_u128 p, uint64_t tail, uint64_t den,
                            int dbits, int scale, int neg, double *out)
{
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
    /* q has 54 or 55 bits. At the bottom of the normal range the
     * rounding grid stops shrinking: use units of 2^-1074 directly.
     * The largest shift here is 55. Round once, retaining the remainder
     * and every discarded quotient bit even at half a subnormal. */
    uint64_t sign = (uint64_t)neg << 63;
    if (exponent < -1075 || exponent > 1023) {
        *out = ks_real(sign | (exponent > 1023 ? UINT64_C(0x7ff0000000000000) : 0));
        return 1;
    }
    if (exponent < -1022) {
        guard += -1022 - exponent;
        exponent = -1022;
    }
    uint64_t half = (q >> (guard - 1)) & 1;
    uint64_t sticky = tail | rem | (q & ((UINT64_C(1) << (guard - 1)) - 1));
    q >>= guard;
    q += half && (sticky || (q & 1));
    /* A carry can produce the first normal or infinity. Exact zero
     * returned earlier. A nonzero value rounding to zero keeps its sign. */
    uint64_t result = sign | (((uint64_t)(exponent + 1022) << 52) + q);
    *out = ks_real(result);
    return 1;
}

static inline int ks_round(ks_int a, uint64_t den, int dbits, int scale,
                           double *out)
{
    int neg = (int)(a.x[4] >> 63);
    if (neg) {
        ks_int zero = {{0}};
        a = ks_difference(zero, a);
    }
    int top = 4;
    while (top >= 0 && !a.x[top]) --top;
    if (top < 0) {
        *out = 0.0;
        return 1;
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
    return ks_finish(p, tail, den, dbits, scale + cut, neg, out);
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
    int step = n > 64 ? (n >> 6) : 1;
    for (int idx = step; idx < n - 1; idx += step) {
        uint64_t w;
        memcpy(&w, row_ptr + (ptrdiff_t)idx * byte_stride, 8);
        if (((w >> 52) & 2047) == 2047) return 0;
        double x = ks_real(w);
        if (x < smin) smin = x;
        if (x > smax) smax = x;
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

/* Portable C17 certified order-1/2 path across float64, float32, and float16
 * for all n >= order (n < 2**21), arbitrary positive byte_stride, and O(1)
 * stack scratch. Includes pure-C17 Sterbenz shift for order-2 float64 and a
 * pure-C17 single-field exact float32 mean loop (auto-vectorized on GCC,
 * Clang, and MSVC without SIMD intrinsics). */
static inline int ks_fields_c17(const uint8_t *row_ptr, ptrdiff_t byte_stride,
                                int n, int fmt_code, int order, uint64_t den,
                                int dbits, double *out)
{
#if defined(__FAST_MATH__)
    (void)row_ptr; (void)byte_stride; (void)n; (void)fmt_code;
    (void)order; (void)den; (void)dbits; (void)out;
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
        size_t samples = n >= 8192 ? 256u : 64u;
        size_t step = n >= 8192 ? ((size_t)n >> 8) : ((size_t)n >> 6);
        for (size_t i = 0; i < samples - 1; ++i) {
            uint64_t w = ks_decode_fword(
                row_ptr + (ptrdiff_t)(i * step) * byte_stride, fmt_code) << 1;
            if (w > peak) peak = w;
        }
        uint64_t wl = ks_decode_fword(
            row_ptr + (ptrdiff_t)(n - 1) * byte_stride, fmt_code) << 1;
        if (wl > peak) peak = wl;
        if (!peak) {
            exact_peak = 1;
            for (int i = 0; i < n; ++i) {
                uint64_t w = ks_decode_fword(
                    row_ptr + (ptrdiff_t)i * byte_stride, fmt_code) << 1;
                if (w > peak) peak = w;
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
        if (ok_direct && ks_mean_round_u128(total_sum, den, dbits, e - 50, out)) {
            ks_restore_speculative_fp(prior_fp);
            return 1;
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
        for (int i = 0; i < len; ++i) {
            uint64_t w = buf[i];
            bad |= w - base;
            double x = ks_real(w);
            double hi = h + x;
            a += ks_bits(hi);
            b += ks_bits((hl - hi) + x);
        }
        if (bad & ((uint64_t)0x7e0 << 52)) {
            uint64_t block_peak = 0;
            for (int i = 0; i < len; ++i) {
                uint64_t aw = buf[i] & (UINT64_MAX >> 1);
                if (aw > block_peak) block_peak = aw;
                tails += (aw != 0) & (aw < base);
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
            double other;
            ks_u128 two_sum = ks_u128_shl(sum, 1);
            ks_u128 t128 = ks_u128_from64((uint64_t)tails);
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

#endif
