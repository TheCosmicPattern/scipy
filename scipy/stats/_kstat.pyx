# Thin Cython dispatch & exact big-integer rational evaluation layer for
# scipy.stats.kstat (orders 1..4) and kstatvar (orders 1..2).
#
# All input decoding, exponent-bin accumulation, and C17 certified order-1/2
# reductions live in pure C17 (`_kstat.h`). This module exports only `_kstat`.
cimport cython
from libc.stddef cimport ptrdiff_t, size_t
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.string cimport memcpy
import numpy as np
cimport numpy as cnp

cnp.import_array()

cdef extern from "_kstat.h" nogil:
    enum ks_fmt:
        KS_FMT_F64
        KS_FMT_F32
        KS_FMT_F16
        KS_FMT_I64
        KS_FMT_U64
        KS_FMT_I32
        KS_FMT_U32
        KS_FMT_I16
        KS_FMT_U16
        KS_FMT_I8
        KS_FMT_U8
        KS_FMT_BOOL
    enum:
        KS_BINS
        KS_BLOCK
    int ks_midpoint(double, int) noexcept
    double ks_bits_to_f64(uint64_t) noexcept
    uint32_t ks_f64_to_f32_rne(double) noexcept
    uint16_t ks_f64_to_f16_rne(double) noexcept
    int ks_sums_block_c17(const uint8_t *, ptrdiff_t, size_t, int, int,
                          int64_t *, int *, int *, int *, int *) noexcept
    uint64_t ks_nonfinite_bits_c17(const uint8_t *, ptrdiff_t, size_t,
                                   int, int, int, int *) noexcept
    int ks_fields_c17(const uint8_t *, ptrdiff_t, int, int, int,
                      uint64_t, int, double *) noexcept


cdef inline uint64_t _narrow_bits(double val, int out_bits) noexcept nogil:
    cdef uint64_t u
    if out_bits == 16:
        return <uint64_t>ks_f64_to_f16_rne(val)
    if out_bits == 32:
        return <uint64_t>ks_f64_to_f32_rne(val)
    memcpy(&u, &val, 8)
    return u


cdef uint64_t _ratio_bits_params(object num, object den, int scale,
                                 int p, int emin, int emax) except *:
    # Direct pure-integer IEEE-754 RN-even encoder for (p, emin=1-emax, emax).
    cdef int bias = emax, fbits = p - 1, neg = 0, ebits = 0
    cdef uint64_t exp_max = <uint64_t>(2 * emax + 1), tmp = exp_max
    while tmp:
        ebits += 1
        tmp >>= 1
    cdef int sign_shift = ebits + fbits
    if den < 0:
        num = -num
        den = -den
    if num == 0:
        return 0
    if num < 0:
        neg = 1
        num = -num
    if scale > 0:
        den <<= scale
    elif scale < 0:
        num <<= -scale
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    if e > emax:
        return ((<uint64_t>neg) << sign_shift) | (exp_max << fbits)
    if e < emin - p:
        return (<uint64_t>neg) << sign_shift
    shift = e - fbits if e >= emin else emin - fbits
    if shift >= 0:
        d2 = den << shift
        q, rem = divmod(num, d2)
    else:
        d2 = den
        q, rem = divmod(num << (-shift), d2)
    two_rem = rem << 1
    if two_rem > d2 or (two_rem == d2 and (q & 1)):
        q += 1
    if e < emin:
        return ((<uint64_t>neg) << sign_shift) | (<uint64_t>q)
    if q == (<uint64_t>1 << p):
        q = 0
        e += 1
        if e > emax:
            return ((<uint64_t>neg) << sign_shift) | (exp_max << fbits)
    return (((<uint64_t>neg) << sign_shift)
            | ((<uint64_t>(e + bias)) << fbits)
            | (<uint64_t>q & ((<uint64_t>1 << fbits) - 1)))


cdef inline uint64_t _ratio_bits(object num, object den, int scale,
                                 int out_bits) except *:
    if out_bits == 16:
        return _ratio_bits_params(num, den, scale, 11, -14, 15)
    if out_bits == 32:
        return _ratio_bits_params(num, den, scale, 24, -126, 127)
    return _ratio_bits_params(num, den, scale, 53, -1022, 1023)


cdef object _evaluate(object sums, object n, object scale, bint variance,
                      int out_bits=64):
    if len(sums) == 1:
        return _ratio_bits(sums[0], n, scale, out_bits)
    a, b = sums[0], sums[1]
    den = n * (n - 1)
    if len(sums) == 2:
        num = n * b - a * a
        if variance:
            den *= n
    elif len(sums) == 3:
        num = n * n * sums[2] - 3 * n * a * b + 2 * a**3
        den *= n - 2
    else:
        c, h = sums[2], sums[3]
        aa = a * a
        d = n * b - aa
        f = n**3 * h - 4 * n * n * a * c + 3 * aa * (2 * d + aa)
        den *= n * (n - 2) * (n - 3)
        if variance:
            num = (n - 1)**2 * f - (n * n - 3) * d * d
            den *= n * (n - 1)
        else:
            num = (n + 1) * f - 3 * (n - 1) * d * d
    return _ratio_bits(num, den, scale * len(sums), out_bits)


cdef double _bool_two_level(object c, object n, int order,
                            bint variance) except *:
    if order == 1:
        return ks_bits_to_f64(_ratio_bits(c, n, 0, 64))
    if c == 0 or c == n:
        return 0.0
    p = c * (n - c)
    den = n * (n - 1)
    if order == 2:
        return ks_bits_to_f64(_ratio_bits(p, n * den if variance else den, 0, 64))
    d = n - 2 * c
    den *= n - 2
    if order == 3:
        return ks_bits_to_f64(_ratio_bits(p * d, den, 0, 64))
    den *= n - 3
    if variance:
        factor = (2 * n - 3) * d * d - n * (n - 2)
        den *= 2 * n * (n - 1)
    else:
        factor = n * (n + 1) - 6 * p
    return ks_bits_to_f64(_ratio_bits(p * factor, den, 0, 64))


cdef uint64_t _wide_row(const uint8_t *row_ptr, Py_ssize_t byte_stride,
                        Py_ssize_t n, int fmt_code, int order,
                        bint variance, int out_bits) except *:
    cdef int64_t bins[10 * KS_BINS]
    cdef Py_ssize_t start, count, offset
    cdef int scale, common
    cdef object total
    cdef int status, nbins = 0, unit = 0, first = 0, last = 0, limbs_k, k, j, warn_inv = 0
    cdef uint64_t nf_bits
    sums = None
    for start in range(0, n, KS_BLOCK):
        count = n - start
        if count > KS_BLOCK:
            count = KS_BLOCK
        with nogil:
            status = ks_sums_block_c17(row_ptr + start * byte_stride,
                                       byte_stride, <size_t>count, fmt_code,
                                       order, bins, &nbins, &unit,
                                       &first, &last)
        if status < 0:
            with nogil:
                nf_bits = ks_nonfinite_bits_c17(row_ptr, byte_stride, <size_t>n,
                                                fmt_code, order, out_bits,
                                                &warn_inv)
            if warn_inv:
                np.float64(np.inf) - np.float64(np.inf)
            return nf_bits
        if status == 0:
            continue
        if sums is None:
            sums = [0] * order
            scale = unit
        common = max(scale, unit)
        offset = 0
        for k in range(1, order + 1):
            if fmt_code == KS_FMT_F16:
                limbs_k = 1 if k <= 2 else 2
            elif fmt_code == KS_FMT_F32:
                limbs_k = 1 if k == 1 else (2 if k == 2 else 3)
            else:
                limbs_k = 2 * k
            total = 0
            for j in range(((last * k) >> 5) + limbs_k, ((first * k) >> 5) - 1, -1):
                total = (total << 32) + bins[offset + j]
            offset += k * nbins
            if unit < common:
                total <<= k * (common - unit)
            if scale < common:
                sums[k-1] <<= k * (common - scale)
            sums[k-1] += total
        scale = common
    return 0 if sums is None else <uint64_t>_evaluate(sums, n, scale, variance,
                                                      out_bits)


cdef inline int _classify_fmt(object dtype) except -2:
    kind = dtype.kind
    if kind == 'f':
        if dtype.type is np.float64:
            return KS_FMT_F64
        if dtype.type is np.float32:
            return KS_FMT_F32
        if dtype.type is np.float16:
            return KS_FMT_F16
        return -1
    if kind == 'b':
        return KS_FMT_BOOL
    if kind == 'i':
        if dtype.itemsize == 8:
            return KS_FMT_I64
        if dtype.itemsize == 4:
            return KS_FMT_I32
        if dtype.itemsize == 2:
            return KS_FMT_I16
        if dtype.itemsize == 1:
            return KS_FMT_I8
    elif kind == 'u':
        if dtype.itemsize == 8:
            return KS_FMT_U64
        if dtype.itemsize == 4:
            return KS_FMT_U32
        if dtype.itemsize == 2:
            return KS_FMT_U16
        if dtype.itemsize == 1:
            return KS_FMT_U8
    return -1


@cython.boundscheck(False)
def _kstat(data, int order, axis, bint variance=False):
    """Portable exact NumPy reduction; returns None for unsupported inputs."""
    # Preserve strides and read-only storage without stripping a mask
    # or coercing arbitrary subclasses.
    if type(data) is np.memmap:
        data = np.asarray(data)
    if order < 1 or order > 4 or type(data) is not np.ndarray:
        return None
    cdef int fmt_code = _classify_fmt(data.dtype)
    if fmt_code < 0:
        return None
    cdef bint half = (fmt_code == KS_FMT_F16)
    cdef bint single = (fmt_code == KS_FMT_F32)
    cdef bint floating = (fmt_code <= KS_FMT_F16)
    x = data if (axis == -1 or (axis is None and data.ndim == 1)) else (
        data.ravel() if axis is None else np.moveaxis(data, axis, -1)
    )
    cdef Py_ssize_t n = x.shape[-1], i
    if n < order:
        return None
    shape = x.shape[:-1]
    out_dtype = np.float16 if half else (np.float32 if single else np.float64)
    if x.size == 0:
        return np.empty(shape, dtype=out_dtype)
    repeat = 0 in x.strides[:-1]
    if repeat:
        x = x[tuple(slice(1) if s == 0 else slice(None) for s in x.strides[:-1])]
    cdef uint64_t[::1] out64
    cdef double[::1] out_f64
    if x.strides[-1] == 0:
        first = x[..., 0]
        if order >= 2:
            if floating:
                if np.any(np.isinf(first)):
                    np.float64(np.inf) - np.float64(np.inf)
                result = np.where(np.isfinite(first), out_dtype(0.0),
                                  out_dtype(np.nan))
            else:
                result = np.zeros(first.shape, dtype=np.float64)
        elif floating:
            if half:
                dt_eq, ut, nz = '=f2', np.uint16, np.uint16(0x8000)
            elif single:
                dt_eq, ut, nz = '=f4', np.uint32, np.uint32(0x80000000)
            else:
                dt_eq, ut, nz = '=f8', np.uint64, np.uint64(0x8000000000000000)
            u_first = np.array(first, dtype=dt_eq, copy=True).view(ut)
            result = np.where(u_first == nz, ut(0), u_first).view(out_dtype)
        elif data.itemsize == 8:
            flat = np.asarray(first).ravel()
            raw64 = np.empty(flat.shape[0], dtype=np.uint64)
            out64 = raw64
            for i in range(flat.shape[0]):
                out64[i] = _ratio_bits(int(flat[i]), 1, 0, 64)
            result = raw64.view(np.float64).reshape(first.shape)
        else:
            result = first.astype(np.float64)
        return np.broadcast_to(result, shape).copy()[()]
    if x.strides[-1] < 0:
        x = x[..., ::-1]
    if fmt_code == KS_FMT_BOOL:
        # Avoid np.count_nonzero(x, axis=-1)'s 64 KB internal buffer on 1D bool.
        if x.ndim == 1:
            val = _bool_two_level(int(np.count_nonzero(x)), n, order, variance)
            return np.full(shape, val, dtype=np.float64) if repeat else np.float64(val)
        counts = np.count_nonzero(x, axis=-1)
        flat = np.asarray(counts, dtype=np.intp).ravel()
        res_b = np.empty(flat.shape[0], dtype=np.float64)
        out_f64 = res_b
        for i in range(flat.shape[0]):
            out_f64[i] = _bool_two_level(int(flat[i]), n, order, variance)
        res_b = res_b.reshape(x.shape[:-1])
        return np.broadcast_to(res_b, shape).copy() if repeat else res_b
    if not x.dtype.isnative:
        x = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder('='))

    cdef int out_bits = 16 if half else (32 if single else 64)
    cdef Py_ssize_t outer_ndim = x.ndim - 1
    cdef Py_ssize_t outer_shape[64]
    cdef Py_ssize_t outer_strides[64]
    cdef Py_ssize_t idx[64]
    cdef Py_ssize_t inner_stride = x.strides[outer_ndim]
    cdef Py_ssize_t nrows = 1, d, offset = 0
    cdef const uint8_t *base_ptr = <const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>x)
    cdef uint64_t bits, den = 0
    cdef int dbits = 0, ok = 0
    cdef double fval = 0.0
    cdef uint16_t[::1] out16
    cdef uint32_t[::1] out32
    cdef bint try_c17 = (floating and order <= 2 and n < (1 << 21))
    if try_c17:
        denom = n if order == 1 else (n * n * (n - 1) if variance else n * (n - 1))
        den = denom
        dbits = denom.bit_length()
    for d in range(outer_ndim):
        outer_shape[d] = x.shape[d]
        outer_strides[d] = x.strides[d]
        idx[d] = 0
        nrows *= outer_shape[d]
    if out_bits == 16:
        raw = np.empty(nrows, dtype=np.uint16)
        out16 = raw
    elif out_bits == 32:
        raw = np.empty(nrows, dtype=np.uint32)
        out32 = raw
    else:
        raw = np.empty(nrows, dtype=np.uint64)
        out64 = raw
    with nogil:
        for i in range(nrows):
            ok = 0
            if try_c17:
                ok = ks_fields_c17(base_ptr + offset, inner_stride, <int>n,
                                   fmt_code, order, den, dbits, &fval)
                if ok and out_bits != 64 and ks_midpoint(fval, out_bits):
                    ok = 0
            if ok:
                bits = _narrow_bits(fval, out_bits)
            else:
                with gil:
                    bits = _wide_row(base_ptr + offset, inner_stride, n,
                                     fmt_code, order, variance, out_bits)
            if out_bits == 16:
                out16[i] = <uint16_t>bits
            elif out_bits == 32:
                out32[i] = <uint32_t>bits
            else:
                out64[i] = bits
            for d in range(outer_ndim - 1, -1, -1):
                idx[d] += 1
                offset += outer_strides[d]
                if idx[d] < outer_shape[d]:
                    break
                offset -= outer_shape[d] * outer_strides[d]
                idx[d] = 0
    result = raw.view(out_dtype).reshape(x.shape[:-1])
    return np.broadcast_to(result, shape).copy() if repeat else result[()]
