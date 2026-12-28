# Thin Cython dispatch & exact big-integer rational evaluation layer for
# scipy.stats.kstat (orders 1..4) and kstatvar (orders 1..2).
#
# All input decoding, exponent-bin accumulation, and Stage 1/2 certified C17
# kernels live in `_kstat.h`. The policy and reduction share the window layout.
cimport cython
from libc.stddef cimport ptrdiff_t, size_t
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.string cimport memcpy, memset
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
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
    int ks_decode_word64(uint64_t, int, uint64_t *, int *) noexcept
    void ks_load_tile64(const uint8_t *, ptrdiff_t, size_t, int, uint64_t *) noexcept
    int ks_sums_block_c17(const uint8_t *, ptrdiff_t, size_t, int, int,
                          int64_t *, int *, int *, int *, int *) noexcept
    uint64_t ks_nonfinite_bits_c17(const uint8_t *, ptrdiff_t, size_t,
                                   int, int, int, int *) noexcept
    int ks_fields_c17(const uint8_t *, ptrdiff_t, int, int, int,
                      uint64_t, int, double *) noexcept
    int ks_count_few(const uint64_t *, size_t, size_t, int,
                     uint64_t *, size_t *) noexcept
    int ks_count_few_narrow(const uint8_t *, ptrdiff_t, int, size_t,
                            uint64_t *, size_t *) noexcept
    int ks_translated(const uint64_t *, size_t, size_t, int, int, int *,
                      uint64_t *) noexcept
    int ks_high(const uint64_t *, size_t, size_t, int, int *, double *,
                int64_t *) noexcept
    int ks_high_narrow(const uint8_t *, ptrdiff_t, int, size_t, int, int *,
                       double *, int64_t *) noexcept
    int ks_enclose(const int64_t *, size_t, int, int, int, double *) noexcept
    int ks_cube_grid(const uint64_t *, size_t, size_t, int, double,
                     uint64_t *) noexcept
    size_t ks_mean_batch(const uint64_t *, size_t, int, int, int, double *) noexcept
    int ks_ctz64(uint64_t) noexcept
    int ks_clz64(uint64_t) noexcept
    void ks_words_import(uint64_t *, const char *, size_t) noexcept
    void ks_words_export(char *, const uint64_t *, size_t) noexcept
    void ks_bins_export(char *, const int64_t *, size_t) noexcept
    size_t ks_windows(const uint64_t *, size_t, int, int, int, int, uint64_t,
                      int, uint64_t, uint64_t, double *) noexcept
    size_t ks_long_window_prefix(const uint64_t *, size_t, size_t, size_t,
                                 int, int *, double *, uint64_t *, int *,
                                 size_t *, int *, int *) noexcept
    size_t ks_contact_windows(const uint64_t *, size_t, size_t, int, size_t,
                               uint64_t *, int, int, int, int, uint64_t, int, uint64_t,
                               uint64_t, double *, int) noexcept
    int ks_boundary_powers_return(const uint64_t *, const uint64_t *, size_t, size_t) noexcept
    int ks_short(const uint64_t *, int, int, int, uint64_t, int,
                 uint64_t, uint64_t, double *) noexcept
    int ks_fields_narrow(const uint8_t *, ptrdiff_t, int, int, int,
                         uint64_t, int, double *) noexcept
    int ks_fields_narrow_result(const uint8_t *, ptrdiff_t, int, int, int,
                                uint64_t, int, double *, uint64_t *) noexcept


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


cdef inline double _ratio(object num, object den, int scale) except *:
    return ks_bits_to_f64(_ratio_bits(num, den, scale, 64))


cdef uint64_t _evaluate(object sums, object n, object scale, bint variance,
                        int out_bits=64, int *certified=NULL,
                        object coefficients=None) except? <uint64_t>-1:
    cdef uint64_t lo_bits, hi_bits, mag_mask
    if len(sums) == 1:
        return _ratio_bits(sums[0], n, scale, out_bits)
    a, b = sums[0], sums[1]
    if len(sums) == 2:
        den = n * (n - 1)
        num = n * b - a * a
        if variance:
            den *= n
    elif len(sums) == 3:
        num = n * n * sums[2] - 3 * n * a * b + 2 * a**3
        den = n * (n - 1) * (n - 2)
    else:
        c, h = sums[2], sums[3]
        aa = a * a
        d = n * b - aa
        f = n**3 * h - 4 * n * n * a * c + 3 * aa * (2 * d + aa)
        if coefficients is None:
            coefficients = _coefficients(n, 4, variance)
        den, left, right = coefficients
        num = left * f - right * d * d
    if certified != NULL:
        if len(sums) == 3:
            radius = (7 * n**3) << 168
        else:
            unit = n**4 << 252
            if variance:
                radius = (23 * (n - 1)**2 + 6 * (n * n - 3)) * unit
            else:
                radius = (23 * (n + 1) + 18 * (n - 1)) * unit
        mag_mask = (<uint64_t>1 << (out_bits - 1)) - 1
        lo_bits = _ratio_bits(num - radius, den, scale * len(sums), out_bits)
        hi_bits = _ratio_bits(num + radius, den, scale * len(sums), out_bits)
        if lo_bits != hi_bits or (lo_bits & mag_mask) == 0:
            certified[0] = 0
            return 0
        certified[0] = 1
        return lo_bits
    return _ratio_bits(num, den, scale * len(sums), out_bits)


cdef object _enclosed(object sums, object n, int scale, bint variance,
                      int out_bits=64, object coefficients=None):
    # Keep the original optional-result interface at the approximate row
    # boundary. Exact emissions need only the bits, with no Python wrapper.
    cdef int certified
    cdef uint64_t bits = _evaluate(sums, n, scale, variance, out_bits,
                                   &certified, coefficients)
    return bits if certified else None


cdef object _level_den(object n, int order, bint variance):
    if order == 1:
        return n
    den = n * (n - 1)
    if order == 2:
        return n * den if variance else den
    den *= n - 2
    if order == 3:
        return den
    den *= n - 3
    return 2 * n * (n - 1) * den if variance else den


cdef uint64_t _level_bits(object c, object n, int order, bint variance,
                          object den, object origin, object power,
                          int scale, int out_bits) except *:
    # origin = n*x for the mean. All other orders depend only on
    # the requested power of the gap, including its orientation.
    if order == 1:
        num = origin + c * power
    elif c == 0 or c == n:
        return 0
    else:
        p = c * (n-c)
        num = p * power
        if order == 3:
            num *= n - 2*c
        elif order == 4:
            if variance:
                num *= (2*n-3)*(n-2*c)**2 - n*(n-2)
            else:
                num *= n*(n+1) - 6*p
    return _ratio_bits(num, den, scale, out_bits)


cdef double _bool_two_level(object c, object n, int order,
                            bint variance) except *:
    return ks_bits_to_f64(_level_bits(c, n, order, variance,
                                     _level_den(n, order, variance), 0, 1, 0, 64))


cdef uint64_t _wide_row(const uint8_t *row_ptr, Py_ssize_t byte_stride,
                        Py_ssize_t n, int fmt_code, int order,
                        bint variance, int out_bits, object state=None,
                        object coefficients=None) except *:
    cdef int64_t bins[10 * KS_BINS]
    cdef Py_ssize_t start, count, offset
    cdef int scale, common
    cdef object total
    cdef int status, nbins = 0, unit = 0, first = 0, last = 0, limbs_k, k, warn_inv = 0
    cdef int first_bin, count_bins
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
            first_bin = (first * k) >> 5
            count_bins = ((last * k) >> 5) + limbs_k - first_bin + 1
            encoded = PyBytes_FromStringAndSize(NULL, 4*(count_bins+1))
            ks_bins_export(PyBytes_AS_STRING(encoded), bins+offset+first_bin,
                           count_bins)
            total = int.from_bytes(encoded, 'little', signed=True)
            del encoded
            offset += k * nbins
            if unit < common:
                total <<= k * (common - unit)
            if scale < common:
                sums[k-1] <<= k * (common - scale)
            sums[k-1] += total
        scale = common
    if state is not None:
        # These exact results are already here. The original source and
        # requested memberships supply subsequent departures and arrivals.
        state[:] = [[0]*order, 0, 0] if sums is None else [sums, 0, scale]
    return 0 if sums is None else _evaluate(sums, n, scale, variance,
                                           out_bits, NULL, coefficients)


cdef object _few_values(const uint64_t *vals, const size_t *counts, int m,
                        object n, int order, int fmt_code, bint variance,
                        int out_bits=64, object state=None,
                        object coefficients=None):
    cdef uint64_t u[4]
    cdef int s[4]
    cdef int sh[4]
    cdef int k, degree, base = 2048
    cdef int decode_fmt = (KS_FMT_F64 if fmt_code <= KS_FMT_F16 else fmt_code)
    for k in range(m):
        sh[k] = ks_decode_word64(vals[k], decode_fmt, &u[k], &s[k])
        if sh[k] < 0:
            return None
        if u[k] and sh[k] < base:
            base = sh[k]
    if base == 2048:
        return 0
    scale = (1074 if fmt_code <= KS_FMT_F16 else 0) - base
    if m == 1:
        if order >= 2:
            return 0
        return _ratio_bits((<object>u[0] * s[0]) << (sh[0] - base),
                           1, scale, out_bits)
    if m == 2:
        a = (<object>u[0] * s[0]) << (sh[0] - base) if u[0] else 0
        b = (<object>u[1] * s[1]) << (sh[1] - base) if u[1] else 0
        return _level_bits(counts[1], n, order, variance, _level_den(n, order, variance),
                           n*a if order == 1 else 0, (b-a)**order, order*scale, out_bits)
    v0 = ((<object>u[0])*s[0]) << (sh[0]-base) if u[0] else 0
    sums = [0]*order
    for k in range(m):
        value = ((<object>u[k])*s[k]) << (sh[k]-base) if u[k] else 0
        difference = value-v0 if order > 1 else value
        power = <object>counts[k]
        for degree in range(order):
            power *= difference
            sums[degree] += power
    if state is not None:
        state[:] = [sums, v0, scale]
    return _evaluate(sums, n, scale, variance, out_bits, NULL, coefficients)


ctypedef fused level_word:
    uint8_t
    uint64_t


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _level_windows(const level_word *data, Py_ssize_t n,
                               Py_ssize_t rows, Py_ssize_t step, int order,
                               int fmt, bint variance, double *out,
                               object state=None) except -1:
    # The source still contains every departing label. Do not pack a
    # second copy. Traverse in the direction of the actual row starts.
    cdef Py_ssize_t direction = 1, i, j, c = 0, key, first = 0, last, lower = 1, upper = 0
    cdef Py_ssize_t next_count
    cdef const level_word *row
    cdef uint64_t low = 0, other, w, m0, m1 = 0
    cdef int s0, s1, e0, e1 = 0, base, scale = 0
    cdef object den, origin = 0, power = 1, width = n
    cdef bint prepared = False, even = (order & 1) == 0, stop
    cdef double[::1] values = None
    cdef dict sparse = None
    cdef double value
    if step < 0:
        data += n-1
        direction = -1
        step = -step
    if level_word is uint64_t:
        low = other = data[0]
        e0 = ks_decode_word64(low, fmt, &m0, &s0)
        if e0 < 0:
            return 0
    for i in range(rows):
        row = data + i*(direction*step)
        next_count = c
        if level_word is uint8_t and i and step == 1:
            next_count += (row[direction*(n-1)] != 0) - (row[-direction] != 0)
        else:
            for j in range(n-step if i else 0, n):
                w = row[direction*j]
                if level_word is uint64_t:
                    if (w != low) & (w != other):
                        stop = other != low
                        if not stop:
                            e1 = ks_decode_word64(w, fmt, &m1, &s1)
                            stop = e1 < 0
                        if stop:
                            if i and state is not None:
                                # Retain the last complete population,
                                # before any part of this rejected contact.
                                state[:] = _relation_contact(
                                    c if prepared else 0,
                                    b-a if prepared else 0, 3, 0, low,
                                    (base if prepared else e0)-1074)
                            return i
                        other = w
                next_count += (w != low)
                if i:
                    next_count -= (row[direction*(j-n)] != low)
        c = next_count
        if level_word is uint64_t:
            if other == low:
                if i:
                    out[i] = out[i-1]
                elif order == 1 and m0:
                    out[i] = (ks_bits_to_f64(low) if fmt == KS_FMT_F64
                              else _ratio(<object>m0*s0, 1, 0))
                else:
                    out[i] = 0.
                continue
            if not prepared:
                base = min(e0, e1) if m0 and m1 else (e0 if m0 else e1)
                a = (<object>m0*s0) << (e0-base) if m0 else 0
                b = (<object>m1*s1) << (e1-base) if m1 else 0
                origin = width*a if order == 1 else 0
                power = (b-a)**order
                scale = order*((1074 if fmt == KS_FMT_F64 else 0)-base)
        key = min(c, n-c) if even else c
        if not prepared:
            den = _level_den(width, order, variance)
        elif key == last:
            out[i] = out[i-1]
            continue
        if step == 1:
            # Adjacent populations (also after folding complements)
            # differ by at most one. Every index between the extrema
            # has already been answered. No validity flags are needed.
            if values is not None and lower <= key <= upper:
                out[i] = values[key-first]
                last = key
                continue
            elif values is not None:
                lower = min(lower, key)
                upper = max(upper, key)
            elif prepared and i+1 < rows:
                first = max(0, key-(rows-i-1))
                upper = min(n//2 if even else n, key+(rows-i-1))
                values = np.empty(upper-first+1, dtype=np.float64)
                if first <= last <= upper:
                    values[last-first] = out[i-1]
                    lower, upper = min(last, key), max(last, key)
                else:
                    lower = upper = key
        else:
            # A larger step can skip indices, even between two visits.
            if sparse is not None and key in sparse:
                out[i] = sparse[key]
                last = key
                continue
            elif sparse is None and prepared and i+1 < rows:
                sparse = {last: out[i-1]}
        prepared = True
        last = key
        value = ks_bits_to_f64(_level_bits(key, width, order, variance,
                                          den, origin, power, scale, 64))
        if values is not None:
            values[key-first] = value
        elif sparse is not None:
            sparse[key] = value
        out[i] = value
    return rows


cdef uint64_t _long_row_ptr(const uint64_t *row_ptr, size_t word_stride,
                            Py_ssize_t n, int order, int fmt_code, int mode,
                            bint variance, object state=None,
                            object coefficients=None) except *:
    cdef int64_t parts[8]
    cdef uint64_t limbs[9]
    cdef uint64_t vals[4]
    cdef size_t counts[4]
    cdef int scale, ok = 0, j, m, exponent, sign
    cdef uint64_t mantissa
    cdef double answer, shift = 0.0
    cdef object value
    if n > 128:
        with nogil:
            m = ks_count_few(row_ptr, word_stride, n, mode == 0, vals, counts)
        if m:
            value = _few_values(vals, counts, m, n, order, fmt_code, variance,
                                64, state, coefficients)
            if value is not None:
                return <uint64_t>value
    if order >= 3 and n > 128:
        if mode == 0:
            with nogil:
                ok = ks_high(row_ptr, word_stride, n, order, &scale, &shift, parts)
                if ok and ks_enclose(parts, n, order, variance, scale, &answer):
                    return _narrow_bits(answer, 64)
        if ok:
            sums = []
            for j in range(order):
                value = parts[2 * j]
                value = (value << 64) + <uint64_t>parts[2 * j + 1]
                sums.append(value << (84 * j))
            result = _enclosed(sums, n, scale, variance, 64, coefficients)
            if result is not None:
                return <uint64_t>result
            if order == 3:
                with nogil:
                    ok = ks_cube_grid(row_ptr, word_stride, n, 84 - scale,
                                      shift, limbs)
                if ok:
                    sums = []
                    for start, stop in ((0, 2), (2, 5), (5, 9)):
                        value = 0
                        for j in range(stop - 1, start - 1, -1):
                            value = (value << 64) + limbs[j]
                        sums.append(value)
                    return _evaluate(sums, n, scale - 22, False, 64)
        with nogil:
            ok = ks_translated(row_ptr, word_stride, n, order, mode, &scale, limbs)
        if ok:
            sums = []
            for start, stop in ((0, 1), (1, 3), (3, 5), (5, 8))[:order]:
                value = 0
                for j in range(stop - 1, start - 1, -1):
                    value = (value << 64) + limbs[j]
                sums.append(value)
            if state is not None and mode == 0:
                exponent = ks_decode_word64(limbs[8], KS_FMT_F64, &mantissa, &sign)
                origin = ((<object>mantissa)*sign) << (exponent-1074+scale) if mantissa else 0
                state[:] = [sums, origin, scale]
            return _evaluate(sums, n, scale, variance, 64, NULL, coefficients)
    return _wide_row(<const uint8_t *>row_ptr, word_stride * 8, n,
                     fmt_code, order, variance, 64, state, coefficients)


cdef uint64_t _long_narrow_row(const uint8_t *row_ptr, Py_ssize_t byte_stride,
                               Py_ssize_t n, bint half, int fmt_code,
                               int order, bint variance, int out_bits) except *:
    cdef int64_t parts[8]
    cdef uint64_t vals[4]
    cdef size_t counts[4]
    cdef int scale, ok = 0, j, m
    cdef double answer, unused_shift = 0.0
    cdef object value
    with nogil:
        m = ks_count_few_narrow(row_ptr, byte_stride, half, n, vals, counts)
    if m:
        value = _few_values(vals, counts, m, n, order, fmt_code, variance, out_bits)
        if value is not None:
            return <uint64_t>value
    if order >= 3:
        with nogil:
            ok = ks_high_narrow(row_ptr, byte_stride, half, n, order,
                                &scale, &unused_shift, parts)
            if ok and ks_enclose(parts, n, order, variance, scale, &answer):
                if not ks_midpoint(answer, out_bits):
                    return _narrow_bits(answer, out_bits)
        if ok:
            sums = []
            for j in range(order):
                value = parts[2 * j]
                value = (value << 64) + <uint64_t>parts[2 * j + 1]
                sums.append(value << (84 * j))
            result = _enclosed(sums, n, scale, variance, out_bits)
            if result is not None:
                return <uint64_t>result
    return _wide_row(row_ptr, byte_stride, n, fmt_code, order, variance, out_bits)


cdef tuple _coefficients(object n, int order, bint variance):
    if order == 1:
        return n, 0, 0
    den = n * (n - 1)
    if order == 2:
        return (den * n if variance else den), 0, 0
    den *= n - 2
    if order == 3:
        return den, 0, 0
    den *= n * (n - 3)
    if variance:
        return den * n * (n - 1), (n - 1)**2, n * n - 3
    return den, n + 1, 3 * (n - 1)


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


cpdef bint _window_layout(x):
    """Overlapping full-word rows after axis normalization, without data reads."""
    return (x.ndim == 2 and 2 <= x.shape[1] and x.shape[0] > 1
            and x.itemsize == 8 and x.flags.aligned and abs(x.strides[1]) == 8
            and x.strides[0] % 8 == 0 and 0 < abs(x.strides[0]) < 8*x.shape[1])


cdef object _relation_contact(object m, object g, int relation,
                               Py_ssize_t extent, uint64_t endpoint, int unit):
    # The attained right endpoint is the common reference for both the
    # known interior and every following change. These are exact integers;
    # neither the rounded output nor an inferred floating-point mean enters.
    cdef uint64_t mantissa
    cdef int sign, shift
    shift = ks_decode_word64(endpoint, KS_FMT_F64, &mantissa, &sign)
    origin = ((<object>mantissa)*sign) << (shift-1074-unit) if mantissa else 0
    if relation == 1:
        pairs = m*(m-1)//2
        second = m*(m-1)*(2*m-1)//6
        gg = g*g
        state = [-g*pairs, gg*second, -gg*g*pairs*pairs,
                 gg*gg*(m*(m-1)*(2*m-1)*(3*m*m-3*m-1)//30)]
    elif relation == 2 or relation == 3:
        other = (g if extent % 2 else -g) if relation == 2 else g
        amount = m//2 if relation == 2 else m
        square = other*other
        state = [amount*other, amount*square, amount*square*other,
                 amount*square*square]
    else:
        state = [0, 0, 0, 0]
    # The gap and endpoint jointly supply the lattice. Remove their shared
    # trailing zero bits before contact, not separately at every operation.
    factor = abs(g) | abs(origin)
    shift = (factor & -factor).bit_length()-1 if factor else 0
    if shift:
        state = [state[k] >> ((k+1)*shift) for k in range(4)]
        origin >>= shift
    return [state, origin, -unit-shift]


cdef size_t _native_contact(object state, const uint64_t *source, size_t count,
                            size_t step, Py_ssize_t n, size_t inside,
                            object coefficients, double *out, int unit,
                            int value_bits, bint final) except *:
    cdef uint64_t words[19]
    cdef uint64_t *buffer = words
    cdef uint64_t den, left, right
    cdef int k, offset = 0, width, dbits, scan_unit = unit
    cdef int bound = min(70, 77-(<object>n).bit_length())
    cdef size_t done
    divisor, lcoef, rcoef = coefficients
    if divisor.bit_length() > 64 or bound < 1:
        return 0
    if not inside:
        # The source scan already supplies this empty-state initialization.
        # No Python coefficients exist unless a subsequent contact needs
        # an exported state. A completed call needs no export at all.
        if final:
            buffer = NULL
        else:
            memset(words, 0, sizeof(words))
        bound = -bound
    else:
        unit = -state[2]
        if (state[0][3].bit_length() > 4*bound
                or abs(state[1]).bit_length() > 126):
            return 0
        for k in range(5):
            value = state[0][k] if k < 4 else state[1]
            width = 2 if k == 0 or k == 4 else 5
            encoded = value.to_bytes(8*width, 'little', signed=True)
            ks_words_import(words+offset, PyBytes_AS_STRING(encoded), width)
            del encoded
            offset += width
    den, left, right = divisor, lcoef, rcoef
    dbits = divisor.bit_length()
    with nogil:
        done = ks_contact_windows(source, count, step, <int>n, inside, buffer,
                                   unit, bound, scan_unit, value_bits,
                                   den, dbits, left, right, out,
                                   not final)
    if final and done == count:
        return done
    offset = 0
    sums = []
    for k in range(4):
        width = 2 if k == 0 else 5
        encoded = PyBytes_FromStringAndSize(NULL, 8*width)
        ks_words_export(PyBytes_AS_STRING(encoded), words+offset, width)
        sums.append(int.from_bytes(encoded, 'little', signed=True))
        del encoded
        offset += width
    if inside:
        state[0] = sums
    else:
        state[:] = [sums, 0, -unit]
    return done


cdef int _contact_delta(object state, const uint64_t *old,
                         const uint64_t *new, size_t count, bint split) except *:
    # Replace only participants that actually change. An absent old pointer
    # completes the first crossing window from its analytic shared interior.
    # No list of exceptions, copied input, or rounded running answer is kept.
    cdef size_t j
    cdef uint64_t om, nm, ow, nw
    cdef int os, ns, oe, ne, scale, target, k, shift, origin_shift
    cdef bint retiring_fine = False
    cdef bint changed = old == NULL
    sums = state[0]
    if split:
        # The source scan already ended before a complete window. Carry
        # the common power of two of the reference and each replacement,
        # so a fine-grid participant does not make every product huge.
        origin = state[1]
        origin_shift = ((origin & -origin).bit_length()-1) if origin else -1
    for j in range(count):
        nw = new[j]
        ow = old[j] if old != NULL else 0
        if old != NULL and ow == nw:
            continue
        ne = ks_decode_word64(nw, KS_FMT_F64, &nm, &ns)
        oe = ks_decode_word64(ow, KS_FMT_F64, &om, &os)
        if ne < 0 or oe < 0:
            return False
        if nm:
            shift = ks_ctz64(nm)
            nm >>= shift
            ne += shift
        if om:
            shift = ks_ctz64(om)
            om >>= shift
            oe += shift
        scale = state[2]
        target = scale
        if nm and 1074-ne > target:
            target = 1074-ne
        if om and 1074-oe > target:
            target = 1074-oe
        if old != NULL and om and 1074-oe == target and (not nm or ne > oe):
            retiring_fine = True
        if target != scale:
            # Extend the same integer relation; no bits are rounded away.
            for k in range(4):
                sums[k] <<= (k+1)*(target-scale)
            state[1] <<= target-scale
            if split:
                origin = state[1]
                if origin_shift >= 0:
                    origin_shift += target-scale
            state[2] = target
        if split:
            # Both decoded values and the reference are exact multiples
            # of 2**shift. Return each changed power to the original grid.
            shift = origin_shift
            if nm and (shift < 0 or ne-1074+target < shift):
                shift = ne-1074+target
            if old != NULL and om and (shift < 0 or oe-1074+target < shift):
                shift = oe-1074+target
            if shift < 0:
                shift = 0
            reference = origin >> shift
            b = (<object>((<int64_t>nm)*ns) << (ne-1074+target-shift) if nm else 0)-reference
            a = ((<object>((<int64_t>om)*os) << (oe-1074+target-shift) if om else 0)-reference
                 if old != NULL else 0)
        else:
            b = (<object>((<int64_t>nm)*ns) << (ne-1074+target) if nm else 0)-state[1]
            a = ((<object>((<int64_t>om)*os) << (oe-1074+target) if om else 0)-state[1]
                 if old != NULL else 0)
        difference = b-a
        if not difference:
            continue
        changed = True
        together = b+a
        # The same cross term joins the cubic and fourth-degree changes.
        # Python integers retain the signed carries exactly.
        cross = a*b
        cubic = together*together-cross
        second = difference*together
        if split:
            sums[0] += difference << shift
            sums[1] += second << (2*shift)
            sums[2] += (difference*cubic) << (3*shift)
            sums[3] += (second*(cubic-cross)) << (4*shift)
        else:
            sums[0] += difference
            sums[1] += second
            sums[2] += difference*cubic
            sums[3] += second*(cubic-cross)
    if retiring_fine:
        # The whole step's carries/borrows can make a former fine scale
        # unnecessary. Use exact joint divisibility, not the departed
        # value alone. These coefficients remain the same rational numbers;
        # any finer future participant extends them exactly on contact.
        shift = 0
        found = False
        for k in range(5):
            value = abs(sums[k]) if k < 4 else abs(state[1])
            if value:
                available = ((value & -value).bit_length()-1)//(k+1 if k < 4 else 1)
                if not found or available < shift:
                    shift = available
                found = True
                if not shift:
                    break
        if not found:
            state[2] = 0
        elif shift:
            for k in range(4):
                sums[k] >>= (k+1)*shift
            state[1] >>= shift
            state[2] -= shift
    return 1 if changed else 2


@cython.boundscheck(False)
cdef object _long_windows(const uint64_t[:, :] view, bint variance):
    cdef Py_ssize_t count = view.shape[0], n = view.shape[1]
    cdef Py_ssize_t step = view.strides[0]//8
    cdef Py_ssize_t base = 0, run, end, j, known_end = 0, inside, done, copy_end
    cdef Py_ssize_t scanned_remaining = 0
    cdef size_t extent, known_extent = 0, scanned_extent = 0
    cdef int reuse, unit, relation, known_relation = 0, known_unit = 0
    cdef int value_bits, bound = min(70, 77-(<object>n).bit_length())
    cdef uint64_t gap_words[2]
    cdef double answer
    cdef int ok
    cdef bint can_native = False
    cdef object coefficients = None
    cdef object state = [], known_gap = 0
    result = np.empty(count, dtype=np.float64)
    cdef double[::1] out = result
    cdef const uint64_t *source = &view[0, 0]
    # Continue the existing arbitrary two-level consumer. Its original
    # addresses and unfurled population already cover all admitted rows.
    base = _level_windows[uint64_t](source, n, count, step, 4, KS_FMT_F64,
                                    variance, &out[0], state)
    if state:
        coefficients = _coefficients(<object>n, 4, variance)
        can_native = coefficients[0].bit_length() <= 64
    while base < count:
        if scanned_remaining:
            # The earlier scan already admitted these source occurrences.
            # Keep its lattice and range; only the multiset return ended.
            run = scanned_remaining
            extent = scanned_extent
            scanned_remaining = 0
            reuse = 0
        else:
            with nogil:
                run = ks_long_window_prefix(&view[base, 0], count-base, step, n,
                                            variance, &reuse, &answer, gap_words,
                                            &unit, &extent, &relation, &value_bits)
        end = base+run
        copy_end = 0
        if reuse == 4:
            # The whole boundary multiset is unchanged. No moment state
            # is needed until an actual boundary fails this return.
            state.clear()
            known_end = 0
            known_extent = 0
            scanned_remaining = 1+(extent-<size_t>n)//step-run
            if scanned_remaining:
                scanned_extent = extent-run*step
            copy_end = end
            end = base+1
            run = 1
            reuse = 0
        if reuse:
            # Keep the signed witness and its full source extent, including
            # the portion beyond the last wholly contained requested row.
            known_gap = ((<object>gap_words[1]) << 64)+gap_words[0]
            if gap_words[1] >> 63:
                known_gap -= (<object>1) << 128
            known_end = base*step+extent
            known_extent = extent
            known_relation, known_unit = relation, unit
            state.clear()
            if reuse != 3:
                power = known_gap*known_gap
                power *= power
                size = <object>n
                if reuse == 1:
                    if variance:
                        num, divisor = size*(size+1)*(2*size+3)*power, 360
                    else:
                        num, divisor = -size*size*(size+1)**2*power, 120
                elif size % 2:
                    if variance:
                        num, divisor = -(size+1)*power, 8*size*size*(size-2)
                    else:
                        num, divisor = -(size+1)**2*power, 8*size*(size-2)
                elif variance:
                    num, divisor = -size*power, 8*(size-1)**2*(size-3)
                else:
                    num, divisor = -size*size*power, 8*(size-1)*(size-3)
                answer = ks_bits_to_f64(_ratio_bits(num, divisor, -4*unit, 64))
            with nogil:
                for j in range(base, end):
                    out[j] = answer
        else:
            j = base
            if (not state and known_end <= base*step and run > 1
                    and 2*step < n and extent >= <size_t>n):
                if coefficients is None:
                    coefficients = _coefficients(<object>n, 4, variance)
                    can_native = coefficients[0].bit_length() <= 64
                if can_native and value_bits <= bound:
                    # Overlap itself supplies the continuation, including
                    # irregular rows. The existing scan certifies this whole
                    # source interval. Seed the existing state once, then
                    # visit only actual outgoing/incoming occurrences.
                    done = _native_contact(state, &view[j, 0], end-j, step, n,
                                           0, coefficients, &out[j], unit,
                                           value_bits, end == count)
                    j += done
                    if not done:
                        state.clear()
            while j < end:
                if (not state and j > base and extent >= <size_t>n
                        and ks_boundary_powers_return(&view[j-1, 0], &view[j-1, n],
                                              step, n)):
                    out[j] = out[j-1]
                    j += 1
                    continue
                if not state and known_end > j*step:
                    if coefficients is None:
                        coefficients = _coefficients(<object>n, 4, variance)
                        can_native = coefficients[0].bit_length() <= 64
                    inside = known_end-j*step
                    state = _relation_contact(inside, known_gap, known_relation,
                                               known_extent, source[known_end-1],
                                               known_unit)
                    done = (_native_contact(state, &view[j, 0], end-j, step, n,
                                             inside, coefficients, &out[j], unit,
                                             value_bits, end == count)
                            if can_native and extent >= <size_t>n else 0)
                    j += done
                    if j == end:
                        break
                    if done:
                        ok = _contact_delta(state, &view[j-1, 0],
                                             &view[j-1, n], step, extent < <size_t>n)
                    else:
                        ok = _contact_delta(state, NULL, source+known_end, n-inside,
                                             extent < <size_t>n)
                elif state:
                    done = (_native_contact(state, &view[j, 0], end-j, step, n,
                                             n+1, coefficients, &out[j], unit,
                                             value_bits, end == count)
                            if can_native and extent >= <size_t>n else 0)
                    j += done
                    if j == end:
                        break
                    ok = _contact_delta(state, &view[j-1, 0],
                                         &view[j-1, n], step, extent < <size_t>n)
                else:
                    ok = False
                if ok == 2:
                    out[j] = out[j-1]
                elif ok:
                    out[j] = ks_bits_to_f64(_evaluate(
                        state[0], <object>n, state[2], variance, 64, NULL,
                        coefficients))
                else:
                    state.clear()
                    known_end = 0
                    out[j] = ks_bits_to_f64(_long_row_ptr(
                        &view[j, 0], 1, n, 4, KS_FMT_F64, 0, variance,
                        state if 2*step < n and not copy_end else None, coefficients))
                    if state:
                        if coefficients is None:
                            coefficients = _coefficients(<object>n, 4, variance)
                            can_native = coefficients[0].bit_length() <= 64
                j += 1
        if copy_end:
            with nogil:
                for j in range(base+1, copy_end):
                    out[j] = out[base]
            state.clear()
            known_end = 0
            end = copy_end
        base = end
    return result


@cython.boundscheck(False)
def _kstat(data, int order, axis, bint variance=False):
    """Exact and certified NumPy reduction; returns None for unsupported inputs."""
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
    cdef bint signed_int = (fmt_code == KS_FMT_I64 or fmt_code == KS_FMT_I32
                            or fmt_code == KS_FMT_I16 or fmt_code == KS_FMT_I8)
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
    cdef double[::1] out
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
            res = np.empty(flat.shape[0], dtype=np.float64)
            out = res
            for i in range(flat.shape[0]):
                out[i] = _ratio(int(flat[i]), 1, 0)
            result = res.reshape(first.shape)
        else:
            result = first.astype(np.float64)
        return np.broadcast_to(result, shape).copy()[()]
    if x.strides[-1] < 0:
        x = x[..., ::-1]
    if fmt_code == KS_FMT_BOOL:
        if x.ndim == 1:
            val = _bool_two_level(int(np.count_nonzero(x)), n, order, variance)
            return np.full(shape, val, dtype=np.float64) if repeat else np.float64(val)
        if (x.ndim == 2 and x.shape[0] > 1
                and x.strides[1] == 1 and 0 < abs(x.strides[0]) < n):
            result = np.empty(x.shape[0], dtype=np.float64)
            out = result
            _level_windows[uint8_t](<const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>x),
                                    n, x.shape[0], x.strides[0], order, fmt_code,
                                    variance, &out[0])
            return np.broadcast_to(result, shape).copy() if repeat else result
        counts = np.count_nonzero(x, axis=-1)
        flat = np.asarray(counts, dtype=np.intp).ravel()
        result = np.empty(flat.shape[0], dtype=np.float64)
        out = result
        for i in range(flat.shape[0]):
            out[i] = _bool_two_level(int(flat[i]), n, order, variance)
        result = result.reshape(x.shape[:-1])
        return np.broadcast_to(result, shape).copy() if repeat else result
    if not x.dtype.isnative:
        x = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder('='))

    cdef int out_bits = 16 if half else (32 if single else 64)
    cdef int mode = 0 if floating else (1 if signed_int else 2)
    cdef bint columns
    cdef int ok = 0
    cdef Py_ssize_t count, run, base_w = 0, step
    cdef const uint64_t[:, ::1] rows
    cdef const uint64_t[:, :] view
    cdef uint64_t[::1] out64
    cdef uint32_t[::1] out32
    cdef uint16_t[::1] out16
    cdef uint64_t small_buf[128]
    cdef uint64_t den = 1, left = 0, right = 0
    cdef int dbits = 1
    cdef bint packed = (n <= 128 or (order <= 2 and n < (1 << 21))
                        or (order == 1 and not floating and n < (1 << 31)))
    if packed and order != 1:
        denom, left, right = _coefficients(n, order, variance)
        den = denom
        dbits = denom.bit_length()
    cdef bint native64 = x.flags.aligned and x.itemsize == 8
    raw_out = None

    if (native64 and order == 1 and not variance
            and x.ndim == 2 and x.shape[0] > 0 and packed):
        columns = (not x.flags.c_contiguous
                   and x.strides[0] == 8 and x.strides[1] == 8 * x.shape[0])
        if x.flags.c_contiguous or columns:
            count = x.shape[0]
            rows = (x.T if columns else x).view(np.uint64)
            result = np.empty(count, dtype=np.float64)
            out = result
            with nogil:
                base_w = ks_mean_batch(&rows[0, 0], count, <int>n, columns,
                                       mode, &out[0])
            if base_w == count:
                return (np.broadcast_to(result, shape).copy()
                        if repeat else result)
            raw_out = result.view(np.uint64)

    if packed and order == 1:
        # A completed batch never needs the fallback's denominator transfer.
        den = <uint64_t>n
        dbits = 64 - ks_clz64(den)

    # Continue until the input no longer fits the current exponent range.
    if _window_layout(x) and (n <= 128 or (order == 4 and mode == 0)):
        reverse = x.strides[0] < 0
        windows = x[::-1] if reverse else x
        if windows.strides[1] < 0:
            windows = windows[:, ::-1]
        view = windows.view(np.uint64)
        count = view.shape[0]
        step = view.strides[0] // 8
        if n > 128:
            result = _long_windows(view, variance)
            return result[::-1] if reverse else result
        result = np.empty(count, dtype=np.float64)
        out = result
        base_w = 0
        with nogil:
            while base_w < count:
                run = ks_windows(&view[base_w, 0], count - base_w, step,
                                 <int>n, order, mode, den, dbits, left,
                                 right, &out[base_w])
                if not run:
                    with gil:
                        out[base_w] = ks_bits_to_f64(
                            _wide_row(<const uint8_t *>&view[base_w, 0],
                                      view.strides[1], n, fmt_code, order,
                                      variance, 64)
                        )
                    run = 1
                base_w += run
        return result[::-1] if reverse else result

    cdef Py_ssize_t outer_ndim = x.ndim - 1
    cdef Py_ssize_t outer_shape[64]
    cdef Py_ssize_t outer_strides[64]
    cdef Py_ssize_t idx[64]
    cdef Py_ssize_t inner_stride = x.strides[outer_ndim]
    cdef Py_ssize_t nrows = 1, d, offset = 0
    cdef const uint8_t *base_ptr = <const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>x)
    cdef const uint8_t *row_ptr
    cdef double fval = 0.0
    cdef uint64_t bits_n
    for d in range(outer_ndim):
        outer_shape[d] = x.shape[d]
        outer_strides[d] = x.strides[d]
        idx[d] = 0
        nrows *= outer_shape[d]

    if half or single:
        if half:
            raw_out = np.empty(nrows, dtype=np.uint16)
            out16 = raw_out
        else:
            raw_out = np.empty(nrows, dtype=np.uint32)
            out32 = raw_out
        with nogil:
            for i in range(nrows):
                row_ptr = base_ptr + offset
                if packed and n > 128 and order <= 2:
                    ok = ks_fields_narrow_result(row_ptr, inner_stride, half,
                                                 <int>n, order, den, dbits,
                                                 &fval, &bits_n)
                    if ok == 1 and ks_midpoint(fval, out_bits):
                        ok = 0
                    if ok == 1:
                        bits_n = _narrow_bits(fval, out_bits)
                    elif not ok:
                        with gil:
                            bits_n = _wide_row(row_ptr, inner_stride, n,
                                               fmt_code, order, variance,
                                               out_bits)
                elif n <= 128:
                    ks_load_tile64(row_ptr, inner_stride, <size_t>n, fmt_code,
                                   small_buf)
                    ok = ks_short(small_buf, <int>n, order, 0, den, dbits,
                                  left, right, &fval)
                    if ok and ks_midpoint(fval, out_bits):
                        ok = 0
                    if ok:
                        bits_n = _narrow_bits(fval, out_bits)
                    else:
                        with gil:
                            bits_n = _wide_row(row_ptr, inner_stride, n,
                                               fmt_code, order, variance,
                                               out_bits)
                else:
                    with gil:
                        bits_n = _long_narrow_row(row_ptr, inner_stride, n,
                                                  half, fmt_code, order,
                                                  variance, out_bits)
                if half:
                    out16[i] = <uint16_t>bits_n
                else:
                    out32[i] = <uint32_t>bits_n
                for d in range(outer_ndim - 1, -1, -1):
                    idx[d] += 1
                    offset += outer_strides[d]
                    if idx[d] < outer_shape[d]:
                        break
                    offset -= outer_shape[d] * outer_strides[d]
                    idx[d] = 0
        result = raw_out.view(out_dtype).reshape(x.shape[:-1])
        return np.broadcast_to(result, shape).copy() if repeat else result[()]

    if raw_out is None:
        raw_out = np.empty(nrows, dtype=np.uint64)
    out64 = raw_out
    cdef bint aligned64_contig = native64 and inner_stride == 8
    cdef bint aligned64_strided = native64 and inner_stride > 8 and (inner_stride % 8 == 0)
    # A batch refusal does not invalidate earlier completed outputs or
    # their allocation. Resume at their actual source position.
    if base_w:
        idx[0] = base_w
        offset = base_w * outer_strides[0]
    if n > 128 and _window_layout(x):
        out = raw_out.view(np.float64)
        base_w = _level_windows[uint64_t](<const uint64_t *>base_ptr, n, nrows,
                                         outer_strides[0] // 8, order, fmt_code,
                                         variance, &out[0])
        if base_w == nrows:
            return out.base
        idx[0] = base_w
        offset = base_w*outer_strides[0]
    with nogil:
        if aligned64_contig and packed:
            for i in range(base_w, nrows):
                row_ptr = base_ptr + offset
                if floating and order <= 2 and n > 4096:
                    ok = ks_fields_c17(row_ptr, 8, <int>n, KS_FMT_F64,
                                       order, den, dbits, &fval)
                else:
                    ok = ks_short(<const uint64_t *>row_ptr, <int>n, order,
                                  mode, den, dbits, left, right, &fval)
                if ok:
                    out64[i] = _narrow_bits(fval, 64)
                else:
                    with gil:
                        out64[i] = _long_row_ptr(<const uint64_t *>row_ptr, 1,
                                                 n, order, fmt_code, mode,
                                                 variance)
                for d in range(outer_ndim - 1, -1, -1):
                    idx[d] += 1
                    offset += outer_strides[d]
                    if idx[d] < outer_shape[d]:
                        break
                    offset -= outer_shape[d] * outer_strides[d]
                    idx[d] = 0
        elif aligned64_contig:
            for i in range(base_w, nrows):
                with gil:
                    out64[i] = _long_row_ptr(<const uint64_t *>(base_ptr + offset),
                                             1, n, order, fmt_code, mode,
                                             variance)
                for d in range(outer_ndim - 1, -1, -1):
                    idx[d] += 1
                    offset += outer_strides[d]
                    if idx[d] < outer_shape[d]:
                        break
                    offset -= outer_shape[d] * outer_strides[d]
                    idx[d] = 0
        elif aligned64_strided:
            for i in range(base_w, nrows):
                row_ptr = base_ptr + offset
                if n <= 128:
                    ks_load_tile64(row_ptr, inner_stride, <size_t>n, fmt_code,
                                   small_buf)
                    ok = ks_short(small_buf, <int>n, order, mode, den, dbits,
                                  left, right, &fval)
                    if ok:
                        out64[i] = _narrow_bits(fval, 64)
                    else:
                        with gil:
                            out64[i] = _wide_row(row_ptr, inner_stride, n,
                                                 fmt_code, order, variance, 64)
                elif floating and order <= 2 and n < (1 << 21):
                    ok = ks_fields_c17(row_ptr, inner_stride, <int>n,
                                       KS_FMT_F64, order, den, dbits, &fval)
                    if ok:
                        out64[i] = _narrow_bits(fval, 64)
                    else:
                        with gil:
                            out64[i] = _long_row_ptr(<const uint64_t *>row_ptr,
                                                     inner_stride // 8, n,
                                                     order, fmt_code, mode,
                                                     variance)
                else:
                    with gil:
                        out64[i] = _long_row_ptr(<const uint64_t *>row_ptr,
                                                 inner_stride // 8, n, order,
                                                 fmt_code, mode, variance)
                for d in range(outer_ndim - 1, -1, -1):
                    idx[d] += 1
                    offset += outer_strides[d]
                    if idx[d] < outer_shape[d]:
                        break
                    offset -= outer_shape[d] * outer_strides[d]
                    idx[d] = 0
        else:
            for i in range(base_w, nrows):
                row_ptr = base_ptr + offset
                if n <= 128:
                    ks_load_tile64(row_ptr, inner_stride, <size_t>n, fmt_code,
                                   small_buf)
                    ok = ks_short(small_buf, <int>n, order, mode, den, dbits,
                                  left, right, &fval)
                    if ok:
                        out64[i] = _narrow_bits(fval, 64)
                    else:
                        with gil:
                            out64[i] = _wide_row(row_ptr, inner_stride, n,
                                                 fmt_code, order, variance, 64)
                else:
                    with gil:
                        out64[i] = _wide_row(row_ptr, inner_stride, n,
                                             fmt_code, order, variance, 64)
                for d in range(outer_ndim - 1, -1, -1):
                    idx[d] += 1
                    offset += outer_strides[d]
                    if idx[d] < outer_shape[d]:
                        break
                    offset -= outer_shape[d] * outer_strides[d]
                    idx[d] = 0
    result = raw_out.view(np.float64).reshape(x.shape[:-1])
    return np.broadcast_to(result, shape).copy() if repeat else result[()]
