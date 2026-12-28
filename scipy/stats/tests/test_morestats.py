# Author:  Travis Oliphant, 2002
#
# Further enhancements and tests added by numerous SciPy developers.
#
import pickle
import subprocess
import sys
import warnings
from fractions import Fraction
from functools import partial

import numpy as np
from numpy.exceptions import AxisError
from numpy.random import RandomState
from numpy.testing import (assert_almost_equal,
                           assert_array_almost_equal, assert_array_less,
                           assert_, assert_allclose, assert_equal)
import pytest
from pytest import raises as assert_raises

from scipy import optimize, stats, special
from scipy.stats._morestats import (_abw_state, _get_As_weibull, _Avals_weibull,
                                    _yeojohnson_transform)
from .common_tests import check_named_results
from .._hypotests import _get_wilcoxon_distr, _get_wilcoxon_distr2
from scipy.stats.contingency import _chi2_contingency_2d
from scipy.stats._ansari_swilk_statistics import swilk
from scipy.stats._binomtest import _binary_search_for_binom_tst
from scipy.stats._distr_params import distcont
from scipy.stats._axis_nan_policy import (SmallSampleWarning, too_small_1d_not_omit)

import scipy._external.array_api_extra as xpx
from scipy._lib._array_api import (is_torch, make_xp_test_case, eager_warns, xp_ravel,
                                   is_numpy, is_array_api_strict,
                                   is_jax, is_lazy_array)
from scipy._lib._array_api_no_0d import (
    xp_assert_close,
    xp_assert_equal,
    xp_assert_less,
)

lazy_xp_modules = [stats]
skip_xp_backends = pytest.mark.skip_xp_backends

distcont = dict(distcont)

# Matplotlib is not a scipy dependency but is optionally used in probplot, so
# check if it's available
# Do not select a backend here: plotting tests request the `mpl_agg` fixture
# instead (gh-3588).
try:
    import matplotlib.pyplot as plt
    have_matplotlib = True
except Exception:
    have_matplotlib = False


# test data gear.dat from NIST for Levene and Bartlett test
# https://www.itl.nist.gov/div898/handbook/eda/section3/eda3581.htm
g1 = [1.006, 0.996, 0.998, 1.000, 0.992, 0.993, 1.002, 0.999, 0.994, 1.000]
g2 = [0.998, 1.006, 1.000, 1.002, 0.997, 0.998, 0.996, 1.000, 1.006, 0.988]
g3 = [0.991, 0.987, 0.997, 0.999, 0.995, 0.994, 1.000, 0.999, 0.996, 0.996]
g4 = [1.005, 1.002, 0.994, 1.000, 0.995, 0.994, 0.998, 0.996, 1.002, 0.996]
g5 = [0.998, 0.998, 0.982, 0.990, 1.002, 0.984, 0.996, 0.993, 0.980, 0.996]
g6 = [1.009, 1.013, 1.009, 0.997, 0.988, 1.002, 0.995, 0.998, 0.981, 0.996]
g7 = [0.990, 1.004, 0.996, 1.001, 0.998, 1.000, 1.018, 1.010, 0.996, 1.002]
g8 = [0.998, 1.000, 1.006, 1.000, 1.002, 0.996, 0.998, 0.996, 1.002, 1.006]
g9 = [1.002, 0.998, 0.996, 0.995, 0.996, 1.004, 1.004, 0.998, 0.999, 0.991]
g10 = [0.991, 0.995, 0.984, 0.994, 0.997, 0.997, 0.991, 0.998, 1.004, 0.997]


# The loggamma RVS stream is changing due to gh-13349; this version
# preserves the old stream so that tests don't change.
def _old_loggamma_rvs(*args, **kwargs):
    return np.log(stats.gamma.rvs(*args, **kwargs))


class TestBayes_mvs:
    def test_basic(self):
        # Expected values in this test simply taken from the function.  For
        # some checks regarding correctness of implementation, see review in
        # gh-674
        data = [6, 9, 12, 7, 8, 8, 13]
        mean, var, std = stats.bayes_mvs(data)
        assert_almost_equal(mean.statistic, 9.0)
        assert_allclose(mean.minmax, (7.103650222492964, 10.896349777507034),
                        rtol=1e-6)

        assert_almost_equal(var.statistic, 10.0)
        assert_allclose(var.minmax, (3.1767242068607087, 24.45910381334018),
                        rtol=1e-09)

        assert_almost_equal(std.statistic, 2.9724954732045084, decimal=14)
        assert_allclose(std.minmax, (1.7823367265645145, 4.9456146050146312),
                        rtol=1e-14)

    def test_empty_input(self):
        assert_raises(ValueError, stats.bayes_mvs, [])

    def test_result_attributes(self):
        x = np.arange(15)
        attributes = ('statistic', 'minmax')
        res = stats.bayes_mvs(x)

        for i in res:
            check_named_results(i, attributes)


class TestMvsdist:
    def test_basic(self):
        data = [6, 9, 12, 7, 8, 8, 13]
        mean, var, std = stats.mvsdist(data)
        assert_almost_equal(mean.mean(), 9.0)
        assert_allclose(mean.interval(0.9), (7.103650222492964,
                                             10.896349777507034), rtol=1e-14)

        assert_almost_equal(var.mean(), 10.0)
        assert_allclose(var.interval(0.9), (3.1767242068607087,
                                            24.45910381334018), rtol=1e-09)

        assert_almost_equal(std.mean(), 2.9724954732045084, decimal=14)
        assert_allclose(std.interval(0.9), (1.7823367265645145,
                                            4.9456146050146312), rtol=1e-14)

    def test_empty_input(self):
        assert_raises(ValueError, stats.mvsdist, [])

    def test_bad_arg(self):
        # Raise ValueError if fewer than two data points are given.
        data = [1]
        assert_raises(ValueError, stats.mvsdist, data)

    def test_warns(self):
        # regression test for gh-5270
        # make sure there are no spurious divide-by-zero warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            [x.mean() for x in stats.mvsdist([1, 2, 3])]
            [x.mean() for x in stats.mvsdist([1, 2, 3, 4, 5])]


@make_xp_test_case(stats.shapiro)
class TestShapiro:
    def test_basic(self, xp):
        # reference values generated using R shapiro.test, e.g.
        # options(digits=16)
        # x = c(0.11, 7.87, 4.61, 10.14, 7.95, 3.14, 0.46,
        #       4.43, 0.21, 4.75, 0.71, 1.52, 3.24,
        #       0.93, 0.42, 4.97, 9.53, 4.55, 0.47, 6.66)
        # shapiro.test(x)
        x1 = [0.11, 7.87, 4.61, 10.14, 7.95, 3.14, 0.46,
              4.43, 0.21, 4.75, 0.71, 1.52, 3.24,
              0.93, 0.42, 4.97, 9.53, 4.55, 0.47, 6.66]
        shapiro_test = stats.shapiro(xp.asarray(x1))
        w, pw = shapiro_test
        xp_assert_close(w, xp.asarray(0.90047287931756))
        xp_assert_close(shapiro_test.statistic, xp.asarray(0.90047287931756))
        xp_assert_close(pw, xp.asarray(0.04208957522226))
        xp_assert_close(shapiro_test.pvalue, xp.asarray(0.04208957522226))

        x2 = [1.36, 1.14, 2.92, 2.55, 1.46, 1.06, 5.27, -1.11,
              3.48, 1.10, 0.88, -0.51, 1.46, 0.52, 6.20, 1.69,
              0.08, 3.67, 2.81, 3.49]
        shapiro_test = stats.shapiro(xp.asarray(x2))
        xp_assert_close(shapiro_test.statistic, xp.asarray(0.95902694603234))
        xp_assert_close(shapiro_test.pvalue, xp.asarray(0.5245979304707))

        x3 = stats.norm.rvs(loc=5, scale=3, size=100, random_state=12345678)
        shapiro_test = stats.shapiro(xp.asarray(x3.tolist()))
        xp_assert_close(shapiro_test.statistic, xp.asarray(0.97728027037175))
        xp_assert_close(shapiro_test.pvalue, xp.asarray(0.08143656270016))

    @pytest.mark.parametrize('dtype', [None, 'float32', 'float64'])
    def test_basic2(self, dtype, xp):
        # # Data from original paper; additional precision from R shapiro.test
        x4 = [0.139, 0.157, 0.175, 0.256, 0.344, 0.413, 0.503, 0.577, 0.614,
              0.655, 0.954, 1.392, 1.557, 1.648, 1.690, 1.994, 2.174, 2.206,
              3.245, 3.510, 3.571, 4.354, 4.980, 6.084, 8.351]
        dtype = {'dtype': dtype if dtype is None else getattr(xp, dtype)}
        W_expected = xp.asarray(0.83466627531817, **dtype)
        p_expected = xp.asarray(0.000913490481813, **dtype)
        shapiro_test = stats.shapiro(xp.asarray(x4, **dtype))
        xp_assert_close(shapiro_test.statistic, xp.asarray(W_expected, **dtype))
        xp_assert_close(shapiro_test.pvalue, xp.asarray(p_expected, **dtype))

    @skip_xp_backends('jax.numpy', reason='lazy backend -> limited input validation')
    @skip_xp_backends('dask.array', reason='lazy backend -> limited input validation')
    @pytest.mark.parametrize('x', ([], [1], [1, 2]))
    def test_not_enough_values(self, x, xp):
        with eager_warns(SmallSampleWarning, match=too_small_1d_not_omit, xp=xp):
            res = stats.shapiro(xp.asarray(x))
            xp_assert_equal(res.statistic, xp.asarray(xp.nan))
            xp_assert_equal(res.pvalue, xp.asarray(xp.nan))

    def test_nan_input(self, xp):
        x = xp.arange(10.)
        x = xpx.at(x)[9].set(xp.nan)

        shapiro_test = stats.shapiro(xp.asarray(x))
        xp_assert_equal(shapiro_test.statistic, xp.asarray(xp.nan))
        xp_assert_equal(shapiro_test.pvalue, xp.asarray(xp.nan))

    def test_gh14462(self, xp):
        # shapiro is theoretically location-invariant, but when the magnitude
        # of the values is much greater than the variance, there can be
        # numerical issues. Fixed by subtracting median from the data.
        # See gh-14462.
        trans_val, maxlog = stats.boxcox([122500, 474400, 110400])
        dtype = xp.float64  # we need some precision to work with
        res = stats.shapiro(xp.asarray(trans_val, dtype=dtype))

        # Reference from R:
        # options(digits=16)
        # x = c(0.00000000e+00, 3.39996924e-08, -6.35166875e-09)
        # shapiro.test(x)
        ref_statistic = xp.asarray(0.86468431705371, dtype=dtype)
        ref_pvalue = xp.asarray(0.2805581751566, dtype=dtype)

        xp_assert_close(res.statistic, ref_statistic, rtol=5e-7)
        xp_assert_close(res.pvalue, ref_pvalue, rtol=5e-7)

    def test_length_3_gh18322(self, xp):
        # gh-18322 reported that the p-value could be negative for input of
        # length 3. Check that this is resolved.
        res = stats.shapiro(xp.asarray([0.6931471805599453, 0.0, 0.0]))
        assert res.pvalue >= 0

        # R `shapiro.test` doesn't produce an accurate p-value in the case
        # above. Check that the formula used in `stats.shapiro` is not wrong.
        # options(digits=16)
        # x = c(-0.7746653110021126, -0.4344432067942129, 1.8157053280290931)
        # shapiro.test(x)
        x = [-0.7746653110021126, -0.4344432067942129, 1.8157053280290931]
        res = stats.shapiro(xp.asarray(x))
        xp_assert_close(res.statistic, xp.asarray(0.84658770645509))
        xp_assert_close(res.pvalue, xp.asarray(0.2313666489882))

    @pytest.mark.parametrize('n', [3, 4, 5, 8, 11, 20, 100, 200, 500, 1000, 2000, 5000])
    def test_against_as181(self, n, xp):
        rng = np.random.default_rng(n)
        x = rng.standard_normal(n)

        a = np.zeros(n // 2, dtype=np.float64)
        y = np.sort(x) - x[n // 2]
        ref_statistic, ref_pvalue, _ = swilk(y, a, 0)

        x = xp.asarray(x)
        res = stats.shapiro(x)
        ref_statistic = xp.asarray(ref_statistic, dtype=x.dtype)
        ref_pvalue = xp.asarray(ref_pvalue, dtype=x.dtype)

        xp_assert_close(res.statistic, ref_statistic, rtol=5e-7)
        xp_assert_close(res.pvalue, ref_pvalue, rtol=5e-7)


@make_xp_test_case(stats.anderson)
class TestAnderson:

    @pytest.mark.parametrize('dist',
                             ['gumbel_l', 'gumbel_r', 'logistic', 'weibull_min'])
    def test_input_validation_dist_batch(self, dist, xp):
        rng = np.random.default_rng(95432334703)
        x = xp.asarray(rng.random(size=(5, 100)))
        message_prefix = f"`dist='{dist}'` is not implemented for "
        message = message_prefix + ("batched input." if is_numpy(xp)
                                    else "the provided array type.")
        with pytest.raises(NotImplementedError, match=message):
            stats.anderson(x, dist, axis=-1)

    def test_input_validation_bad_dist(self, xp):
        x = xp.ones(10)
        with pytest.raises(ValueError, match='Invalid distribution'):
            stats.anderson(x, dist='plate_of_shrimp')

    def test_result_attributes(self, xp):
        rs = RandomState(1234567890)
        x = rs.standard_exponential(size=50)
        x = xp.asarray(x)
        res = stats.anderson(x)
        attributes = ('statistic', 'pvalue')
        check_named_results(res, attributes, xp=xp)

    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_normal(self, xp, dtype):
        rs = RandomState(1234567890)
        dtype = getattr(xp, dtype)

        x1 = rs.standard_exponential(size=50)
        x1 = xp.asarray(x1, dtype=dtype)
        res = stats.anderson(x1)
        xp_assert_equal(res.pvalue, xp.asarray(0.01, dtype=dtype))

        x2 = rs.standard_normal(size=50)
        x2 = xp.asarray(x2, dtype=dtype)
        res = stats.anderson(x2)
        xp_assert_less(-res.pvalue, -xp.asarray(0.05, dtype=dtype))

        v = xp.ones(10, dtype=dtype)
        v = xpx.at(v)[0].set(0.)
        A, _ = stats.anderson(v)
        # The expected statistic 3.208057 was computed independently of scipy.
        # For example, in R:
        #   > library(nortest)
        #   > v <- rep(1, 10)
        #   > v[1] <- 0
        #   > result <- ad.test(v)
        #   > result$statistic
        #          A
        #   3.208057
        xp_assert_close(A, xp.asarray(3.208057, dtype=dtype))

    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_expon(self, xp, dtype):
        rs = RandomState(1234567890)
        dtype = getattr(xp, dtype)

        x1 = rs.standard_exponential(size=50)
        x2 = rs.standard_normal(size=50)
        x1 = xp.asarray(x1, dtype=dtype)
        x2 = xp.asarray(x2, dtype=dtype)

        A, _ = stats.anderson(x1, 'expon')
         # reference values from SciPy 1.18
        xp_assert_less(A, xp.asarray(1.572, dtype=dtype))

        A, _ = stats.anderson(x2, 'expon')
        xp_assert_less(-A, -xp.asarray(1.936, dtype=dtype))

    def test_gumbel(self):
        # Regression test for gh-6306.  Before that issue was fixed,
        # this case would return a2=inf.
        v = np.ones(100)
        v[0] = 0.0
        a2, _ = stats.anderson(v, 'gumbel')
        # A brief reimplementation of the calculation of the statistic.
        n = len(v)
        xbar, s = stats.gumbel_l.fit(v)
        logcdf = stats.gumbel_l.logcdf(v, xbar, s)
        logsf = stats.gumbel_l.logsf(v, xbar, s)
        i = np.arange(1, n+1)
        expected_a2 = -n - np.mean((2*i - 1) * (logcdf + logsf[::-1]))

        assert_allclose(a2, expected_a2)

    def test_gumbel_l(self):
        # gh-2592, gh-6337
        # Adds support to 'gumbel_r' and 'gumbel_l' as valid inputs for dist.
        rs = RandomState(1234567890)
        x = rs.gumbel(size=100)
        A1, _ = stats.anderson(x, 'gumbel')
        A2, _ = stats.anderson(x, 'gumbel_l')

        assert_allclose(A2, A1)

    def test_gumbel_r(self):
        # gh-2592, gh-6337
        # Adds support to 'gumbel_r' and 'gumbel_l' as valid inputs for dist.
        rs = RandomState(1234567890)
        x1 = rs.gumbel(size=100)
        x2 = np.ones(100)
        # A constant array is a degenerate case and breaks gumbel_r.fit, so
        # change one value in x2.
        x2[0] = 0.996
        A1, _ = stats.anderson(x1, 'gumbel_r')
        A2, _ = stats.anderson(x2, 'gumbel_r')

        assert_array_less(A1, [0.86 , 1.018])  # values from SciPy 1.18
        assert_(A2 > 1.018)  # values from SciPy 1.18

    def test_weibull_min_case_A(self):
        # data and reference values from `anderson` reference [7]
        x = np.array([225, 171, 198, 189, 189, 135, 162, 135, 117, 162])
        res = stats.anderson(x, 'weibull_min')
        assert_allclose(res.statistic, 0.260, rtol=1e-3)
        assert res.statistic < 0.33  # values from SciPy 1.18

    def test_weibull_min_case_B(self):
        # From `anderson` reference [7]
        x = np.array([74, 57, 48, 29, 502, 12, 70, 21,
                      29, 386, 59, 27, 153, 26, 326])
        message = "Maximum likelihood estimation has converged to "
        with pytest.raises(ValueError, match=message):
            stats.anderson(x, 'weibull_min')

    def test_weibull_warning_error(self):
        # Check for warning message when there are too few observations
        # This is also an example in which an error occurs during fitting
        x = -np.array([225, 75, 57, 168, 107, 12, 61, 43, 29])
        wmessage = "Critical values of the test statistic are given for the..."
        emessage = "An error occurred while fitting the Weibull distribution..."
        wcontext = pytest.warns(UserWarning, match=wmessage)
        econtext = pytest.raises(ValueError, match=emessage)
        with wcontext, econtext:
            stats.anderson(x, 'weibull_min')

    def test_anderson_weibull_As(self):
        m = 1  # "when mi < 2, so that c > 0.5, the last line...should be used"
        assert_equal(_get_As_weibull(1/m), _Avals_weibull[-1])
        m = np.inf
        assert_equal(_get_As_weibull(1/m), _Avals_weibull[0])

    @pytest.mark.parametrize("dist, seed, statistic, pvalue", [
        ('norm', 45893496961,
         [0.64732893065, 0.60961089894, 1.18923899825, 0.74493160203, 0.37722093992],
         [0.09118613775, 0.11191418347, 0.01, 0.05054289312, 0.15]),
        ('expon', 45893502399,
         [1.44862480223, 0.80811541086, 0.95432334703, 1.96676416917, 1.92172696793],
         [0.03737809713, 0.15, 0.1349146277 , 0.01, 0.01104929362]),
    ])
    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_batch(self, dist, seed, statistic, pvalue, dtype, xp):
        # test_axis_nan_policy throws random data at `anderson`, which will almost
        # always result in p < 0.01. These seeds were chosen such that `anderson`
        # from SciPy 1.18 would produce one extreme pvalue (on either end) and
        # three nontrivial pvalues. The pvalues were interpolated using `np.interp`
        # with the non-rounded critical values.
        dtype = getattr(xp, dtype)
        rng = np.random.default_rng(seed)
        x = getattr(stats, dist).rvs(size=(5, 100), random_state=rng)

        x = xp.asarray(x, dtype=dtype)
        res = stats.anderson(x, dist=dist, axis=-1, method='interpolate')

        xp_assert_close(res.statistic, xp.asarray(statistic, dtype=dtype), atol=1e-10)
        xp_assert_close(res.pvalue, xp.asarray(pvalue, dtype=dtype), atol=1e-10)


@make_xp_test_case(stats.anderson)
class TestAndersonMethod:
    def test_method_input_validation(self, xp):
        message = "`method` must be either..."
        with pytest.raises(ValueError, match=message):
            stats.anderson(xp.asarray([1, 2, 3]), 'norm', method='ekki-ekki')

    def test_method_input_validation_method(self, xp):
        rng = np.random.default_rng(95432334703)
        x = xp.asarray(rng.random(size=(5, 100)))
        message_prefix = "The provided `method` is not implemented for "
        message = message_prefix + ("batched input." if is_numpy(xp)
                                    else "the provided array type.")
        with pytest.raises(NotImplementedError, match=message):
            stats.anderson(x, method=stats.MonteCarloMethod(rng=rng), axis=-1)

    def test_monte_carlo_method(self):
        rng = np.random.default_rng(94982389149239)

        message = "The `rvs` attribute..."
        with pytest.warns(UserWarning, match=message):
            method = stats.MonteCarloMethod(rvs=rng.random)
            stats.anderson([1, 2, 3], 'norm', method=method)

        message = "The `batch` attribute..."
        with pytest.warns(UserWarning, match=message):
            method = stats.MonteCarloMethod(batch=10)
            stats.anderson([1, 2, 3], 'norm', method=method)

        method = stats.MonteCarloMethod(n_resamples=9, rng=rng)
        res = stats.anderson([1, 2, 3], 'norm', method=method)
        ten_p = res.pvalue * 10
        # p-value will always be divisible by n_resamples + 1
        assert np.round(ten_p) == ten_p

        method = stats.MonteCarloMethod(rng=np.random.default_rng(23495984827))
        ref = stats.anderson([1, 2, 3, 4, 5], 'norm', method=method)
        method = stats.MonteCarloMethod(rng=np.random.default_rng(23495984827))
        res = stats.anderson([1, 2, 3, 4, 5], 'norm', method=method)
        assert res.pvalue == ref.pvalue  # same random state -> same p-value
        method = stats.MonteCarloMethod(rng=np.random.default_rng(23495984828))
        res = stats.anderson([1, 2, 3, 4, 5], 'norm', method=method)
        assert res.pvalue != ref.pvalue  # different random state -> different p-value

    @pytest.mark.parametrize('dist_name, seed',
        [('norm', 4202165767275),
         ('expon', 9094400417269),
         pytest.param('logistic', 3776634590070, marks=pytest.mark.xslow),
         pytest.param('gumbel_l', 7966588969335, marks=pytest.mark.xslow),
         pytest.param('gumbel_r', 1886450383828, marks=pytest.mark.xslow)])
    def test_method_consistency(self, dist_name, seed):
        dist = getattr(stats, dist_name)
        rng = np.random.default_rng(seed)
        x = dist.rvs(size=50, random_state=rng)
        ref = stats.anderson(x, dist_name, method='interpolate')
        res = stats.anderson(x, dist_name, method=stats.MonteCarloMethod(rng=rng))
        np.testing.assert_allclose(res.statistic, ref.statistic)
        np.testing.assert_allclose(res.pvalue, ref.pvalue, atol=0.005)

    @pytest.mark.parametrize('dist_name,significance_level,critical_values',
        # values from SciPy 1.18
        [('norm', [15, 10, 5, 2.5, 1], [0.552, 0.621, 0.74, 0.859, 1.019]),
         ('expon', [15, 10, 5, 2.5, 1], [0.905, 1.049, 1.305, 1.572, 1.936]),
         ('logistic', [25, 10, 5, 2.5, 1, 0.5],
          [0.424, 0.56 , 0.657, 0.765, 0.901, 1.005]),
         ('gumbel_l', [25, 10, 5, 2.5, 1], [0.461, 0.619, 0.736, 0.853, 1.009]),
         ('gumbel_r', [25, 10, 5, 2.5,  1], [0.461, 0.619, 0.736, 0.853, 1.009]),
         ('weibull_min', [0.5 , 0.75, 0.85, 0.9, 0.95, 0.975, 0.99, 0.995],
          [0.314, 0.428, 0.507, 0.569, 0.675, 0.78 , 0.921, 1.027])])
    def test_interpolate_saturation(self, dist_name, significance_level,
                                    critical_values):
        dist = getattr(stats, dist_name)
        rng = np.random.default_rng(4202165767276)
        args = (3.5,) if dist_name == 'weibull_min' else tuple()
        x = dist.rvs(*args, size=50, random_state=rng)

        res = stats.anderson(x, dist_name)
        pvalues = (1 - np.asarray(significance_level) if dist_name == 'weibull_min'
                   else np.asarray(significance_level) / 100)
        pvalue_min = np.min(pvalues)
        pvalue_max = np.max(pvalues)
        statistic_min = np.min(critical_values)
        statistic_max = np.max(critical_values)

        # data drawn from distribution -> low statistic / high p-value
        res = stats.anderson(x, dist_name, method='interpolate')
        assert res.statistic < statistic_min
        assert res.pvalue == pvalue_max

        # data not from distribution -> high statistic / low p-value
        res = stats.anderson(rng.random(size=50), dist_name, method='interpolate')
        assert res.statistic > statistic_max
        assert res.pvalue == pvalue_min


@make_xp_test_case(stats.anderson_ksamp)
class TestAndersonKSamp:
    @pytest.mark.parametrize('variant, Tk, p', [('right', 4.449, 0.0021),
                                                ('midrank', 4.480, 0.002),
                                                # 'continuous' reference: SciPy 1.18
                                                ('continuous', 4.5785, 0.001967)])
    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_example1(self, variant, Tk, p, dtype, xp):
        # Example data from Scholz & Stephens (1987), originally
        # published in Lehmann (1995, Nonparametrics, Statistical
        # Methods Based on Ranks, p. 309)
        dtype = dict(dtype=getattr(xp, dtype))
        t1 = xp.asarray([38.7, 41.5, 43.8, 44.5, 45.5, 46.0, 47.7, 58.0], **dtype)
        t2 = xp.asarray([39.2, 39.3, 39.7, 41.4, 41.8, 42.9, 43.3, 45.8], **dtype)
        t3 = xp.asarray([34.0, 35.0, 39.0, 40.0, 43.0, 43.0, 44.0, 45.0], **dtype)
        t4 = xp.asarray([34.0, 34.8, 34.8, 35.4, 37.2, 37.8, 41.2, 42.8], **dtype)
        res = stats.anderson_ksamp((t1, t2, t3, t4), variant=variant)

        xp_assert_close(res.statistic, xp.asarray(Tk, **dtype), atol=1e-3)
        xp_assert_close(res.pvalue, xp.asarray(p, **dtype), atol=0.00025)

        attributes = ('statistic', 'pvalue')
        check_named_results(res, attributes, xp=xp)

    @pytest.mark.xslow
    @pytest.mark.parametrize('variant, Tk, p', [('midrank', 3.294, 0.0041),
                                                ('right', 3.288, 0.0041),
                                                # 'continuous' reference: SciPy 1.18
                                                ('continuous', 3.4569, 0.0032)])
    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_example2(self, variant, Tk, p, dtype, xp):
        # Example data taken from an earlier technical report of
        # Scholz and Stephens
        dtype = dict(dtype=getattr(xp, dtype))
        t1 = [194, 15, 41, 29, 33, 181]
        t2 = [413, 14, 58, 37, 100, 65, 9, 169, 447, 184, 36, 201, 118]
        t3 = [34, 31, 18, 18, 67, 57, 62, 7, 22, 34]
        t4 = [90, 10, 60, 186, 61, 49, 14, 24, 56, 20, 79, 84, 44, 59, 29,
              118, 25, 156, 310, 76, 26, 44, 23, 62]
        t5 = [130, 208, 70, 101, 208]
        t6 = [74, 57, 48, 29, 502, 12, 70, 21, 29, 386, 59, 27]
        t7 = [55, 320, 56, 104, 220, 239, 47, 246, 176, 182, 33]
        t8 = [23, 261, 87, 7, 120, 14, 62, 47, 225, 71, 246, 21, 42, 20, 5,
              12, 120, 11, 3, 14, 71, 11, 14, 11, 16, 90, 1, 16, 52, 95]
        t9 = [97, 51, 11, 4, 141, 18, 142, 68, 77, 80, 1, 16, 106, 206, 82,
              54, 31, 216, 46, 111, 39, 63, 18, 191, 18, 163, 24]
        t10 = [50, 44, 102, 72, 22, 39, 3, 15, 197, 188, 79, 88, 46, 5, 5, 36,
               22, 139, 210, 97, 30, 23, 13, 14]
        t11 = [359, 9, 12, 270, 603, 3, 104, 2, 438]
        t12 = [50, 254, 5, 283, 35, 12]
        t13 = [487, 18, 100, 7, 98, 5, 85, 91, 43, 230, 3, 130]
        t14 = [102, 209, 14, 57, 54, 32, 67, 59, 134, 152, 27, 14, 230, 66,
               61, 34]

        samples = (t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14)
        samples = [xp.asarray(sample, **dtype) for sample in samples]

        res = stats.anderson_ksamp(samples, variant=variant)
        xp_assert_close(res.statistic, xp.asarray(Tk, **dtype), atol=1e-3)
        xp_assert_close(res.pvalue, xp.asarray(p, **dtype), atol=0.00025)

        if not is_numpy(xp):
            return

        rng = np.random.default_rng(6989860141921615054)
        method = stats.PermutationMethod(n_resamples=9999, rng=rng)
        res2 = stats.anderson_ksamp(samples, variant=variant, method=method)
        xp_assert_close(res2.statistic, res.statistic)
        atol = 1e-3 if variant == 'continuous' else 6e-4
        xp_assert_close(res2.pvalue, res.pvalue, atol=atol)

    def test_R_kSamples(self, xp):
        # test values generates with R package kSamples
        # package version 1.2-6 (2017-06-14)
        # r1 = 1:100
        # continuous case (no ties) --> version  1
        # res <- kSamples::ad.test(r1, r1 + 40.5)
        # res$ad[1, "T.AD"] #  41.105
        # res$ad[1, " asympt. P-value"] #  5.8399e-18
        #
        # discrete case (ties allowed) --> version  2 (here: midrank=True)
        # res$ad[2, "T.AD"] #  41.235
        #
        # res <- kSamples::ad.test(r1, r1 + .5)
        # res$ad[1, "T.AD"] #  -1.2824
        # res$ad[1, " asympt. P-value"] #  1
        # res$ad[2, "T.AD"] #  -1.2944
        #
        # res <- kSamples::ad.test(r1, r1 + 7.5)
        # res$ad[1, "T.AD"] # 1.4923
        # res$ad[1, " asympt. P-value"] # 0.077501
        #
        # res <- kSamples::ad.test(r1, r1 + 6)
        # res$ad[2, "T.AD"] # 0.63892
        # res$ad[2, " asympt. P-value"] # 0.17981
        #
        # res <- kSamples::ad.test(r1, r1 + 11.5)
        # res$ad[1, "T.AD"] # 4.5042
        # res$ad[1, " asympt. P-value"] # 0.00545
        #
        # res <- kSamples::ad.test(r1, r1 + 13.5)
        # res$ad[1, "T.AD"] # 6.2982
        # res$ad[1, " asympt. P-value"] # 0.00118
        dtype = xp.float64

        x1 = xp.linspace(1, 100, 100, dtype=dtype)
        # test case: different distributions;p-value floored at 0.001
        # test case for issue #5493 / #8536
        with pytest.warns(UserWarning, match='p-value floored'):
            s, p = stats.anderson_ksamp([x1, x1 + 40.5], variant="right")
        xp_assert_close(s, xp.asarray(41.105, dtype=dtype), atol=1e-3)
        xp_assert_close(p, xp.asarray(0.001, dtype=dtype))

        with pytest.warns(UserWarning, match='p-value floored'):
            s, p = stats.anderson_ksamp([x1, x1 + 40.5])
        xp_assert_close(s, xp.asarray(41.235, dtype=dtype), atol=1e-3)
        xp_assert_close(p, xp.asarray(0.001, dtype=dtype))

        # test case: similar distributions --> p-value capped at 0.25
        with pytest.warns(UserWarning, match='p-value capped'):
            s, p = stats.anderson_ksamp([x1, x1 + .5], variant="right")
        xp_assert_close(s, xp.asarray(-1.2824, dtype=dtype), atol=1e-3)
        xp_assert_close(p, xp.asarray(0.25, dtype=dtype))

        # test case: similar distributions --> p-value capped at 0.25
        with pytest.warns(UserWarning, match='p-value capped'):
            s, p = stats.anderson_ksamp([x1, x1 + .5])
        xp_assert_close(s, xp.asarray(-1.2944, dtype=dtype), atol=1e-3)
        xp_assert_close(p, xp.asarray(0.25, dtype=dtype))

        # test case: check interpolated p-value in [0.01, 0.25] (no ties)
        s, p = stats.anderson_ksamp([x1, x1 + 7.5], variant="right")
        xp_assert_close(s, xp.asarray(1.4923, dtype=dtype), atol=1e-4)
        xp_assert_close(p, xp.asarray(0.0775, dtype=dtype), atol=0.005, rtol=0)

        # test case: check interpolated p-value in [0.01, 0.25] (w/ ties)
        s, p = stats.anderson_ksamp([x1, x1 + 6])
        xp_assert_close(s, xp.asarray(0.6389, dtype=dtype), atol=1e-4)
        xp_assert_close(p, xp.asarray(0.1798, dtype=dtype), atol=0.005, rtol=0)

        # test extended critical values for p=0.001 and p=0.005
        s, p = stats.anderson_ksamp([x1, x1 + 11.5], variant="right")
        xp_assert_close(s, xp.asarray(4.5042, dtype=dtype), atol=1e-4)
        xp_assert_close(p, xp.asarray(0.00545, dtype=dtype), atol=0.005, rtol=0)

        s, p = stats.anderson_ksamp([x1, x1 + 13.5], variant="right")
        xp_assert_close(s, xp.asarray(6.2982, dtype=dtype), atol=1e-4)
        xp_assert_close(p, xp.asarray(0.00118, dtype=dtype), atol=0.0001, rtol=0)

    def test_not_enough_samples(self, xp):
        message = "`anderson_ksamp` needs at least two samples."
        with pytest.raises(ValueError, match=message):
            stats.anderson_ksamp((xp.ones(5),))

    def test_no_distinct_observations(self, xp):
        message = "`anderson_ksamp` needs more than one..."
        with pytest.raises(ValueError, match=message):
            stats.anderson_ksamp((xp.ones(5), xp.ones(5)))

    def test_empty_sample(self, xp):
        message = 'One or more sample arguments...'
        with pytest.warns(SmallSampleWarning, match=message):
            res = stats.anderson_ksamp((xp.ones(5), xp.asarray([])))
        xp_assert_equal(res.statistic, xp.asarray(np.nan))
        xp_assert_equal(res.pvalue, xp.asarray(np.nan))

    def test_variant_input_validation(self, xp):
        x = xp.arange(10)
        message = "`variant` must be one of 'midrank', 'right', or 'continuous'."
        with pytest.raises(ValueError, match=message):
            stats.anderson_ksamp((x, x), variant='Camelot')

    @pytest.mark.parametrize('n_samples', [2, 3])
    def test_variant_continuous(self, n_samples, xp):
        rng = np.random.default_rng(20182053007)
        samples = rng.random((n_samples, 15)) + 0.1*np.arange(n_samples)[:, np.newaxis]
        samples = [xp.asarray(sample) for sample in samples]
        ref = stats.anderson_ksamp(samples, variant='right')
        res = stats.anderson_ksamp(samples, variant='continuous')
        xp_assert_close(res.statistic, ref.statistic)
        xp_assert_close(res.pvalue, ref.pvalue)

    def test_vectorized(self, xp):
        rng = np.random.default_rng(2341589258312)
        x = xp.asarray(rng.random((3, 20)))
        y = xp.asarray(rng.random((3, 21)) + 1e-1)
        kwargs = dict(variant='continuous', axis=-1)
        method = stats.PermutationMethod(rng=rng)
        ref = stats.anderson_ksamp((x, y), **kwargs)
        res = stats.anderson_ksamp((x, y), **kwargs, method=method)
        xp_assert_close(res.statistic, ref.statistic)
        xp_assert_close(res.pvalue, ref.pvalue, atol=5e-3)
        assert xp.all(res.pvalue < 0.25) and xp.all(res.pvalue > 0.001)

    # Check that lists are still accepted and converted to NumPy arrays
    def test_accepts_lists(self):
        rng = np.random.default_rng(20182053007)
        samples = rng.random((2, 15))
        ref = stats.anderson_ksamp(samples)
        res = stats.anderson_ksamp(samples.tolist())
        assert_allclose(res.statistic, ref.statistic)
        assert_allclose(res.pvalue, ref.pvalue)

    def test_invalid_method(self, xp):
        rng = np.random.default_rng(20182053007)
        samples = [rng.random(15), rng.random(15)]
        message = "`method` must be `None` or an instance of `PermutationMethod`."
        with pytest.raises(ValueError, match=message):
            stats.anderson_ksamp(samples, method='coconut')


@make_xp_test_case(stats.ansari)
class TestAnsari:

    def test_small(self, xp):
        x = xp.asarray([1, 2, 3, 3, 4])
        y = xp.asarray([3, 2, 6, 1, 6, 1, 4, 1])
        W, pval = stats.ansari(x, y, method='asymptotic')
        xp_assert_close(W, xp.asarray(23.5))
        xp_assert_close(pval, xp.asarray(0.13499256881897437))

    def test_approx(self, xp):
        ramsay = xp.asarray([111, 107, 100, 99, 102, 106, 109, 108, 104, 99,
                             101, 96, 97, 102, 107, 113, 116, 113, 110, 98])
        parekh = xp.asarray([107, 108, 106, 98, 105, 103, 110, 105, 104,
                             100, 96, 108, 103, 104, 114, 114, 113, 108,
                             106, 99])

        W, pval = stats.ansari(ramsay, parekh, method='asymptotic')
        xp_assert_close(W, xp.asarray(185.5))
        xp_assert_close(pval, xp.asarray(0.18145819972867083))

    def test_exact(self, xp):
        x, y = xp.asarray([1, 2, 3, 4]), xp.asarray([15, 5, 20, 8, 10, 12])
        W, pval = stats.ansari(x, y, method='exact')
        xp_assert_close(W, xp.asarray(10.0))
        xp_assert_close(pval, xp.asarray(0.533333333333333333))

    @pytest.mark.parametrize('args', [([], [1.]), ([1.], [])])
    def test_bad_arg(self, args, xp):
        args = [xp.asarray(arg) for arg in args]
        with pytest.warns(SmallSampleWarning, match=too_small_1d_not_omit):
            res = stats.ansari(*args)
            xp_assert_equal(res.statistic, xp.asarray(xp.nan))
            xp_assert_equal(res.pvalue, xp.asarray(xp.nan))

    def test_bad_alternative(self, xp):
        # invalid value for alternative must raise a ValueError
        x1 = xp.asarray([1, 2, 3, 4])
        x2 = xp.asarray([5, 6, 7, 8])
        match = "'alternative' must be 'two-sided'"
        with assert_raises(ValueError, match=match):
            stats.ansari(x1, x2, alternative='foo')

    def test_alternative_exact(self, xp):
        x1 = xp.asarray([-5, 1, 5, 10, 15, 20, 25.])  # high scale, loc=10
        x2 = xp.asarray([7.5, 8.5, 9.5, 10.5, 11.5, 12.5])  # low scale, loc=10
        # ratio of scales is greater than 1. So, the
        # p-value must be high when `alternative='less'`
        # and low when `alternative='greater'`.
        statistic, pval = stats.ansari(x1, x2, method='exact')
        pval_l = stats.ansari(x1, x2, alternative='less', method='exact').pvalue
        pval_g = stats.ansari(x1, x2, alternative='greater', method='exact').pvalue
        assert pval_l > 0.95
        assert pval_g < 0.05  # level of significance.
        # also check if the p-values sum up to 1 plus the probability
        # mass under the calculated statistic.
        prob = _abw_state.a.pmf(float(statistic), x1.shape[0], x2.shape[0])
        prob = xp.asarray(float(prob))
        xp_assert_close(pval_g + pval_l, 1 + prob, atol=1e-12)
        # also check if one of the one-sided p-value equals half the
        # two-sided p-value and the other one-sided p-value is its
        # compliment.
        xp_assert_close(pval_g, pval/2, atol=1e-12)
        xp_assert_close(pval_l, 1+prob-pval/2, atol=1e-12)
        # sanity check. The result should flip if
        # we exchange x and y.
        pval_l_reverse = stats.ansari(x2, x1, alternative='less',
                                      method='exact').pvalue
        pval_g_reverse = stats.ansari(x2, x1, alternative='greater',
                                      method='exact').pvalue
        assert pval_l_reverse < 0.05
        assert pval_g_reverse > 0.95

    @pytest.mark.parametrize(
        'x, y, alternative, expected',
        # the tests are designed in such a way that the
        # if else statement in ansari test for exact
        # mode is covered.
        [([1, 2, 3, 4], [5, 6, 7, 8], 'less', 0.6285714285714),
         ([1, 2, 3, 4], [5, 6, 7, 8], 'greater', 0.6285714285714),
         ([1, 2, 3], [4, 5, 6, 7, 8], 'less', 0.8928571428571),
         ([1, 2, 3], [4, 5, 6, 7, 8], 'greater', 0.2857142857143),
         ([1, 2, 3, 4, 5], [6, 7, 8], 'less', 0.2857142857143),
         ([1, 2, 3, 4, 5], [6, 7, 8], 'greater', 0.8928571428571)]
    )
    def test_alternative_exact_with_R(self, x, y, alternative, expected, xp):
        # testing with R on arbitrary data
        # Sample R code used for the third test case above:
        # ```R
        # > options(digits=16)
        # > x <- c(1,2,3)
        # > y <- c(4,5,6,7,8)
        # > ansari.test(x, y, alternative='less', exact=TRUE)
        #
        #     Ansari-Bradley test
        #
        # data:  x and y
        # AB = 6, p-value = 0.8928571428571
        # alternative hypothesis: true ratio of scales is less than 1
        #
        # ```
        x, y = xp.asarray(x), xp.asarray(y)
        pval = stats.ansari(x, y, alternative=alternative, method='exact').pvalue
        xp_assert_close(pval, xp.asarray(expected), atol=1e-12)

    def test_alternative_approx(self, xp):
        # intuitive tests for approximation
        x1 = xp.asarray(stats.norm.rvs(0, 5, size=100, random_state=123))
        x2 = xp.asarray(stats.norm.rvs(0, 2, size=100, random_state=123))
        # for m > 55 or n > 55, the test should automatically
        # switch to approximation.
        pval_l = stats.ansari(x1, x2, alternative='less', method='asymptotic').pvalue
        pval_g = stats.ansari(x1, x2, alternative='greater', method='asymptotic').pvalue
        xp_assert_close(pval_l, xp.asarray(1.0, dtype=xp.float64), atol=1e-12)
        xp_assert_close(pval_g, xp.asarray(0.0, dtype=xp.float64), atol=1e-12)
        # also check if one of the one-sided p-value equals half the
        # two-sided p-value and the other one-sided p-value is its
        # compliment.
        x1 = xp.asarray(stats.norm.rvs(0, 2, size=60, random_state=123))
        x2 = xp.asarray(stats.norm.rvs(0, 1.5, size=60, random_state=123))
        pval = stats.ansari(x1, x2, method='asymptotic').pvalue
        pval_l = stats.ansari(x1, x2, alternative='less', method='asymptotic').pvalue
        pval_g = stats.ansari(x1, x2, alternative='greater', method='asymptotic').pvalue
        xp_assert_close(pval_g, pval/2, atol=1e-12)
        xp_assert_close(pval_l, 1-pval/2, atol=1e-12)

    @pytest.mark.parametrize('dtype', [None, 'float32', 'float64'])
    @pytest.mark.parametrize('n', [10, 100])  # affects code path
    @pytest.mark.parametrize('ties', [False, True])  # affects code path
    def test_dtypes(self, dtype, n, ties, xp):
        if is_jax(xp) and dtype != 'float64':
            pytest.xfail("p-value calculation works natively with 'float64 only")
        dtype = xpx.default_dtype(xp) if dtype is None else getattr(xp, dtype)
        rng = np.random.default_rng(78587342806484)
        x, y = rng.integers(6, size=(2, n)) if ties else rng.random(size=(2, n))
        method = {'method': 'exact' if ((n <= 55) and not ties) else 'asymptotic'}
        ref = stats.ansari(x, y, **method)
        res = stats.ansari(xp.asarray(x, dtype=dtype), xp.asarray(y, dtype=dtype),
                           **method)
        xp_assert_close(res.statistic, xp.asarray(ref.statistic, dtype=dtype))
        xp_assert_close(res.pvalue, xp.asarray(ref.pvalue, dtype=dtype))

    @pytest.mark.parametrize('alternative', ['less', 'greater', 'two-sided'])
    def test_permutation_method(self, alternative, xp):
        # test that permutation test can reproduce results of method='exact',
        # but can also be configured to perform randomized test
        rng = np.random.default_rng(6123643029)
        x = xp.asarray(rng.random(7).tolist())
        y = xp.asarray(rng.random(6).tolist())
        res = stats.ansari(x, y, alternative=alternative,
                           method=stats.PermutationMethod(rng=rng))
        ref = stats.ansari(x, y, alternative=alternative, method='exact')
        xp_assert_close(res.statistic, xp.asarray(ref.statistic))
        xp_assert_close(res.pvalue, xp.asarray(ref.pvalue))

        if not is_lazy_array(x):  # randomized permutation test has side-effects
            res = stats.ansari(x, y, alternative=alternative,
                               method=stats.PermutationMethod(rng=rng, n_resamples=99))
            xp_assert_close(res.statistic, xp.asarray(ref.statistic))
            assert res.pvalue != ref.pvalue
            assert res.pvalue == xp.round(res.pvalue*100)/100  # 99+1 in denominator

    def test_method(self, xp):
        # test that `method` selection works and 'auto' behaves as expected
        # expected p-values computed with `ansari.test` (R)
        # e.g. `ansari.test(x, y, exact=False)`
        rng = np.random.default_rng(6123643029)

        if is_jax(xp):
            message = "`method` must be 'exact', 'asymptotic', or an instance..."
            with pytest.raises(ValueError, match=message):
                stats.ansari(xp.zeros(4), xp.ones(5))
            return

        # default is exact, but asymptotic can be selected
        x = xp.asarray(rng.random(54).tolist())
        y = xp.asarray(rng.random(54).tolist())
        res1 = stats.ansari(x, y)
        res2 = stats.ansari(x, y, method='exact')
        res3 = stats.ansari(x, y, method='asymptotic')
        xp_assert_close(res1.pvalue, res2.pvalue)
        xp_assert_close(res3.pvalue, xp.asarray(0.01259674075933))

        # default is asymptotic, but exact can be selected
        x = xp.asarray(rng.random(55).tolist())
        y = xp.asarray(rng.random(55).tolist())
        res1 = stats.ansari(x, y)
        res2 = stats.ansari(x, y, method='asymptotic')
        res3 = stats.ansari(x, y, method='exact')
        xp_assert_close(res1.pvalue, res2.pvalue)
        xp_assert_close(res3.pvalue, xp.asarray(0.7613489076855))

        # default is asymptotic because of ties
        x = xp.asarray(rng.integers(10, size=20).tolist())
        y = xp.asarray(rng.integers(10, size=20).tolist())
        res1 = stats.ansari(x, y)
        res2 = stats.ansari(x, y, method='asymptotic')
        xp_assert_close(res1.pvalue, res2.pvalue)


@make_xp_test_case(stats.bartlett)
class TestBartlett:
    def test_data(self, xp):
        # https://www.itl.nist.gov/div898/handbook/eda/section3/eda357.htm
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [xp.asarray(arg) for arg in args]
        T, pval = stats.bartlett(*args)
        xp_assert_close(T, xp.asarray(20.78587342806484))
        xp_assert_close(pval, xp.asarray(0.0136358632781))

    def test_too_few_args(self, xp):
        message = "Must enter at least two input sample vectors."
        with pytest.raises(ValueError, match=message):
            stats.bartlett(xp.asarray([1.]))

    def test_result_attributes(self, xp):
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [xp.asarray(arg) for arg in args]
        res = stats.bartlett(*args)
        attributes = ('statistic', 'pvalue')
        check_named_results(res, attributes, xp=xp)

    @pytest.mark.filterwarnings("ignore:invalid value encountered")  # Dask
    def test_empty_arg(self, xp):
        args = (g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, [])
        args = [xp.asarray(arg) for arg in args]

        with eager_warns(SmallSampleWarning, match=too_small_1d_not_omit, xp=xp):
            res = stats.bartlett(*args)

        NaN = xp.asarray(xp.nan)
        xp_assert_equal(res.statistic, NaN)
        xp_assert_equal(res.pvalue, NaN)

    def test_negative_pvalue_gh21152(self, xp):
        a = xp.asarray([10.1, 10.2, 10.3, 10.4], dtype=xp.float32)
        b = xp.asarray([10.15, 10.25, 10.35, 10.45], dtype=xp.float32)
        c = xp.asarray([10.05, 10.15, 10.25, 10.35], dtype=xp.float32)
        res = stats.bartlett(a, b, c)
        assert xp.all(res.statistic >= 0)


@make_xp_test_case(stats.levene)
class TestLevene:

    def test_data(self, xp):
        # https://www.itl.nist.gov/div898/handbook/eda/section3/eda35a.htm
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [xp.asarray(arg) for arg in args]
        W, pval = stats.levene(*args)
        xp_assert_close(W, xp.asarray(1.7059176930008939))
        xp_assert_close(pval, xp.asarray(0.0990829755522))

    def test_mean(self, xp):
        # numbers from R: leveneTest in package car
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [xp.asarray(arg) for arg in args]
        W, pval = stats.levene(*args, center="mean")
        xp_assert_close(W, xp.asarray(2.15945985647285))
        xp_assert_close(pval, xp.asarray(0.032236826559783))

    def test_trimmed1(self, xp):
        # Test that center='trimmed' gives the same result as center='mean'
        # when proportiontocut=0.
        args = (xp.asarray(g1), xp.asarray(g2), xp.asarray(g3))
        W1, pval1 = stats.levene(*args, center='mean')
        W2, pval2 = stats.levene(*args, center='trimmed', proportiontocut=0.0)
        xp_assert_close(W1, W2)
        xp_assert_close(pval1, pval2)

    def test_trimmed2(self, xp):
        # numbers from R: leveneTest in package car
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [xp.asarray(arg) for arg in args]
        W, pval = stats.levene(*args, center="trimmed", proportiontocut=0.25)
        xp_assert_close(W, xp.asarray(2.07712845686874))
        xp_assert_close(pval, xp.asarray(0.0397269688035377))

    def test_equal_mean_median(self, xp):
        x = np.linspace(-1, 1, 21)
        rng = np.random.default_rng(4058827756)
        x2 = rng.permutation(x)
        y = x**3
        x, x2, y = xp.asarray(x), xp.asarray(x2), xp.asarray(y)
        W1, pval1 = stats.levene(x, y, center='mean')
        W2, pval2 = stats.levene(x2, y, center='median')
        xp_assert_close(W1, W2)
        xp_assert_close(pval1, pval2)

    def test_bad_center_value(self, xp):
        x = xp.linspace(-1, 1, 21)
        message = "center must be 'mean', 'median' or 'trimmed'."
        with pytest.raises(ValueError, match=message):
            stats.levene(x, x, center='trim')

    def test_too_few_args(self, xp):
        message = "Must provide at least two samples."
        with pytest.raises(ValueError, match=message):
            stats.levene(xp.asarray([1]))

    def test_result_attributes(self, xp):
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [xp.asarray(arg) for arg in args]
        res = stats.levene(*args)
        attributes = ('statistic', 'pvalue')
        check_named_results(res, attributes, xp=xp)


@make_xp_test_case(stats.binomtest)
class TestBinomTest:
    """Tests for stats.binomtest."""

    # Expected results here are from R binom.test, e.g.
    # options(digits=16)
    # binom.test(484, 967, p=0.48)
    @skip_xp_backends("jax.numpy", reason="'two-sided' is incompatible with JAX")
    @pytest.mark.parametrize("k, n, p, ref, rtol",
                             # aarch64 observed rtol: 1.5e-11
                             [(10079999, 21000000, 0.48, 1.0, 1e-10),
                              (10079990, 21000000, 0.48, 0.9966892187965, 1e-10),
                              (10080009, 21000000, 0.48, 0.9970377203856, 1e-10),
                              (10080017, 21000000, 0.48, 0.9940754817328, 1e-9)])
    def test_two_sided_pvalues1(self, k, n, p, ref, rtol, xp):
        # `tol` could be stricter on most architectures, but the value
        # here is limited by accuracy of `binom.cdf` for large inputs on
        # Linux_Python_37_32bit_full and aarch64
        dtype = xp.float64  # because this tests precision
        res = stats.binomtest(k, n, xp.asarray(p, dtype=dtype))
        xp_assert_close(res.pvalue, xp.asarray(ref, dtype=dtype), rtol=rtol)

    @skip_xp_backends("jax.numpy", reason="'two-sided' is incompatible with JAX")
    @pytest.mark.parametrize("k, n, p, ref, rtol",
                             # no aarch64 failure with 1e-15, preemptive bump
                             [(9, 21, 0.48, 0.6689672431939, 1e-10),
                              (4, 21, 0.48, 0.0081395634521, 1e-10),
                              (11, 21, 0.48, 0.8278629664608, 1e-10),
                              (7, 21, 0.48, 0.1966772901718, 1e-10),
                              (3, 10, 0.5, 0.34375, 1e-10),
                              (2, 2, 0.4, 0.16, 1e-10),
                              (2, 4, 0.3, 0.5884, 1e-10)])
    def test_two_sided_pvalues2(self, k, n, p, ref, rtol, xp):
        dtype = xp.float64  # because this tests precision
        res = stats.binomtest(k, n, xp.asarray(p, dtype=dtype))
        xp_assert_close(res.pvalue, xp.asarray(ref, dtype=dtype), rtol=rtol)

    @skip_xp_backends("jax.numpy", reason="'two-sided' is incompatible with JAX")
    @pytest.mark.parametrize("k, n, p, ref, rtol",
                             # no aarch64 failure with 1e-15, preemptive bump
                             [(484, 967, 0.5, 1.0, 1e-10),
                              (3, 47, 3/47, 1.0, 1e-10),
                              (13, 46, 13/46, 1.0, 1e-10),
                              (15, 44, 15/44, 1.0, 1e-10),
                              (7, 13, 0.5, 1.0, 1e-10),
                              (6, 11, 0.5, 1.0, 1e-10)])
    def test_edge_cases(self, k, n, p, ref, rtol, xp):
        dtype = xp.float64
        res = stats.binomtest(k, n, xp.asarray(p, dtype=dtype))
        xp_assert_close(res.pvalue, xp.asarray(ref, dtype=dtype), rtol=rtol)

    # tests private function, so leave NumPy-only
    def test_binary_srch_for_binom_tst(self):
        # Test that old behavior of binomtest is maintained
        # by the new binary search method in cases where d
        # exactly equals the input on one side.
        n = 10
        p = 0.5
        k = 3
        # First test for the case where k > mode of PMF
        i = np.arange(np.ceil(p * n), n+1)
        d = stats.binom.pmf(k, n, p)
        # Old way of calculating y, probably consistent with R.
        y1 = np.sum(stats.binom.pmf(i, n, p) <= d, axis=0)
        # New way with binary search.
        ix = _binary_search_for_binom_tst(lambda x1:
                                          -stats.binom.pmf(x1, n, p),
                                          -d, np.ceil(p * n), n, xp=np)
        y2 = n - ix + int(d == stats.binom.pmf(ix, n, p))
        assert_allclose(y1, y2, rtol=1e-9)
        # Now test for the other side.
        k = 7
        i = np.arange(np.floor(p * n) + 1)
        d = stats.binom.pmf(k, n, p)
        # Old way of calculating y.
        y1 = np.sum(stats.binom.pmf(i, n, p) <= d, axis=0)
        # New way with binary search.
        ix = _binary_search_for_binom_tst(lambda x1:
                                          stats.binom.pmf(x1, n, p),
                                          d, 0, np.floor(p * n), xp=np)
        y2 = ix + 1
        assert_allclose(y1, y2, rtol=1e-9)

    # Expected results here are from R 3.6.2 binom.test
    @skip_xp_backends("array_api_strict", reason="needs find_root")
    @skip_xp_backends("jax.numpy", reason="needs find_root")
    @pytest.mark.parametrize('alternative, pval, ci_low, ci_high',
                             [('less', 0.148831050443,
                               0.0, 0.2772002496709138),
                              ('greater', 0.9004695898947,
                               0.1366613252458672, 1.0),
                              ('two-sided', 0.2983720970096,
                               0.1266555521019559, 0.2918426890886281)])
    def test_confidence_intervals1(self, alternative, pval, ci_low, ci_high, xp):
        dtype = xp.float64
        res = stats.binomtest(20, n=100, p=xp.asarray(0.25, dtype=dtype),
                              alternative=alternative)
        xp_assert_close(res.pvalue, xp.asarray(pval, dtype=dtype), rtol=1e-12)
        xp_assert_equal(res.statistic, xp.asarray(0.2, dtype=dtype))
        ci = res.proportion_ci(confidence_level=xp.asarray(0.95, dtype=dtype))
        xp_assert_close(ci.low, xp.asarray(ci_low, dtype=dtype), rtol=1e-12)
        xp_assert_close(ci.high, xp.asarray(ci_high, dtype=dtype), rtol=1e-12)

    # Expected results here are from R 3.6.2 binom.test.
    @skip_xp_backends("array_api_strict", reason="needs find_root")
    @skip_xp_backends("jax.numpy", reason="needs find_root")
    @pytest.mark.parametrize('alternative, pval, ci_low, ci_high',
                             [('less',
                               0.005656361, 0.0, 0.1872093),
                              ('greater',
                               0.9987146, 0.008860761, 1.0),
                              ('two-sided',
                               0.01191714, 0.006872485, 0.202706269)])
    def test_confidence_intervals2(self, alternative, pval, ci_low, ci_high, xp):
        dtype = xp.float64
        res = stats.binomtest(3, n=50, p=xp.asarray(0.2, dtype=dtype),
                              alternative=alternative)
        xp_assert_close(res.pvalue, xp.asarray(pval, dtype=dtype), rtol=1e-6)
        xp_assert_equal(res.statistic, xp.asarray(0.06, dtype=dtype))
        ci = res.proportion_ci(confidence_level=xp.asarray(0.99, dtype=dtype))
        xp_assert_close(ci.low, xp.asarray(ci_low, dtype=dtype), rtol=1e-6)
        xp_assert_close(ci.high, xp.asarray(ci_high, dtype=dtype), rtol=1e-6)

    # Expected results here are from R 3.6.2 binom.test.
    @skip_xp_backends("array_api_strict", reason="needs find_root")
    @skip_xp_backends("jax.numpy", reason="needs find_root")
    @pytest.mark.parametrize('alternative, pval, ci_high',
                             [('less', 0.05631351, 0.2588656),
                              ('greater', 1.0, 1.0),
                              ('two-sided', 0.07604122, 0.3084971)])
    def test_confidence_interval_exact_k0(self, alternative, pval, ci_high, xp):
        # Test with k=0, n = 10.
        dtype = xp.float64
        res = stats.binomtest(0, n=10, p=xp.asarray(0.25, dtype=dtype),
                              alternative=alternative)
        xp_assert_close(res.pvalue, xp.asarray(pval, dtype=dtype), rtol=1e-6)
        ci = res.proportion_ci(confidence_level=xp.asarray(0.95, dtype=dtype))
        xp_assert_equal(ci.low, xp.asarray(0.0, dtype=dtype))
        xp_assert_close(ci.high, xp.asarray(ci_high, dtype=dtype), rtol=1e-6)

    # Expected results here are from R 3.6.2 binom.test.
    @skip_xp_backends("array_api_strict", reason="needs find_root")
    @skip_xp_backends("jax.numpy", reason="needs find_root")
    @pytest.mark.parametrize('alternative, pval, ci_low',
                             [('less', 1.0, 0.0),
                              ('greater', 9.536743e-07, 0.7411344),
                              ('two-sided', 9.536743e-07, 0.6915029)])
    def test_confidence_interval_exact_k_is_n(self, alternative, pval, ci_low, xp):
        # Test with k = n = 10.
        dtype = xp.float64
        res = stats.binomtest(10, n=10, p=xp.asarray(0.25, dtype=dtype),
                              alternative=alternative)
        xp_assert_close(res.pvalue, xp.asarray(pval, dtype=dtype), rtol=1e-6)
        ci = res.proportion_ci(confidence_level=xp.asarray(0.95, dtype=dtype))
        xp_assert_equal(ci.high, xp.asarray(1.0, dtype=dtype))
        xp_assert_close(ci.low, xp.asarray(ci_low, dtype=dtype), rtol=1e-6)

    # Expected results are from the prop.test function in R 3.6.2.
    @skip_xp_backends("jax.numpy", reason="'two-sided' is incompatible with JAX")
    @pytest.mark.parametrize(
        'k, alternative, corr, conf, ci_low, ci_high',
        [[3, 'two-sided', True, 0.95, 0.08094782, 0.64632928],
         [3, 'two-sided', True, 0.99, 0.0586329, 0.7169416],
         [3, 'two-sided', False, 0.95, 0.1077913, 0.6032219],
         [3, 'two-sided', False, 0.99, 0.07956632, 0.6799753],
         [3, 'less', True, 0.95, 0.0, 0.6043476],
         [3, 'less', True, 0.99, 0.0, 0.6901811],
         [3, 'less', False, 0.95, 0.0, 0.5583002],
         [3, 'less', False, 0.99, 0.0, 0.6507187],
         [3, 'greater', True, 0.95, 0.09644904, 1.0],
         [3, 'greater', True, 0.99, 0.06659141, 1.0],
         [3, 'greater', False, 0.95, 0.1268766, 1.0],
         [3, 'greater', False, 0.99, 0.08974147, 1.0],

         [0, 'two-sided', True, 0.95, 0.0, 0.3445372],
         [0, 'two-sided', False, 0.95, 0.0, 0.2775328],
         [0, 'less', True, 0.95, 0.0, 0.2847374],
         [0, 'less', False, 0.95, 0.0, 0.212942],
         [0, 'greater', True, 0.95, 0.0, 1.0],
         [0, 'greater', False, 0.95, 0.0, 1.0],

         [10, 'two-sided', True, 0.95, 0.6554628, 1.0],
         [10, 'two-sided', False, 0.95, 0.7224672, 1.0],
         [10, 'less', True, 0.95, 0.0, 1.0],
         [10, 'less', False, 0.95, 0.0, 1.0],
         [10, 'greater', True, 0.95, 0.7152626, 1.0],
         [10, 'greater', False, 0.95, 0.787058, 1.0]]
    )
    def test_ci_wilson_method(self, k, alternative, corr, conf,
                              ci_low, ci_high, xp):
        dtype = xp.float64
        res = stats.binomtest(k, n=10, p=xp.asarray(0.1, dtype=dtype),
                              alternative=alternative)
        if corr:
            method = 'wilsoncc'
        else:
            method = 'wilson'
        conf = xp.asarray(conf, dtype=dtype)
        ci = res.proportion_ci(confidence_level=conf, method=method)
        xp_assert_close(ci.low, xp.asarray(ci_low, dtype=dtype), rtol=1e-6)
        xp_assert_close(ci.high, xp.asarray(ci_high, dtype=dtype), rtol=1e-6)

    @skip_xp_backends("jax.numpy", reason="'two-sided' is incompatible with JAX")
    def test_estimate_equals_hypothesized_prop(self, xp):
        # Test the special case where the estimated proportion equals
        # the hypothesized proportion.  When alternative is 'two-sided',
        # the p-value is 1.
        res = stats.binomtest(4, 16, xp.asarray(0.25))
        xp_assert_equal(res.statistic, xp.asarray(0.25))
        xp_assert_equal(res.pvalue, xp.asarray(1.0))

    def test_invalid_confidence_level(self, xp):
        res = stats.binomtest(3, n=10, p=xp.asarray(0.1), alternative='less')
        message = r"confidence_level \(-1\) must be in the interval"
        with pytest.raises(ValueError, match=message):
            res.proportion_ci(confidence_level=-1)

    def test_invalid_ci_method(self, xp):
        res = stats.binomtest(3, n=10, p=xp.asarray(0.1), alternative='greater')
        with pytest.raises(ValueError, match=r"method \('plate of shrimp'\) must be"):
            res.proportion_ci(method="plate of shrimp")

    def test_invalid_alternative(self, xp):
        with pytest.raises(ValueError, match=r"alternative \('ekki'\) not..."):
            stats.binomtest(3, n=10, p=xp.asarray(0.1), alternative='ekki')

    def test_alias(self, xp):
        res = stats.binomtest(3, n=10, p=xp.asarray(0.1), alternative='greater')
        xp_assert_equal(res.proportion_estimate, res.statistic)

    @pytest.mark.skipif(sys.maxsize <= 2**32, reason="32-bit does not overflow")
    def test_boost_overflow_raises(self):  # NumPy-specific
        # Boost.Math error policy should raise exceptions in Python
        with pytest.raises(OverflowError, match='Error in function...'):
            stats.binomtest(5, 6, p=sys.float_info.min)

    @pytest.mark.parametrize("k, n, p",
        [(-1, 10, 0.5), (11, 10, 0.5), (5.5, 10, 0.5), (np.nan, 10, 0.5),
         (0, 0, 0.5), (5, 10.5, 0.5), (5, np.nan, 0.5),
         (5, 10, -0.1), (5, 10, 1.1), (5, 10, np.nan)])
    def test_invalid(self, k, n, p, xp):
        res = stats.binomtest(k, n, xp.asarray(p), alternative='less')
        xp_assert_equal(res.statistic, xp.asarray(np.nan))
        xp_assert_equal(res.pvalue, xp.asarray(np.nan))

    @pytest.mark.parametrize("alternative", ['less', 'greater', 'two-sided'])
    @pytest.mark.parametrize("method", ['exact', 'wilson', 'wilsoncc'])
    def test_scalar_0d_in_scalar_out(self, alternative, method):
        # Tests that scalar / 0-D NumPy array input are equivalent and that both
        # result in NumPy scalars (as confirmed by xp_assert_equal).
        res = stats.binomtest(3, 11, 0.4, alternative=alternative)
        ref = stats.binomtest(np.asarray(3), np.asarray(11), np.asarray(0.4),
                              alternative=alternative)

        xp_assert_equal(res.statistic, ref.statistic)
        xp_assert_equal(res.pvalue, ref.pvalue)
        xp_assert_equal(res.n, ref.n)
        xp_assert_equal(res.k, ref.k)

        res = res.proportion_ci(method=method)
        ref = ref.proportion_ci(method=method)

        xp_assert_equal(res.low, ref.low)
        xp_assert_equal(res.high, ref.high)

    @pytest.mark.parametrize("dtype", [None, 'float32', 'float64'])
    @pytest.mark.parametrize("alternative", ['less', 'greater', 'two-sided'])
    @pytest.mark.parametrize("method", ['exact', 'wilson', 'wilsoncc'])
    def test_dtype(self, dtype, alternative, method, xp):
        # Tests that output dtype is as expected
        dtype = dtype if dtype is None else getattr(xp, dtype)
        k = xp.asarray(3, dtype=dtype)
        n = xp.asarray(11, dtype=dtype)
        p = xp.asarray(0.4, dtype=dtype)
        if is_jax(xp) and alternative=='two-sided':
            message = "`alternative='two-sided'` is incompatible with JAX arrays."
            with pytest.raises(ValueError, match=message):
                stats.binomtest(k, n, p)
            return

        res = stats.binomtest(k, n, p, alternative=alternative)
        ref = stats.binomtest(3, 11, 0.4, alternative=alternative)

        xp_assert_close(res.statistic, xp.asarray(float(ref.statistic), dtype=dtype))
        xp_assert_close(res.pvalue, xp.asarray(float(ref.pvalue), dtype=dtype))

        if res.statistic.ndim == 0:
            if not is_lazy_array(res.n):
                assert isinstance(res.n, int)
                assert isinstance(res.k, int)
            assert res.n == ref.n
            assert res.k == ref.k
        else:
            xp_assert_close(res.n, xp.asarray(int(ref.n)))
            xp_assert_close(res.k, xp.asarray(int(ref.k)))

        if (is_array_api_strict(xp) or is_jax(xp)) and method == 'exact':
            # array API strict and JAX don't support exact CI right now
            return

        confidence_level = xp.asarray(0.95, dtype=dtype)
        res = res.proportion_ci(method=method, confidence_level=confidence_level)
        ref = ref.proportion_ci(method=method, confidence_level=0.95)

        xp_assert_close(res.low, xp.asarray(float(ref.low), dtype=dtype))
        xp_assert_close(res.high, xp.asarray(float(ref.high), dtype=dtype))

    @pytest.mark.parametrize("shape", [(), (7, 8, 9)])
    @pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
    @pytest.mark.parametrize("method", ["exact", "wilson", "wilsoncc"])
    def test_ndarray(self, shape, alternative, method, xp):
        rng = np.random.default_rng(2150248640)
        k = rng.integers(-1, 11, size=shape)
        n = rng.integers(-1, 11, size=shape)
        p = rng.uniform(-0.1, 1.1, size=shape)

        if is_jax(xp) and alternative=='two-sided':
            pytest.skip("`alternative='two-sided'` is incompatible with JAX arrays.")

        res = stats.binomtest(xp.asarray(k), xp.asarray(n), xp.asarray(p),
                              alternative=alternative)

        @np.vectorize(excluded='alternative')
        def binomtest_1d(k, n, p, alternative):
            ref = stats.binomtest(k, n, p, alternative=alternative)
            ci = ref.proportion_ci(method=method)
            return ref.k, ref.n, ref.statistic, ref.pvalue, ci.low, ci.high

        ref_k, ref_n, ref_statistic, ref_pvalue, ci_low, ci_high = binomtest_1d(
            k, n, p, alternative)
        xp_assert_close(res.k, xp.asarray(ref_k))
        xp_assert_close(res.n, xp.asarray(ref_n))
        xp_assert_close(res.statistic, xp.asarray(ref_statistic))
        xp_assert_close(res.pvalue, xp.asarray(ref_pvalue))

        if (is_array_api_strict(xp) or is_jax(xp)) and method == 'exact':
            # array API strict and JAX don't support exact CI right now
            return

        ci = res.proportion_ci(method=method)
        xp_assert_close(ci.low, xp.asarray(ci_low))
        xp_assert_close(ci.high, xp.asarray(ci_high))

    @skip_xp_backends('jax.numpy', reason="'two-sided' alternative needs root finder")
    def test_binomtest(self, xp):
        # precision tests compared to R for ticket:986
        pp = xp.concat((xp.linspace(0.1, 0.2, 5),
                        xp.linspace(0.45, 0.65, 5),
                        xp.linspace(0.85, 0.95, 5)))
        n = 501
        x = 450
        results = [0.0, 0.0, 1.0159969301994141e-304,
                   2.9752418572150531e-275, 7.7668382922535275e-250,
                   2.3381250925167094e-099, 7.8284591587323951e-081,
                   9.9155947819961383e-065, 2.8729390725176308e-050,
                   1.7175066298388421e-037, 0.0021070691951093692,
                   0.12044570587262322, 0.88154763174802508, 0.027120993063129286,
                   2.6102587134694721e-006]

        xp_assert_close(stats.binomtest(x, n, pp).pvalue, xp.asarray(results))

        xp_assert_close(stats.binomtest(50, 100, xp.asarray(0.1)).pvalue,
                        xp.asarray(5.8320387857343647e-024))

    @skip_xp_backends('jax.numpy', reason="'two-sided' alternative needs root finder")
    def test_binomtest2(self, xp):
        # test added for issue #2384
        res2 = [
            [1.0, 1.0],
            [0.5, 1.0, 0.5],
            [0.25, 1.00, 1.00, 0.25],
            [0.125, 0.625, 1.000, 0.625, 0.125],
            [0.0625, 0.3750, 1.0000, 1.0000, 0.3750, 0.0625],
            [0.03125, 0.21875, 0.68750, 1.00000, 0.68750, 0.21875, 0.03125],
            [0.015625, 0.125000, 0.453125, 1.000000, 1.000000, 0.453125, 0.125000,
             0.015625],
            [0.0078125, 0.0703125, 0.2890625, 0.7265625, 1.0000000, 0.7265625,
             0.2890625, 0.0703125, 0.0078125],
            [0.00390625, 0.03906250, 0.17968750, 0.50781250, 1.00000000,
             1.00000000, 0.50781250, 0.17968750, 0.03906250, 0.00390625],
            [0.001953125, 0.021484375, 0.109375000, 0.343750000, 0.753906250,
             1.000000000, 0.753906250, 0.343750000, 0.109375000, 0.021484375,
             0.001953125]
        ]
        for k in range(1, 11):
            v = xp.arange(k+1, dtype=xp.float64)
            res1 = stats.binomtest(v, k, 0.5).pvalue
            xp_assert_close(res1, xp.asarray(res2[k-1], dtype=xp.float64))

    @skip_xp_backends('jax.numpy', reason="'two-sided' alternative needs root finder")
    def test_binomtest3(self, xp):
        # test added for issue #2384
        # test when x == n*p and neighbors
        v = xp.arange(1., 11.)[:, xp.newaxis]
        k = xp.arange(2., 11.)
        shape = (v.shape[0], k.shape[0])

        res3 = stats.binomtest(v, v*k, 1./k).pvalue
        xp_assert_close(res3, xp.ones(shape))

        # > bt=c()
        # > for(i in as.single(1:10)) {
        # +     for(k in as.single(2:10)) {
        # +         bt = c(bt, binom.test(i-1, k*i,(1/k))$p.value);
        # +         print(c(i+1, k*i,(1/k)))
        # +     }
        # + }
        binom_testm1 = xp.asarray([
             0.5, 0.5555555555555556, 0.578125, 0.5904000000000003,
             0.5981224279835393, 0.603430543396034, 0.607304096221924,
             0.610255656871054, 0.612579511000001, 0.625, 0.670781893004115,
             0.68853759765625, 0.6980101120000006, 0.703906431368616,
             0.70793209416498, 0.7108561134173507, 0.713076544331419,
             0.714820192935702, 0.6875, 0.7268709038256367, 0.7418963909149174,
             0.74986110468096, 0.7548015520398076, 0.7581671424768577,
             0.760607984787832, 0.762459425024199, 0.7639120677676575, 0.7265625,
             0.761553963657302, 0.774800934828818, 0.7818005980538996,
             0.78613491480358, 0.789084353140195, 0.7912217659828884,
             0.79284214559524, 0.794112956558801, 0.75390625, 0.7856929451142176,
             0.7976688481430754, 0.8039848974727624, 0.807891868948366,
             0.8105487660137676, 0.812473307174702, 0.8139318233591120,
             0.815075399104785, 0.7744140625, 0.8037322594985427,
             0.814742863657656, 0.8205425178645808, 0.8241275984172285,
             0.8265645374416, 0.8283292196088257, 0.829666291102775,
             0.8307144686362666, 0.7905273437499996, 0.8178712053954738,
             0.828116983756619, 0.833508948940494, 0.8368403871552892,
             0.839104213210105, 0.840743186196171, 0.84198481438049,
             0.8429580531563676, 0.803619384765625, 0.829338573944648,
             0.8389591907548646, 0.84401876783902, 0.84714369697889,
             0.8492667010581667, 0.850803474598719, 0.851967542858308,
             0.8528799045949524, 0.8145294189453126, 0.838881732845347,
             0.847979024541911, 0.852760894015685, 0.8557134656773457,
             0.8577190131799202, 0.85917058278431, 0.860270010472127,
             0.861131648404582, 0.823802947998047, 0.846984756807511,
             0.855635653643743, 0.860180994825685, 0.86298688573253,
             0.864892525675245, 0.866271647085603, 0.867316125625004,
             0.8681346531755114
            ])

        # > bt=c()
        # > for(i in as.single(1:10)) {
        # +     for(k in as.single(2:10)) {
        # +         bt = c(bt, binom.test(i+1, k*i,(1/k))$p.value);
        # +         print(c(i+1, k*i,(1/k)))
        # +     }
        # + }

        binom_testp1 = xp.asarray([
             0.5, 0.259259259259259, 0.26171875, 0.26272, 0.2632244513031551,
             0.2635138663069203, 0.2636951804161073, 0.2638162407564354,
             0.2639010709000002, 0.625, 0.4074074074074074, 0.42156982421875,
             0.4295746560000003, 0.43473045988554, 0.4383309503172684,
             0.4409884859402103, 0.4430309389962837, 0.444649849401104, 0.6875,
             0.4927602499618962, 0.5096031427383425, 0.5189636628480,
             0.5249280070771274, 0.5290623300865124, 0.5320974248125793,
             0.5344204730474308, 0.536255847400756, 0.7265625, 0.5496019313526808,
             0.5669248746708034, 0.576436455045805, 0.5824538812831795,
             0.5866053321547824, 0.589642781414643, 0.5919618019300193,
             0.593790427805202, 0.75390625, 0.590868349763505, 0.607983393277209,
             0.617303847446822, 0.623172512167948, 0.627208862156123,
             0.6301556891501057, 0.632401894928977, 0.6341708982290303,
             0.7744140625, 0.622562037497196, 0.639236102912278, 0.648263335014579,
             0.65392850011132, 0.657816519817211, 0.660650782947676,
             0.662808780346311, 0.6645068560246006, 0.7905273437499996,
             0.6478843304312477, 0.6640468318879372, 0.6727589686071775,
             0.6782129857784873, 0.681950188903695, 0.684671508668418,
             0.686741824999918, 0.688369886732168, 0.803619384765625,
             0.668716055304315, 0.684360013879534, 0.6927642396829181,
             0.6980155964704895, 0.701609591890657, 0.7042244320992127,
             0.7062125081341817, 0.707775152962577, 0.8145294189453126,
             0.686243374488305, 0.7013873696358975, 0.709501223328243,
             0.714563595144314, 0.718024953392931, 0.7205416252126137,
             0.722454130389843, 0.723956813292035, 0.823802947998047,
             0.701255953767043, 0.715928221686075, 0.723772209289768,
             0.7286603031173616, 0.7319999279787631, 0.7344267920995765,
             0.736270323773157, 0.737718376096348
            ])

        k, v = xp.asarray(k, dtype=xp.float64), xp.asarray(v, dtype=xp.float64)
        binom_testp1 = xp.reshape(xp.asarray(binom_testp1, dtype=xp.float64), shape)
        binom_testm1 = xp.reshape(xp.asarray(binom_testm1, dtype=xp.float64), shape)

        res4_p1 = stats.binomtest(v+1, v*k, 1./k).pvalue
        res4_m1 = stats.binomtest(v-1, v*k, 1./k).pvalue

        xp_assert_close(res4_p1, binom_testp1)
        xp_assert_close(res4_m1, binom_testm1)


@make_xp_test_case(stats.fligner)
class TestFligner:

    def _perturb(self, g, rng=124987234782812):
        # g arrays have ties to which statistic is very sensitive; break them
        rng = np.random.default_rng(rng)
        return (np.asarray(g) + 1e-10 * rng.standard_normal(len(g))).tolist()

    @pytest.mark.parametrize('dtype', [None, 'float32', 'float64'])
    def test_data(self, dtype, xp):
        # numbers from R: fligner.test in package stats
        dtype = xpx.default_dtype(xp) if dtype is None else getattr(xp, dtype)
        x1 = xp.arange(5, dtype=dtype)
        res = stats.fligner(x1, x1**2)
        ref = (xp.asarray(3.2282229927203536, dtype=dtype),
               xp.asarray(0.072379187848207877, dtype=dtype))
        xp_assert_close(res[0], ref[0])
        xp_assert_close(res[1], ref[1])

    def test_trimmed1(self, xp):
        # Perturb input to break ties in the transformed data
        # See https://github.com/scipy/scipy/pull/8042 for more details
        rng = np.random.default_rng(9952379681)
        g1_ = xp.asarray(self._perturb(g1, rng=rng))
        g2_ = xp.asarray(self._perturb(g2, rng=rng))
        g3_ = xp.asarray(self._perturb(g3, rng=rng))
        # Test that center='trimmed' gives the same result as center='mean'
        # when proportiontocut=0.
        Xsq1, pval1 = stats.fligner(g1_, g2_, g3_, center='mean')
        Xsq2, pval2 = stats.fligner(g1_, g2_, g3_, center='trimmed',
                                    proportiontocut=0.0)
        xp_assert_close(Xsq1, Xsq2)
        xp_assert_close(pval1, pval2)

    @skip_xp_backends(np_only=True, reason="inconsistent tie-breaking across backends")
    def test_trimmed_nonregression(self, xp):
        # This is a non-regression test
        # Expected results are *not* from an external gold standard,
        # we're just making sure the results remain consistent
        # in the future in case of changes
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [xp.asarray(arg, dtype=xp.float64) for arg in args]
        W, pval = stats.fligner(*args, center="trimmed", proportiontocut=0.25)
        xp_assert_close(W, xp.asarray(15.953569890010614), rtol=5e-14)
        xp_assert_close(pval, xp.asarray(0.06785752327432863), rtol=5e-14)

    def test_trimmed_consistency(self, xp):
        # Tests for consistency across multiple backends when ties are broken
        rng = np.random.default_rng(4839206199)
        args = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10]
        args = [self._perturb(arg, rng=rng) for arg in args]
        ref = stats.fligner(*args, center="trimmed", proportiontocut=0.25)
        args = [xp.asarray(arg, dtype=xp.float64) for arg in args]
        res = stats.fligner(*args, center="trimmed", proportiontocut=0.25)
        xp_assert_close(res.statistic, xp.asarray(ref.statistic), rtol=5e-14)
        xp_assert_close(res.pvalue, xp.asarray(ref.pvalue), rtol=5e-14)

    def test_bad_center_value(self, xp):
        x = xp.linspace(-1, 1, 21)
        message = "center must be 'mean', 'median' or 'trimmed'."
        with pytest.raises(ValueError, match=message):
            stats.fligner(x, x, center='trim')

    def test_bad_num_args(self, xp):
        # Too few args raises ValueError.
        message = "Must provide at least two samples."
        with pytest.raises(ValueError, match=message):
            stats.fligner(xp.asarray([1, 2]))

    def test_empty_arg(self, xp):
        x = xp.arange(5.)
        with pytest.warns(SmallSampleWarning, match=too_small_1d_not_omit):
            res = stats.fligner(x, x**2, xp.asarray([]))
        xp_assert_equal(res.statistic, xp.asarray(xp.nan))
        xp_assert_equal(res.pvalue, xp.asarray(xp.nan))


def mood_cases_with_ties():
    # Generate random `x` and `y` arrays with ties both between and within the
    # samples. Expected results are (statistic, pvalue) from SAS.
    expected_results = [(-1.76658511464992, .0386488678399305),
                        (-.694031428192304, .2438312498647250),
                        (-1.15093525352151, .1248794365836150)]
    seeds = [23453254, 1298352315, 987234597]
    for si, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        xy = rng.random(100)
        # Generate random indices to make ties
        tie_ind = rng.integers(low=0, high=99, size=5)
        # Generate a random number of ties for each index.
        num_ties_per_ind = rng.integers(low=1, high=5, size=5)
        # At each `tie_ind`, mark the next `n` indices equal to that value.
        for i, n in zip(tie_ind, num_ties_per_ind):
            for j in range(i + 1, i + n):
                xy[j] = xy[i]
        # scramble order of xy before splitting into `x, y`
        rng.shuffle(xy)
        x, y = np.split(xy, 2)
        yield x, y, 'less', *expected_results[si]


@make_xp_test_case(stats.mood)
class TestMood:
    @pytest.mark.parametrize("x,y,alternative,stat_expect,p_expect",
                             list(mood_cases_with_ties()))
    def test_against_SAS(self, x, y, alternative, stat_expect, p_expect, xp):
        """
        Example code used to generate SAS output:
        DATA myData;
        INPUT X Y;
        CARDS;
        1 0
        1 1
        1 2
        1 3
        1 4
        2 0
        2 1
        2 4
        2 9
        2 16
        ods graphics on;
        proc npar1way mood data=myData ;
           class X;
            ods output  MoodTest=mt;
        proc contents data=mt;
        proc print data=mt;
          format     Prob1 17.16 Prob2 17.16 Statistic 17.16 Z 17.16 ;
            title "Mood Two-Sample Test";
        proc print data=myData;
            title "Data for above results";
          run;
        """
        x, y = xp.asarray(x.tolist()), xp.asarray(y.tolist())
        statistic, pvalue = stats.mood(x, y, alternative=alternative)
        xp_assert_close(statistic, xp.asarray(stat_expect), atol=1e-16)
        xp_assert_close(pvalue, xp.asarray(p_expect), atol=1e-16)

    @pytest.mark.parametrize("dtype", [None, 'float32', 'float64'])
    @pytest.mark.parametrize("alternative, expected",
                             [('two-sided', (1.019938533549930,
                                             .3077576129778760)),
                              ('less', (1.019938533549930,
                                        1 - .1538788064889380)),
                              ('greater', (1.019938533549930,
                                           .1538788064889380))])
    def test_against_SAS_2(self, dtype, alternative, expected, xp):
        # Code to run in SAS in above function
        dtype = xpx.default_dtype(xp) if dtype is None else getattr(xp, dtype)
        x = [111, 107, 100, 99, 102, 106, 109, 108, 104, 99,
             101, 96, 97, 102, 107, 113, 116, 113, 110, 98]
        y = [107, 108, 106, 98, 105, 103, 110, 105, 104, 100,
             96, 108, 103, 104, 114, 114, 113, 108, 106, 99]
        x, y = xp.asarray(x, dtype=dtype), xp.asarray(y, dtype=dtype)
        res = stats.mood(x, y, alternative=alternative)
        xp_assert_close(res.statistic, xp.asarray(expected[0], dtype=dtype))
        xp_assert_close(res.pvalue, xp.asarray(expected[1], dtype=dtype))

    def test_mood_order_of_args(self, xp):
        # z should change sign when the order of arguments changes, pvalue
        # should not change
        rng = np.random.default_rng(4058827756)
        x1 = xp.asarray(rng.standard_normal((10, 1)))
        x2 = xp.asarray(rng.standard_normal((15, 1)))
        z1, p1 = stats.mood(x1, x2)
        z2, p2 = stats.mood(x2, x1)
        xp_assert_close(z2, -z1)
        xp_assert_close(p2, p1)

    def test_mood_with_axis_none(self, xp):
        # Test with axis = None, compare with results from R
        x1 = [-0.626453810742332, 0.183643324222082, -0.835628612410047,
              1.59528080213779, 0.329507771815361, -0.820468384118015,
              0.487429052428485, 0.738324705129217, 0.575781351653492,
              -0.305388387156356, 1.51178116845085, 0.389843236411431,
              -0.621240580541804, -2.2146998871775, 1.12493091814311,
              -0.0449336090152309, -0.0161902630989461, 0.943836210685299,
              0.821221195098089, 0.593901321217509]

        x2 = [-0.896914546624981, 0.184849184646742, 1.58784533120882,
              -1.13037567424629, -0.0802517565509893, 0.132420284381094,
              0.707954729271733, -0.23969802417184, 1.98447393665293,
              -0.138787012119665, 0.417650750792556, 0.981752777463662,
              -0.392695355503813, -1.03966897694891, 1.78222896030858,
              -2.31106908460517, 0.878604580921265, 0.035806718015226,
              1.01282869212708, 0.432265154539617, 2.09081920524915,
              -1.19992581964387, 1.58963820029007, 1.95465164222325,
              0.00493777682814261, -2.45170638784613, 0.477237302613617,
              -0.596558168631403, 0.792203270299649, 0.289636710177348]

        x1 = xp.reshape(xp.asarray(x1), (10, 2))
        x2 = xp.reshape(xp.asarray(x2), (15, 2))
        res = stats.mood(x1, x2, axis=None)
        xp_assert_close(res.statistic, xp.asarray(-1.31716607555))
        xp_assert_close(res.pvalue, xp.asarray(0.18778296257))

    @pytest.mark.parametrize('rng_method, args', [('standard_normal', tuple()),
                                                  ('integers', (8,))])
    def test_mood_2d(self, rng_method, args, xp):
        # Test if the results of mood test in 2-D vectorized call are consistent
        # with result when looping over the slices.
        ny = 5
        rng = np.random.default_rng(3602349075)
        rng_method = getattr(rng, rng_method)
        x1 = rng_method(*args, size=(10, ny))
        x2 = rng_method(*args, size=(15, ny))
        dtype = xp.float64
        res = stats.mood(xp.asarray(x1, dtype=dtype), xp.asarray(x2, dtype=dtype))

        for j in range(ny):
            ref = stats.mood(x1[:, j], x2[:, j])
            xp_assert_close(res.statistic[j], xp.asarray(ref.statistic))
            xp_assert_close(res.pvalue[j], xp.asarray(ref.pvalue))

        # inverse order of dimensions
        x1 = x1.transpose()
        x2 = x2.transpose()
        res = stats.mood(xp.asarray(x1, dtype=dtype), xp.asarray(x2, dtype=dtype),
                         axis=1)

        for i in range(ny):
            # check axis handling is self consistent
            ref = stats.mood(x1[i, :], x2[i, :])
            xp_assert_close(res.statistic[i], xp.asarray(ref.statistic), atol=1e-14)
            xp_assert_close(res.pvalue[i], xp.asarray(ref.pvalue))

    @pytest.mark.parametrize('rng_method, args', [('standard_normal', tuple()),
                                                  ('integers', (8,))])
    def test_mood_3d(self, rng_method, args, xp):
        shape = (10, 5, 6)
        rng = np.random.default_rng(3602349075)
        rng_method = getattr(rng, rng_method)
        x1 = xp.asarray(rng_method(*args, size=shape))
        x2 = xp.asarray(rng_method(*args, size=shape))

        for axis in range(3):
            res = stats.mood(x1, x2, axis=axis)
            # Tests that result for 3-D arrays is equal to that for the
            # same calculation on a set of 1-D arrays taken from the
            # 3-D array
            axes_idx = ([1, 2], [0, 2], [0, 1])  # the two axes != axis
            for i in range(shape[axes_idx[axis][0]]):
                for j in range(shape[axes_idx[axis][1]]):
                    if axis == 0:
                        slice1 = x1[:, i, j]
                        slice2 = x2[:, i, j]
                    elif axis == 1:
                        slice1 = x1[i, :, j]
                        slice2 = x2[i, :, j]
                    else:
                        slice1 = x1[i, j, :]
                        slice2 = x2[i, j, :]

                    ref = stats.mood(slice1, slice2)
                    xp_assert_close(res.statistic[i, j], ref.statistic, atol=1e-15)
                    xp_assert_close(res.pvalue[i, j], ref.pvalue)

    def test_mood_bad_arg(self, xp):
        # Warns when the sum of the lengths of the args is less than 3
        with eager_warns(SmallSampleWarning, match=too_small_1d_not_omit, xp=xp):
            res = stats.mood(xp.asarray([1.]), xp.asarray([]))
            xp_assert_equal(res.statistic, xp.asarray(np.nan))
            xp_assert_equal(res.pvalue, xp.asarray(np.nan))

    @pytest.mark.parametrize("dtype", [None, 'float32', 'float64'])
    def test_mood_alternative(self, dtype, xp):
        dtype = xpx.default_dtype(xp) if dtype is None else getattr(xp, dtype)

        rng = np.random.RandomState(0)
        x = stats.norm.rvs(scale=0.75, size=100, random_state=rng)
        y = stats.norm.rvs(scale=1.25, size=100, random_state=rng)
        x, y = xp.asarray(x, dtype=dtype), xp.asarray(y, dtype=dtype)

        stat1, p1 = stats.mood(x, y, alternative='two-sided')
        stat2, p2 = stats.mood(x, y, alternative='less')
        stat3, p3 = stats.mood(x, y, alternative='greater')

        assert stat1 == stat2 == stat3
        xp_assert_close(p1, xp.asarray(0., dtype=dtype), atol=1e-7)
        xp_assert_close(p2, xp.asarray(p1/2, dtype=dtype))
        xp_assert_close(p3, xp.asarray(1 - p1/2, dtype=dtype))

        with pytest.raises(ValueError, match="`alternative` must be..."):
            stats.mood(x, y, alternative='ekki-ekki')


class TestProbplot:

    def test_basic(self):
        x = stats.norm.rvs(size=20, random_state=12345)
        osm, osr = stats.probplot(x, fit=False)
        osm_expected = [-1.8241636, -1.38768012, -1.11829229, -0.91222575,
                        -0.73908135, -0.5857176, -0.44506467, -0.31273668,
                        -0.18568928, -0.06158146, 0.06158146, 0.18568928,
                        0.31273668, 0.44506467, 0.5857176, 0.73908135,
                        0.91222575, 1.11829229, 1.38768012, 1.8241636]
        assert_allclose(osr, np.sort(x))
        assert_allclose(osm, osm_expected)

        res, res_fit = stats.probplot(x, fit=True)
        res_fit_expected = [1.05361841, 0.31297795, 0.98741609]
        assert_allclose(res_fit, res_fit_expected)

    def test_sparams_keyword(self):
        x = stats.norm.rvs(size=100, random_state=123456)
        # Check that None, () and 0 (loc=0, for normal distribution) all work
        # and give the same results
        osm1, osr1 = stats.probplot(x, sparams=None, fit=False)
        osm2, osr2 = stats.probplot(x, sparams=0, fit=False)
        osm3, osr3 = stats.probplot(x, sparams=(), fit=False)
        assert_allclose(osm1, osm2)
        assert_allclose(osm1, osm3)
        assert_allclose(osr1, osr2)
        assert_allclose(osr1, osr3)
        # Check giving (loc, scale) params for normal distribution
        osm, osr = stats.probplot(x, sparams=(), fit=False)

    def test_dist_keyword(self):
        x = stats.norm.rvs(size=20, random_state=12345)
        osm1, osr1 = stats.probplot(x, fit=False, dist='t', sparams=(3,))
        osm2, osr2 = stats.probplot(x, fit=False, dist=stats.t, sparams=(3,))
        assert_allclose(osm1, osm2)
        assert_allclose(osr1, osr2)

        assert_raises(ValueError, stats.probplot, x, dist='wrong-dist-name')
        assert_raises(AttributeError, stats.probplot, x, dist=[])

        class custom_dist:
            """Some class that looks just enough like a distribution."""
            def ppf(self, q):
                return stats.norm.ppf(q, loc=2)

        osm1, osr1 = stats.probplot(x, sparams=(2,), fit=False)
        osm2, osr2 = stats.probplot(x, dist=custom_dist(), fit=False)
        assert_allclose(osm1, osm2)
        assert_allclose(osr1, osr2)

    @pytest.mark.skipif(not have_matplotlib, reason="no matplotlib")
    @pytest.mark.thread_unsafe(reason="matplotlib's pyplot state is not thread-safe")
    @pytest.mark.usefixtures("mpl_agg")
    def test_plot_kwarg(self):
        fig = plt.figure()
        fig.add_subplot(111)
        x = stats.t.rvs(3, size=100, random_state=7654321)
        res1, fitres1 = stats.probplot(x, plot=plt)
        plt.close()
        res2, fitres2 = stats.probplot(x, plot=None)
        res3 = stats.probplot(x, fit=False, plot=plt)
        plt.close()
        res4 = stats.probplot(x, fit=False, plot=None)
        # Check that results are consistent between combinations of `fit` and
        # `plot` keywords.
        assert_(len(res1) == len(res2) == len(res3) == len(res4) == 2)
        assert_allclose(res1, res2)
        assert_allclose(res1, res3)
        assert_allclose(res1, res4)
        assert_allclose(fitres1, fitres2)

        # Check that a Matplotlib Axes object is accepted
        fig = plt.figure()
        ax = fig.add_subplot(111)
        stats.probplot(x, fit=False, plot=ax)
        plt.close()

    def test_probplot_bad_args(self):
        # Raise ValueError when given an invalid distribution.
        assert_raises(ValueError, stats.probplot, [1], dist="plate_of_shrimp")

    def test_empty(self):
        assert_equal(stats.probplot([], fit=False),
                     (np.array([]), np.array([])))
        assert_equal(stats.probplot([], fit=True),
                     ((np.array([]), np.array([])),
                      (np.nan, np.nan, 0.0)))

    def test_array_of_size_one(self):
        message = "One or more sample arguments is too small..."
        with (np.errstate(invalid='ignore'),
              pytest.warns(SmallSampleWarning, match=message)):
            assert_equal(stats.probplot([1], fit=True),
                         ((np.array([0.]), np.array([1])),
                          (np.nan, np.nan, np.nan)))


@make_xp_test_case(stats.wilcoxon)
class TestWilcoxon:
    def test_wilcoxon_bad_arg(self, xp):
        # Raise ValueError when two args of different lengths are given or
        # zero_method is unknown.
        x = xp.asarray([1, 2])
        d = xp.asarray([1]*10)
        message = "`zero_method` must be one of..."
        with pytest.raises(ValueError, match=message):
            stats.wilcoxon(x, x, "dummy...")
        message = "`alternative` must be one of"
        with pytest.raises(ValueError, match=message):
            stats.wilcoxon(x, x, alternative="dummy")
        message = "`method` must be one of..."
        with pytest.raises(ValueError, match=message):
            stats.wilcoxon(d, method="xyz")

    def test_zero_diff(self, xp):
        x = xp.arange(20)
        # pratt and wilcox do not work if x - y == 0 and method == "asymptotic"
        # => warning may be emitted and p-value is nan
        with np.errstate(invalid="ignore"):
            w, p = stats.wilcoxon(x, x, "wilcox", method="asymptotic")
            xp_assert_equal(w, xp.asarray(0.0))
            xp_assert_equal(p, xp.asarray(xp.nan))
            w, p = stats.wilcoxon(x, x, "pratt", method="asymptotic")
            xp_assert_equal(w, xp.asarray(0.0))
            xp_assert_equal(p, xp.asarray(xp.nan))
        # ranksum is n*(n+1)/2, split in half if zero_method == "zsplit"
        w, p = stats.wilcoxon(x, x, "zsplit", method="asymptotic")
        xp_assert_equal(w, xp.asarray(20*21/4))
        xp_assert_equal(p, xp.asarray(1.0))

    def test_pratt(self, xp):
        # regression test for gh-6805: p-value matches value from R package
        # coin (wilcoxsign_test) reported in the issue
        x = xp.asarray([1, 2, 3, 4])
        y = xp.asarray([1, 2, 3, 5])
        res = stats.wilcoxon(x, y, zero_method="pratt", method="asymptotic",
                             correction=False)
        xp_assert_close(res.statistic, xp.asarray(0.0))
        xp_assert_close(res.pvalue, xp.asarray(0.31731050786291415))

    def test_wilcoxon_arg_type(self):
        # Should be able to accept list as arguments.
        # Address issue 6070.
        arr = [1, 2, 3, 0, -1, 3, 1, 2, 1, 1, 2]

        _ = stats.wilcoxon(arr, zero_method="pratt", method="asymptotic")
        _ = stats.wilcoxon(arr, zero_method="zsplit", method="asymptotic")
        _ = stats.wilcoxon(arr, zero_method="wilcox", method="asymptotic")

    def test_accuracy_wilcoxon(self, xp):
        freq = [1, 4, 16, 15, 8, 4, 5, 1, 2]
        nums = range(-4, 5)
        x = xp.asarray(np.concatenate([[u] * v for u, v in zip(nums, freq)]))
        y = xp.zeros_like(x)

        T, p = stats.wilcoxon(x, y, "pratt", method="asymptotic",
                              correction=False)
        xp_assert_close(T, xp.asarray(423.))
        xp_assert_close(p, xp.asarray(0.0031724568006762576))

        T, p = stats.wilcoxon(x, y, "zsplit", method="asymptotic",
                              correction=False)
        xp_assert_equal(T, xp.asarray(441.))
        xp_assert_close(p, xp.asarray(0.0032145343172473055))

        T, p = stats.wilcoxon(x, y, "wilcox", method="asymptotic",
                              correction=False)
        xp_assert_equal(T, xp.asarray(327.))
        xp_assert_close(p, xp.asarray(0.00641346115861))

        # Test the 'correction' option, using values computed in R with:
        # > options(digits=16)
        # > wilcox.test(x, y, paired=TRUE, exact=FALSE, correct={FALSE,TRUE})
        x = xp.asarray([120, 114, 181, 188, 180, 146, 121, 191, 132, 113, 127, 112])
        y = xp.asarray([133, 143, 119, 189, 112, 199, 198, 113, 115, 121, 142, 187])
        T, p = stats.wilcoxon(x, y, correction=False, method="asymptotic")
        xp_assert_equal(T, xp.asarray(34.))
        xp_assert_close(p, xp.asarray(0.6948866023724735))
        T, p = stats.wilcoxon(x, y, correction=True, method="asymptotic")
        xp_assert_equal(T, xp.asarray(34.))
        xp_assert_close(p, xp.asarray(0.7240816609153895))

    @pytest.mark.parametrize("kwarg",
        [{"method": "approx"}, {"mode": "approx"}, {"mode": "asymptotic"}])
    def test_approx_mode(self, kwarg, xp):
        # Check that `mode` is still an alias of keyword `method`,
        # and `"approx"` is still an alias of argument `"asymptotic"`
        x = xp.asarray([3, 5, 23, 7, 243, 58, 98, 2, 8, -3, 9, 11])
        y = xp.asarray([2, -2, 1, 23, 0, 5, 12, 18, 99, 12, 17, 27])
        res = stats.wilcoxon(x, y, "wilcox", **kwarg)
        ref = stats.wilcoxon(x, y, "wilcox", method="asymptotic")
        xp_assert_equal(res.statistic, ref.statistic)
        xp_assert_equal(res.pvalue, ref.pvalue)

    def test_wilcoxon_result_attributes(self, xp):
        x = xp.asarray([120, 114, 181, 188, 180, 146, 121, 191, 132, 113, 127, 112])
        y = xp.asarray([133, 143, 119, 189, 112, 199, 198, 113, 115, 121, 142, 187])
        res = stats.wilcoxon(x, y, correction=False, method="asymptotic")
        attributes = ('statistic', 'pvalue')
        check_named_results(res, attributes, xp=xp)

    def test_wilcoxon_has_zstatistic(self, xp):
        rng = np.random.default_rng(89426135444)
        x, y = rng.random(15), rng.random(15)
        x, y = xp.asarray(x), xp.asarray(y)

        res = stats.wilcoxon(x, y, method="asymptotic")
        ref = special.ndtri(res.pvalue/2)
        xp_assert_close(res.zstatistic, ref)

        if is_jax(xp):
            return

        res = stats.wilcoxon(x, y, method="exact")
        assert not hasattr(res, 'zstatistic')

        res = stats.wilcoxon(x, y)
        assert not hasattr(res, 'zstatistic')

    def test_wilcoxon_tie(self, xp):
        # Regression test for gh-2391.
        # Corresponding R code is:
        #   > result = wilcox.test(rep(0.1, 10), exact=FALSE, correct=FALSE)
        #   > result$p.value
        #   [1] 0.001565402258002551
        #   > result = wilcox.test(rep(0.1, 10), exact=FALSE, correct=TRUE)
        #   > result$p.value
        #   [1] 0.00190419504300439
        d = xp.asarray([0.1] * 10)
        expected_stat = xp.asarray(0.0)

        stat, p = stats.wilcoxon(d, method="asymptotic", correction=False)
        expected_p = xp.asarray(0.001565402258002551)
        xp_assert_equal(stat, expected_stat)
        xp_assert_close(p, expected_p)

        stat, p = stats.wilcoxon(d, method="asymptotic", correction=True)
        expected_p = xp.asarray(0.00190419504300439)
        xp_assert_equal(stat, expected_stat)
        xp_assert_close(p, expected_p)

    @pytest.mark.parametrize('dtype', [None, 'float32', 'float64'])
    def test_onesided(self, dtype, xp):
        # tested against "R version 4.0.3 (2020-10-10)"
        #
        # x <- c(125, 115, 130, 140, 140, 115, 140, 125, 140, 135)
        # y <- c(110, 122, 125, 120, 140, 124, 123, 137, 135, 145)
        # cfg <- list(x = x, y = y, paired = TRUE, exact = FALSE)
        # do.call(wilcox.test, c(cfg, list(alternative = "less", correct = FALSE)))
        # do.call(wilcox.test, c(cfg, list(alternative = "less", correct = TRUE)))
        # do.call(wilcox.test, c(cfg, list(alternative = "greater", correct = FALSE)))
        # do.call(wilcox.test, c(cfg, list(alternative = "greater", correct = TRUE)))

        dtype = dtype if dtype is None else getattr(xp, dtype)
        x = xp.asarray([125, 115, 130, 140, 140, 115, 140, 125, 140, 135], dtype=dtype)
        y = xp.asarray([110, 122, 125, 120, 140, 124, 123, 137, 135, 145], dtype=dtype)

        w_ref = xp.asarray(27.0, dtype=dtype)
        w, p = stats.wilcoxon(x, y, alternative="less", method="asymptotic",
                              correction=False)
        xp_assert_equal(w, w_ref)
        xp_assert_close(p, xp.asarray(0.7031847042787, dtype=dtype))

        w, p = stats.wilcoxon(x, y, alternative="less", correction=True,
                              method="asymptotic")
        xp_assert_equal(w, w_ref)
        xp_assert_close(p, xp.asarray(0.72336564289, dtype=dtype))

        w, p = stats.wilcoxon(x, y, alternative="greater",
                              method="asymptotic", correction=False)
        xp_assert_equal(w, w_ref)
        xp_assert_close(p, xp.asarray(0.2968152957213, dtype=dtype))

        w, p = stats.wilcoxon(x, y, alternative="greater",
                              correction=True, method="asymptotic")
        xp_assert_equal(w, w_ref)
        xp_assert_close(p, xp.asarray(0.3176446594176, dtype=dtype))

    def test_exact_basic(self):  # exact distribution is NumPy-only
        for n in range(1, 51):
            pmf1 = _get_wilcoxon_distr(n)
            pmf2 = _get_wilcoxon_distr2(n)
            assert_equal(n*(n+1)/2 + 1, len(pmf1))
            assert_equal(sum(pmf1), 1)
            assert_array_almost_equal(pmf1, pmf2)

    @skip_xp_backends("jax.numpy", reason="`method='exact'` is incompatible with JAX")
    @pytest.mark.parametrize('dtype', [None, 'float32', 'float64'])
    def test_exact_pval(self, dtype, xp):
        # expected values computed with "R version 4.0.3 (2020-10-10)"
        # options(digits=16)
        # x < - c(1.81, 0.82, 1.56, -0.48, 0.81, 1.28, -1.04, 0.23, -0.75, 0.14)
        # y < - c(0.71, 0.65, -0.2, 0.85, -1.1, -0.45, -0.84, -0.24, -0.68, -0.76)
        # result = wilcox.test(x - y, exact=TRUE, alternative='l', correct=TRUE)
        # result$p.value
        dtype = dtype if dtype is None else getattr(xp, dtype)
        x = xp.asarray([1.81, 0.82, 1.56, -0.48, 0.81, 1.28, -1.04, 0.23,
                        -0.75, 0.14], dtype=dtype)
        y = xp.asarray([0.71, 0.65, -0.2, 0.85, -1.1, -0.45, -0.84, -0.24,
                        -0.68, -0.76], dtype=dtype)
        _, p = stats.wilcoxon(x, y, alternative="two-sided", method="exact")
        xp_assert_close(p, xp.asarray(0.10546875, dtype=dtype))
        _, p = stats.wilcoxon(x, y, alternative="less", method="exact")
        xp_assert_close(p, xp.asarray(0.95800781256, dtype=dtype))
        _, p = stats.wilcoxon(x, y, alternative="greater", method="exact")
        xp_assert_close(p, xp.asarray(0.052734375, dtype=dtype))

        x = xp.arange(0., 20., dtype=dtype) + 0.5
        y = xp.arange(20., 0., -1., dtype=dtype)
        _, p = stats.wilcoxon(x, y, alternative="two-sided", method="exact")
        xp_assert_close(p, xp.asarray(0.8694877624511719, dtype=dtype))
        _, p = stats.wilcoxon(x, y, alternative="less", method="exact")
        xp_assert_close(p, xp.asarray(0.4347438812255859, dtype=dtype))
        _, p = stats.wilcoxon(x, y, alternative="greater", method="exact")
        xp_assert_close(p, xp.asarray(0.5795888900756836, dtype=dtype))

    # These inputs were chosen to give a W statistic that is either the
    # center of the distribution (when the length of the support is odd), or
    # the value to the left of the center (when the length of the support is
    # even).  Also, the numbers are chosen so that the W statistic is the
    # sum of the positive values.

    @skip_xp_backends("jax.numpy", reason="`method='exact'` is incompatible with JAX")
    @pytest.mark.parametrize('x', [[-1, -2, 3],
                                   [-1, 2, -3, -4, 5],
                                   [-1, -2, 3, -4, -5, -6, 7, 8]])
    def test_exact_p_1(self, x, xp):
        w, p = stats.wilcoxon(xp.asarray(x))
        x = np.array(x)
        wtrue = x[x > 0].sum()
        xp_assert_equal(w, xp.asarray(float(wtrue)))
        xp_assert_equal(p, xp.asarray(1.0))

    def test_auto(self, xp):
        # auto default to exact if there are no ties and n <= 50
        x = xp.arange(0., 50.) + 0.5
        y = xp.arange(50., 0., -1.)

        if is_jax(xp):  #
            message = "When using `wilcoxon` with `jax.numpy` arrays..."
            with pytest.raises(ValueError, match=message):
                stats.wilcoxon(x, y, method="auto")
            with pytest.raises(ValueError, match=message):
                stats.wilcoxon(x, y, method="exact")
            return

        xp_assert_equal(stats.wilcoxon(x, y).pvalue,
                        stats.wilcoxon(x, y, method="exact").pvalue)

        # n <= 50: if there are zeros in d = x-y, use PermutationMethod
        pm = stats.PermutationMethod()
        d = np.arange(-2, 5)
        w, p = stats.wilcoxon(d)
        # rerunning the test gives the same results since n_resamples
        # is large enough to get deterministic results if n <= 13
        # so we do not need to use a seed. to avoid longer runtimes of the
        # test, use n=7 only. For n=13, see test_auto_permutation_edge_case
        assert_equal((w, p), stats.wilcoxon(d, method=pm))

        # for larger vectors (n > 13) with ties/zeros, use asymptotic test
        d = xp.arange(-5, 9)  # zero
        _, p = stats.wilcoxon(d)
        xp_assert_equal(stats.wilcoxon(d, method="asymptotic").pvalue, xp.asarray(p))

        d = xpx.at(d)[d == 0].set(1)  # tie
        _, p = stats.wilcoxon(d)
        xp_assert_equal(stats.wilcoxon(d, method="asymptotic").pvalue, xp.asarray(p))

        # use approximation for samples > 50
        d = xp.arange(1, 52)
        _, p = stats.wilcoxon(d)
        xp_assert_equal(stats.wilcoxon(d, method="asymptotic").pvalue, xp.asarray(p))

    @pytest.mark.xslow
    @skip_xp_backends("jax.numpy", reason="lazy -> limited `method` choices")
    def test_auto_permutation_edge_case(self, xp):
        # Check that `PermutationMethod()` is used and results are deterministic when
        # `method='auto'`, there are zeros or ties in `d = x-y`, and `len(d) <= 13`.
        d = np.arange(-5, 8)  # zero
        res = stats.wilcoxon(xp.asarray(d))
        # generated with stats.wilcoxon(d, method=PermutationMethod())
        w, p = xp.asarray([27.5, 0.3955078125])
        xp_assert_equal(res.statistic, w)
        xp_assert_equal(res.pvalue, p)

        d[d == 0] = 1  # tie
        res = stats.wilcoxon(xp.asarray(d))
        # generated with stats.wilcoxon(d, method=PermutationMethod())
        w, p = xp.asarray([32, 0.3779296875])
        xp_assert_equal(res.statistic, w)
        xp_assert_equal(res.pvalue, p)

    @pytest.mark.parametrize('size', [3, 5, 10])
    def test_permutation_method(self, size, xp):
        rng = np.random.default_rng(92348034828501345)
        x = rng.random(size=size).tolist()
        res = stats.wilcoxon(xp.asarray(x), method=stats.PermutationMethod(rng=rng))
        ref = stats.wilcoxon(x, method='exact')  # all backends test against NumPy
        dtype = xpx.default_dtype(xp)
        xp_assert_equal(res.statistic, xp.asarray(ref.statistic, dtype=dtype))
        xp_assert_equal(res.pvalue, xp.asarray(ref.pvalue, dtype=dtype))

        x = xp.asarray(rng.random(size=size*10))
        rng = np.random.default_rng(59234803482850134)
        pm = stats.PermutationMethod(n_resamples=99, rng=rng)
        ref = stats.wilcoxon(x, method=pm)

        # preserve use of old random_state during SPEC 7 transition
        rng = np.random.default_rng(59234803482850134)
        with pytest.warns(DeprecationWarning, match="Use of keyword argument..."):
            pm = stats.PermutationMethod(n_resamples=99, random_state=rng)
            res = stats.wilcoxon(x, method=pm)

        xp_assert_equal(xp.round(res.pvalue*100)/100, res.pvalue)  # n_resamples used
        xp_assert_equal(res.pvalue, ref.pvalue)  # rng/random_state used

    @skip_xp_backends("jax.numpy", reason="`method='auto'` is incompatible with JAX")
    def test_method_auto_nan_propagate_ND_length_gt_50_gh20591(self, xp):
        # When method!='asymptotic', nan_policy='propagate', and a slice of
        # a >1 dimensional array input contained NaN, the result object of
        # `wilcoxon` could (under yet other conditions) return `zstatistic`
        # for some slices but not others. This resulted in an error because
        # `apply_along_axis` would have to create a ragged array.
        # Check that this is resolved.
        rng = np.random.default_rng(235889269872456)
        A = rng.normal(size=(51, 2))  # length along slice > exact threshold
        A[5, 1] = np.nan
        A = xp.asarray(A)
        res = stats.wilcoxon(A)
        ref = stats.wilcoxon(A, method='asymptotic')
        xp_assert_close(res.statistic, ref.statistic)
        xp_assert_close(res.pvalue, ref.pvalue)
        assert hasattr(ref, 'zstatistic')
        assert not hasattr(res, 'zstatistic')

    @pytest.mark.parametrize('method', ['exact', 'asymptotic'])
    def test_symmetry_gh19872_gh20752(self, method, xp):
        if is_jax(xp) and method == 'exact':
            pytest.skip("`method='exact'` is incompatible with JAX")
        # Check that one-sided exact tests obey required symmetry. Bug reported
        # in gh-19872 and again in gh-20752; example from gh-19872 is more concise:
        var1 = xp.asarray([62, 66, 61, 68, 74, 62, 68, 62, 55, 59])
        var2 = xp.asarray([71, 71, 69, 61, 75, 71, 77, 72, 62, 65])
        ref = stats.wilcoxon(var1, var2, alternative='less', method=method)
        res = stats.wilcoxon(var2, var1, alternative='greater', method=method)
        max_statistic = var1.shape[0] * (var1.shape[0] + 1) / 2
        assert int(res.statistic) != res.statistic
        xp_assert_close(max_statistic - res.statistic, ref.statistic)
        xp_assert_close(res.pvalue, ref.pvalue)

    @pytest.mark.parametrize("method", ('exact', stats.PermutationMethod()))
    def test_all_zeros_exact(self, method, xp):
        if is_jax(xp) and method == 'exact':
            pytest.skip("`method='exact'` is incompatible with JAX")
        # previously, this raised a RuntimeWarning when calculating Z, even
        # when the Z value was not needed. Confirm that this no longer
        # occurs when `method` is 'exact' or a `PermutationMethod`.
        res = stats.wilcoxon(xp.zeros(5), method=method)
        xp_assert_close(res.statistic, xp.asarray(0.))
        xp_assert_close(res.pvalue, xp.asarray(1.))

    def test_wilcoxon_axis_broadcasting_errors_gh22051(self, xp):
        # In previous versions of SciPy, `wilcoxon` gave an incorrect error
        # message when `AxisError` was not found in the base NumPy namespace.
        # Check that this is resolved with and without the ANP decorator.
        x = xp.asarray([1, 2, 3])
        y = xp.asarray([4, 5, 6])

        message = "Array shapes are incompatible for broadcasting."
        with pytest.raises(ValueError, match=message):
            stats.wilcoxon(x, y[:-1])

        if not is_numpy(xp):
            return  # hard to generalize the rest

        message = "operands could not be broadcast together with..."
        with pytest.raises(ValueError, match=message):
            stats.wilcoxon(x, y[:-1], _no_deco=True)

        message = "source: axis 3 is out of bounds for array of dimension 1"
        with pytest.raises(AxisError, match=message):
            stats.wilcoxon(x, y, axis=3)

        message = "`axis` must be compatible with the shape..."
        with pytest.raises(AxisError, match=message):
            stats.wilcoxon(x, y, axis=3, _no_deco=True)

    @skip_xp_backends("jax.numpy", reason="`method='exact'` is incompatible with JAX")
    def test_gh26026(self, xp):
        # gh-26026 reported inaccuracy in very small p-values; in this case
        # the returned p-value was exactly zero. Check that this is resolved.
        dtype = xp.float64  # because this test is looking for accuracy
        x = xp.asarray([23, 75, 79, 31, 71, -39, 16, 51, 17, 32, 46, 77, 69, 5, 12, 66,
                        40, 14, 7, 20, 97, 65, 11, 90, 81, -2, 19, 6, -98, 83, -56, 50,
                        70, 95, 96, -68, 87, 72, 44, 91, 13, 10, 35, 21, 53, 36, 47, 89,
                        55, 45, 22, 92, 61, 33, 84, 18, 76, 24, 88, 57, 1, 25, 94, 30,
                        -60, 73, 85, 59, 52, 62, 48, 49, 29, 15, 43, 42, -9, 26, 58, 4,
                        78, 3, 64, 67, 37, 41, 86, 27, 28, 63, 93, -34, 74, 8, 80, 100,
                        99, 82, 38, 54], dtype=dtype)
        res = stats.wilcoxon(x, method='exact')
        ref = xp.asarray(51499060970173 / 633825300114114700748351602688, dtype=dtype)
        xp_assert_close(res.pvalue, ref)


# data for k-statistics tests from
# https://cran.r-project.org/web/packages/kStatistics/kStatistics.pdf
# see nKS "Examples"
x_kstat = [16.34, 10.76, 11.84, 13.55, 15.85, 18.20, 7.51, 10.22, 12.52, 14.68,
           16.08, 19.43, 8.12, 11.20, 12.95, 14.77, 16.83, 19.80, 8.55, 11.58,
           12.10, 15.02, 16.83, 16.98, 19.92, 9.47, 11.68, 13.41, 15.35, 19.11]


def _exact_kstat_ref(arr):
    """Independent exact-Fraction oracle returning (k1, k2, k3, k4, v1, v2)."""
    xs = [Fraction(int(v)) if isinstance(v, (bool, int, np.bool_, np.integer))
          else Fraction(float(v)) for v in np.asarray(arr).tolist()]
    n = len(xs)
    mu = sum(xs) / n
    s2 = sum((v - mu) ** 2 for v in xs)
    k2 = s2 / (n - 1) if n >= 2 else None
    v1 = k2 / n if n >= 2 else None
    k3 = (n * sum((v - mu) ** 3 for v in xs) / ((n - 1) * (n - 2))
          if n >= 3 else None)
    if n >= 4:
        s4 = sum((v - mu) ** 4 for v in xs)
        k4 = (n * (n + 1) * s4 - 3 * (n - 1) * s2 ** 2) / (
            (n - 1) * (n - 2) * (n - 3)
        )
        v2 = (2 * n * k2 ** 2 + (n - 1) * k4) / (n * (n + 1))
    else:
        k4 = v2 = None
    return mu, k2, k3, k4, v1, v2


def _rn_even_bits(q, p, emin, emax):
    """Independent pure-Python IEEE-754 RN-even bit encoder for (p, emin, emax)."""
    fbits = p - 1
    exp_max = 2 * emax + 1
    sign_shift = exp_max.bit_length() + fbits
    if q == 0:
        return 0
    neg = q < 0
    num = -q.numerator if neg else q.numerator
    den = q.denominator
    e = num.bit_length() - den.bit_length()
    if (e >= 0 and num < (den << e)) or (e < 0 and (num << (-e)) < den):
        e -= 1
    sb = (1 << sign_shift) if neg else 0
    if e > emax:
        return sb | (exp_max << fbits)
    if e < emin - p:
        return sb
    ue = max(e, emin) - fbits
    sn, sd = (num, den << ue) if ue >= 0 else (num << (-ue), den)
    m, rem = divmod(sn, sd)
    if (rem << 1) > sd or ((rem << 1) == sd and (m & 1)):
        m += 1
    if m == 0:
        return sb
    ve = ue
    while m >= (1 << p):
        m >>= 1
        ve += 1
    if ve > emax - fbits:
        return sb | (exp_max << fbits)
    eb = 0 if (ve == emin - fbits and m < (1 << fbits)) else ve + fbits + emax
    frac = m if eb == 0 else (m & ((1 << fbits) - 1))
    return sb | (eb << fbits) | frac


@make_xp_test_case(stats.kstat)
class TestKstat:
    @skip_xp_backends(np_only=True, reason="binary64 endpoint rounding")
    def test_exact_mean_rounding_edges(self, xp):
        t = np.finfo(np.float64).smallest_subnormal
        # Half a step on either side of the transition into normal values.
        for k in [0, 1, 2, 2**52-2, 2**52-1, 2**52]:
            for sign in (-1, 1):
                row = sign * np.array([k*t, (k+1)*t])
                ref = float(Fraction(float(t))*sign*Fraction(2*k+1, 2))
                assert float(stats.kstat(row, 1)).hex() == ref.hex()
        assert float(stats.kstat(np.array([-t, t]), 1)).hex() == 0.0.hex()

    def test_moments_normal_distribution(self, xp):
        rng = np.random.RandomState(32149)
        data = xp.asarray(rng.randn(12345), dtype=xp.float64)
        moments = xp.stack([stats.kstat(data, n) for n in [1, 2, 3, 4]])

        expected = xp.asarray([0.011315, 1.017931, 0.05811052, 0.0754134],
                              dtype=data.dtype)
        xp_assert_close(moments, expected, rtol=1e-4)

        # test equivalence with `stats.moment`
        m1 = stats.moment(data, order=1)
        m2 = stats.moment(data, order=2)
        m3 = stats.moment(data, order=3)
        xp_assert_close(xp.stack((m1, m2, m3)), expected[:-1], atol=0.02, rtol=1e-2)

    @pytest.mark.filterwarnings("ignore:invalid value encountered")  # Dask
    def test_empty_input(self, xp):
        with eager_warns(SmallSampleWarning, match=too_small_1d_not_omit, xp=xp):
            res = stats.kstat(xp.asarray([]))
        xp_assert_equal(res, xp.asarray(xp.nan))

    def test_nan_input(self, xp):
        data = xp.arange(10.)
        data = xp.where(data == 6, xp.nan, data)

        xp_assert_equal(stats.kstat(data), xp.asarray(xp.nan))

    @pytest.mark.parametrize('n', [0, 4.001])
    def test_kstat_bad_arg(self, n, xp):
        # Raise ValueError if n > 4 or n < 1.
        data = xp.arange(10)
        message = 'k-statistics only supported for 1<=n<=4'
        with pytest.raises(ValueError, match=message):
            stats.kstat(data, n=n)

    @pytest.mark.parametrize('case', [(1, 14.02166666666667),
                                      (2, 12.65006954022974),
                                      (3, -1.447059503280798),
                                      (4, -141.6682291883626)])
    def test_against_R(self, case, xp):
        # Test against reference values computed with R kStatistics, e.g.
        # options(digits=16)
        # library(kStatistics)
        # data <-c (16.34, 10.76, 11.84, 13.55, 15.85, 18.20, 7.51, 10.22,
        #           12.52, 14.68, 16.08, 19.43, 8.12, 11.20, 12.95, 14.77,
        #           16.83, 19.80, 8.55, 11.58, 12.10, 15.02, 16.83, 16.98,
        #           19.92, 9.47, 11.68, 13.41, 15.35, 19.11)
        # nKS(4, data)
        n, ref = case
        res = stats.kstat(xp.asarray(x_kstat), n)
        xp_assert_close(res, xp.asarray(ref))

    @pytest.mark.parametrize('n, ref', [(2, 12.7), (3, 62.7), (4, 287.7)])
    def test_large_mean(self, n, ref, xp):
        # gh-27022 reported loss of precision for data with a large mean.
        # `ref` is the exact value, which does not depend on the offset.
        x = xp.asarray([0., 1., 2., 4., 9.], dtype=xp.float64) + 1e15
        xp_assert_close(stats.kstat(x, n), xp.asarray(ref, dtype=xp.float64))

    @skip_xp_backends(np_only=True, reason="NumPy integer and binary64 limits")
    def test_exact_mean(self, xp):
        info = np.iinfo(np.int64)
        x = np.array([info.min, info.max], dtype=np.int64)
        assert_equal(stats.kstat(x, n=1), -0.5)
        high = np.finfo(np.float64).max
        assert_equal(stats.kstat(np.array([high, high]), n=1), high)

    @skip_xp_backends(np_only=True, reason="exact NumPy integer reduction")
    def test_one_count_before_conversion(self, xp):
        # Connects gh-27002 (integer overflow) and gh-27022 (shifted cancellation):
        # premature float64 promotion collapses all three adjacent-pair samples.
        a = np.array([0, 1], dtype=np.int64)
        b = a + np.int64(2**53)
        c = np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64)
        for sample in (a, b, c):
            assert_equal(stats.kstat(sample, n=2), 0.5)
            assert_equal(stats.kstatvar(sample, n=1), 0.25)
        x = np.array([[2**53, 2**53], [2**53, 2**53 + 1]], dtype=np.int64)
        assert_equal(stats.kstat(x, n=2, axis=1), [0., 0.5])
        u4 = np.array([2**64 - 4, 2**64 - 3, 2**64 - 2, 2**64 - 1], dtype=np.uint64)
        assert_equal(stats.kstat(u4, n=2), 5 / 3)
        assert_equal(stats.kstat(u4, n=3), 0.0)
        assert_equal(stats.kstat(u4, n=4), -10 / 3)
        assert_equal(stats.kstatvar(u4, n=1), 5 / 12)
        assert_equal(stats.kstatvar(u4, n=2), 11 / 18)

    @skip_xp_backends(np_only=True, reason="binary64 rounding after cancellation")
    @pytest.mark.parametrize("x, expected", [
        ([-1., 1., 0., 2.**-60], -2.**-60),
        ([2.**18, 1., -2.**18, -1.], 0.),
        (2.**20 + np.array([2.**18, 1., -2.**18, -1.]), 0.),
    ])
    def test_third_cancellation(self, x, expected, xp):
        # gh-27022, two cases from lesshaste. The first has k3 = -t + t**3/4.
        x = np.asarray(x)
        assert_equal(stats.kstat(x, n=3), expected)
        assert_equal(stats.kstat(x[::-1], n=3), expected)

    @skip_xp_backends(np_only=True, reason="NumPy bin alignment")
    def test_exact_block_merge(self, xp):
        x = np.ones(65537)
        x[-1] = 2.**40
        t = 2**40 - 1
        for n in (2, 3):
            assert_equal(stats.kstat(x, n), t**n / x.size)
            assert_equal(stats.kstat(x[::-1], n), t**n / x.size)

    @skip_xp_backends(np_only=True, reason="binary64 subnormal outputs")
    def test_underflow(self, xp):
        assert_equal(stats.kstat(np.array([0., 2.**-536])), 2.**-1073)

    @skip_xp_backends(np_only=True, reason="full binary64 exponent range")
    def test_constant_max(self, xp):
        for n in (4, 5, 7, 129):
            x = np.full(n, np.finfo(np.float64).max)
            assert_equal(stats.kstat(x, 4), 0.)
            x[-1] = 0.
            assert_equal(stats.kstat(x, 1), int(np.finfo(float).max)*(n-1)/n)

    @skip_xp_backends(np_only=True, reason="binary32 midpoint direction")
    def test_single_round(self, xp):
        x = np.array([[4., 2.**-22, 0., t] for t in (-2.**-80, 0., 2.**-80)],
                     dtype=np.float32)
        expected = np.array([1., 1., 1. + 2.**-23], dtype=np.float32)
        for sign in (-1, 1):
            y = stats.kstat(sign*x, 1, axis=1)
            assert y.dtype == np.float32
            assert_equal(y, sign*expected)
        x = np.array([2.**120, -2.**120, 2.**-100], dtype=np.float32)
        assert_equal(stats.kstat(x, 1), np.float32(2.**-100 / 3))
        t = np.float32(2.**-149)
        assert_equal(stats.kstat(np.array([0., t], dtype=np.float32), 1), 0.)
        assert_equal(stats.kstat(np.array([t, 2*t], dtype=np.float32), 1), 2*t)

    @skip_xp_backends(np_only=True, reason="exact NumPy bool and binary16 rounding")
    def test_bool_and_float16_exact(self, xp):
        b = np.array([True, False, True, True, False, False, True, False] * 30)
        v2_ref = _exact_kstat_ref(b)[5]
        got_b = stats.kstatvar(b, 2)
        assert got_b.dtype == np.float64
        assert int(got_b.view(np.uint64)) == _rn_even_bits(v2_ref, 53, -1022, 1023)

        # Finite float16 fourth cumulant / variance checked against independent
        # pure-Python _rn_even_bits (no private Cython encoder hook).
        f16 = np.array([1., 2., 3., 10., -5., 0.5, 0.25, 7.], dtype=np.float16)
        _, _, _, k4, _, v2 = _exact_kstat_ref(f16)
        for got, exact_q in [(stats.kstat(f16, 4), k4),
                             (stats.kstatvar(f16, 2), v2)]:
            assert got.dtype == np.float16
            assert int(got.view(np.uint16)) == _rn_even_bits(exact_q, 11, -14, 15)

        rows = np.array([[4., 2.**-9, 0., r]
                         for r in (-2.**-24, 0., 2.**-24)], dtype=np.float16)
        exp = np.array([1., 1., 1. + 2.**-10], dtype=np.float16)
        for sign in (-1, 1):
            y = stats.kstat(sign * rows, 1, axis=1)
            assert y.dtype == np.float16
            assert_equal(y, sign * exp)
        h = np.float16(2.**-24)
        assert_equal(stats.kstat(np.array([0., h], dtype=np.float16), 1), 0.)
        assert_equal(stats.kstat(np.array([h, 2*h], dtype=np.float16), 1), 2*h)
        ov = np.array([-508., -60., -20., -4., 0., 4., 20., 60., 508.],
                      dtype=np.float16)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert_equal(stats.kstat(ov, 2), np.float16(np.inf))
        ov[3] = -4. + 2.**-8
        ov[5] = 4. - 2.**-8
        assert_equal(stats.kstat(ov, 2), np.float16(65504.))

    @skip_xp_backends(np_only=True, reason="direct _scaled_kstat warning & large-N f16")
    def test_scaled_kstat_nonfinite_and_float16_large_n(self, xp):
        from scipy.stats._morestats import _scaled_kstat

        for dt in (np.float16, np.float32, np.float64):
            for inf_val in (np.inf, -np.inf):
                arr = xp.asarray([inf_val, 1.0, 2.0, 3.0], dtype=getattr(xp, dt.__name__))
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    got = _scaled_kstat(arr, 1, 0, False, xp)
                assert got.dtype == arr.dtype
                assert_equal(np.asarray(got), dt(inf_val))

        # N = 70_000 exceeds float16 max (65504): dividing directly by (n - 1)
        # or summing in float16 overflows, whereas float32 evaluation + frexp
        # prefactor splitting preserves finite nonzero accuracy across orders.
        base = np.array([-2.0, -0.25, 0.25, 0.5, 0.5, 0.75, 1.5], dtype=np.float16)
        big_f16 = xp.asarray(np.tile(base, 10_000), dtype=xp.float16)
        big_f64 = xp.asarray(np.tile(base.astype(np.float64), 10_000), dtype=xp.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for order, var, rtol in [
                (1, False, 5e-3), (2, False, 5e-3), (3, False, 2e-2),
                (4, False, 2e-2), (2, True, 5e-3), (4, True, 2e-2),
            ]:
                got = _scaled_kstat(big_f16, order, 0, var, xp)
                ref = _scaled_kstat(big_f64, order, 0, var, xp)
                assert got.dtype == xp.float16
                assert np.isfinite(float(got)) and float(got) != 0.0
                assert_allclose(float(got), float(ref), rtol=rtol)

    @skip_xp_backends(np_only=True, reason="C17 order-1/2 parity against Fraction oracle")
    def test_c17_order12_matches_exact_oracle(self, xp):
        rng = np.random.default_rng(27051)
        fmt_spec = {
            np.float16: (11, -14, 15, np.uint16),
            np.float32: (24, -126, 127, np.uint32),
            np.float64: (53, -1022, 1023, np.uint64),
        }
        samples = [
            rng.standard_normal(32),
            1e6 + rng.standard_normal(257),
            (1e6 + rng.standard_normal(514))[::2],
            rng.standard_normal(513),
            rng.standard_normal(1026)[::2],
            rng.standard_normal(32).astype(np.float32),
            rng.standard_normal(513).astype(np.float32),
            rng.standard_normal(1026).astype(np.float32)[::2],
            rng.uniform(-2.0, 2.0, 65).astype(np.float16),
        ]
        for arr in samples:
            p, emin, emax, ut = fmt_spec[arr.dtype.type]
            k1, k2, _, _, v1, _ = _exact_kstat_ref(arr)
            for got, q in [(stats.kstat(arr, 1), k1),
                           (stats.kstat(arr, 2), k2),
                           (stats.kstatvar(arr, 1), v1)]:
                assert got.dtype == arr.dtype
                assert int(got.view(ut)) == _rn_even_bits(q, p, emin, emax)

        mat = rng.standard_normal((8, 32))
        got_m1 = stats.kstat(mat, 1, axis=1)
        got_m2 = stats.kstat(mat, 2, axis=1)
        for r in range(8):
            k1, k2, _, _, _, _ = _exact_kstat_ref(mat[r])
            assert int(got_m1[r].view(np.uint64)) == _rn_even_bits(k1, 53, -1022, 1023)
            assert int(got_m2[r].view(np.uint64)) == _rn_even_bits(k2, 53, -1022, 1023)

    def test_mixed_band_array_api(self, xp):
        # The small terms can lie between opposite large terms. The
        # count need not be a power of two. Check both placements.
        for exp, size in ((50, 23), (100, 4), (250, 7)):
            vals = [2.**exp, 1., 2.] + [0.]*(size-4) + [-2.**exp]
            mu, _, k3, *_ = _exact_kstat_ref(vals)
            for row in (vals, vals[::-1]):
                arr = xp.asarray(row, dtype=xp.float64)
                for j, ref in ((1, mu), (3, k3)):
                    xp_assert_close(stats.kstat(arr, j),
                                    xp.asarray(float(ref), dtype=xp.float64),
                                    rtol=1e-12)
        high = xp.finfo(xp.float64).max
        arr = xp.full((5,), high, dtype=xp.float64)
        xp_assert_close(stats.kstat(arr, 1), xp.asarray(high, dtype=xp.float64),
                        rtol=0, atol=0)
        for exp in (100, 250):
            vals = [2.0**exp, -2.0**exp, 1.0, 2.0]
            mu, k2, k3, k4, _, v2 = _exact_kstat_ref(vals)
            arr = xp.asarray(vals, dtype=xp.float64)
            for j, ref in [(1, mu), (2, k2), (3, k3), (4, k4)]:
                xp_assert_close(
                    stats.kstat(arr, j),
                    xp.asarray(float(ref), dtype=xp.float64),
                    rtol=1e-12,
                )
            xp_assert_close(
                stats.kstatvar(arr, 2),
                xp.asarray(float(v2), dtype=xp.float64),
                rtol=1e-12,
            )
        mb = xp.asarray([2.0**1000, -2.0**1000, 2.0**-1000], dtype=xp.float64)
        xp_assert_close(
            stats.kstat(mb, 1),
            xp.asarray(2.0**-1000 / 3.0, dtype=xp.float64),
            rtol=1e-14,
        )

    @skip_xp_backends(np_only=True, reason="subprocess C17 <fenv.h> rounding & flags")
    def test_directed_rounding_and_sticky_fp_flags_subprocess(self, xp):
        script = """
import ctypes, ctypes.util, sys, warnings
import numpy as np
from scipy import stats

lib_name = 'ucrtbase' if sys.platform == 'win32' else ctypes.util.find_library('m')
lib = ctypes.CDLL(lib_name) if lib_name else ctypes.CDLL(None)
for sym in ('fegetround', 'fesetround', 'fetestexcept', 'feclearexcept', 'feraiseexcept'):
    if not hasattr(lib, sym):
        lib = ctypes.CDLL(None)
        break
if not all(hasattr(lib, s) for s in ('fegetround', 'fesetround', 'fetestexcept',
                                     'feclearexcept', 'feraiseexcept')):
    sys.exit(0)

rows = [
    np.array([4., 2.**-22, 0., 2.**-80], dtype=np.float32),
    np.array([0., 2.**-149, 2.**-148, 0., 2.**-149], dtype=np.float32),
    np.array([4., 2.**-9, 0., 2.**-24], dtype=np.float16),
    1e6 + np.linspace(0., 100., 257),
]
refs = [[stats.kstat(r, j) for j in (1, 2, 3, 4)] + [stats.kstatvar(r, 2)] for r in rows]
orig = lib.fegetround()
try:
    for cand in (0, 0x400, 0x800, 0xc00, 1, 2, 3):
        if cand != orig and lib.fesetround(cand) == 0 and lib.fegetround() == cand:
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                for r, ref in zip(rows, refs):
                    got = [stats.kstat(r, j) for j in (1, 2, 3, 4)] + [stats.kstatvar(r, 2)]
                    for g, e in zip(got, ref):
                        assert g.dtype == e.dtype and g.tobytes() == e.tobytes()
finally:
    lib.fesetround(orig)

probe_flag = 0
for bit in (0x08, 0x04, 0x01):
    lib.feclearexcept(0x3f)
    if lib.feraiseexcept(bit) == 0 and (lib.fetestexcept(bit) & bit) == bit:
        probe_flag = bit
        break
lib.feclearexcept(0x3f)
if probe_flag:
    from scipy.stats._kstat import _kstat
    reject_row = np.zeros(259, dtype=np.float64)
    reject_row[0], reject_row[1], reject_row[-1] = 1.0, -1.0, 2.0**-100
    acc_row = 1e6 + np.linspace(0., 10., 64)
    # Call _kstat directly because NumPy ufuncs (such as _contains_nan's isnan)
    # reset sticky FP flags via PyUFunc_clearfperr().
    lib.feraiseexcept(probe_flag)
    _ = _kstat(reject_row, 1, -1, False)
    _ = _kstat(acc_row, 2, -1, False)
    assert (lib.fetestexcept(probe_flag) & probe_flag) == probe_flag
    lib.feclearexcept(0x3f)
    _ = _kstat(reject_row, 1, -1, False)
    assert (lib.fetestexcept(probe_flag) & probe_flag) == 0
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    @skip_xp_backends(np_only=True, reason="exhaustive miniature-float oracle check")
    def test_ratio_bits_miniature_float_exhaustive(self, xp):
        p, emin, emax = 3, -2, 3
        pos_grid = []
        for bits in range(1, 0x1c):
            exp = (bits >> 2) & 0x7
            frac = bits & 0x3
            val = (Fraction(frac, 1 << 4) if exp == 0
                   else Fraction(4 + frac, 4) * Fraction(2) ** (exp - 3))
            pos_grid.append((bits, val))
        assert _rn_even_bits(Fraction(0), p, emin, emax) == 0
        all_pts = [(0, Fraction(0))] + pos_grid + [(0x1c, Fraction(16))]
        eps = Fraction(1, 1 << 10)
        for idx in range(len(all_pts) - 1):
            b0, v0 = all_pts[idx]
            b1, v1 = all_pts[idx + 1]
            mid = (v0 + v1) / 2
            tie_bits = b0 if (b0 & 1) == 0 else b1
            for q, exp_b in [(v0, b0), (mid - eps, b0), (mid, tie_bits),
                             (mid + eps, b1), (v1, b1)]:
                if q == 0:
                    continue
                for neg in (0, 1):
                    qs = -q if neg else q
                    assert _rn_even_bits(qs, p, emin, emax) == ((neg << 5) | exp_b)

    @skip_xp_backends(np_only=True, reason="distinct NumPy scalar types")
    def test_longdouble_dispatch(self, xp):
        x = np.arange(5, dtype=np.longdouble)
        for f in (stats.kstat, stats.kstatvar):
            assert f(x, 1).dtype.type is np.longdouble

    @pytest.mark.parametrize("dtype, order, variance, exponent", [
        ("float64", 1, True, 513), ("float64", 2, True, 254),
        ("float64", 3, False, 342), ("float64", 4, False, 257),
        ("float32", 1, True, 64), ("float32", 2, True, 31),
        ("float32", 3, False, 44)])
    def test_finite_after_scaling(self, dtype, order, variance, exponent, xp):
        t = 2**exponent
        if not variance:
            data = [0]*9999 + [t]
            expected = t**order / len(data)
        elif order == 1:
            data = [-t, t]*500
            expected = t**2 / (len(data)-1)
        else:
            data = [0, t, 2*t, 4*t, 8*t]*200
            n = len(data)
            s2, s4 = [sum((v-3*t)**j for v in data) for j in (2, 4)]
            k2 = Fraction(s2, n-1)
            k4 = Fraction(n*(n+1)*s4-3*(n-1)*s2**2, (n-1)*(n-2)*(n-3))
            expected = float((2*n*k2**2+(n-1)*k4)/(n*(n+1)))
        dt = getattr(xp, dtype)
        x = xp.asarray([float(v) for v in data], dtype=dt)
        f = stats.kstatvar if variance else stats.kstat
        xp_assert_close(f(x, order), xp.asarray(expected, dtype=dt),
                        rtol=32*xp.finfo(dt).eps)

    @skip_xp_backends(np_only=True, reason="NumPy bin alignment")
    def test_zero_blocks_retain_count(self, xp):
        x = np.zeros(3*65536)
        x[-1] = 2.**200
        assert_equal(stats.kstat(x, 4), 2.**800 / x.size)
        assert_equal(stats.kstat(x[::-1], 4), 2.**800 / x.size)
        x[0], x[-1] = -1e300, 1e300
        assert_equal(stats.kstat(x, 3), 0.)
        x[0], x[1], x[2], x[3], x[-1] = 1., 2., 3., 4., 2.**220
        n, t = x.size, 2**220
        a, b, c, h = (1 + 2**j + 3**j + 4**j + t**j for j in range(1, 5))
        d = n*b - a*a
        f = n**3*h - 4*n*n*a*c + 6*n*a*a*b - 3*a**4
        den = n*n*(n-1)*(n-2)*(n-3)
        assert_equal(stats.kstat(x, 1), a/n)
        assert_equal(stats.kstat(x, 4), ((n+1)*f - 3*(n-1)*d*d)/den)
        assert_equal(stats.kstatvar(x, 2),
                     ((n-1)**2*f - (n*n-3)*d*d)/(den*n*(n-1)))

    @skip_xp_backends(np_only=True, reason="NumPy warning categories")
    @pytest.mark.parametrize("size", [4, 5])
    def test_nonfinite(self, size, xp):
        x = np.full(size, -0.)
        assert not np.signbit(stats.kstat(x, 1))
        for f, j in [(stats.kstat, n) for n in range(1, 5)] + [
                (stats.kstatvar, 1), (stats.kstatvar, 2)]:
            x[0] = np.nan
            assert np.isnan(f(x, j))
            for value in (np.inf, -np.inf):
                x[0] = value
                if f is stats.kstat and j == 1:
                    assert_equal(f(x, j), x[0])
                else:
                    with pytest.warns(RuntimeWarning, match="invalid value"):
                        assert np.isnan(f(x, j))
            x[:2] = [-np.inf, np.inf]
            with pytest.warns(RuntimeWarning, match="invalid value"):
                assert np.isnan(f(x, j))
            x[1] = 0.

    @skip_xp_backends(np_only=True, reason="NumPy warning & empty-buffer safety")
    def test_zero_stride_nonfinite_warning_and_empty_outer_shapes(self, xp):
        from scipy.stats._kstat import _kstat

        for dt in (np.float16, np.float32, np.float64):
            for val, expect_warn in [(1.0, False), (-0.0, False),
                                     (np.nan, False), (np.inf, True),
                                     (-np.inf, True)]:
                dense = np.full(8, val, dtype=dt)
                bcast = np.broadcast_to(np.array(val, dtype=dt), (8,))
                for order in (1, 2, 4):
                    with warnings.catch_warnings(record=True) as w_dense:
                        warnings.simplefilter("always")
                        r_dense = stats.kstat(dense, order)
                    with warnings.catch_warnings(record=True) as w_bcast:
                        warnings.simplefilter("always")
                        r_bcast = stats.kstat(bcast, order)
                    assert r_dense.dtype == r_bcast.dtype == dt
                    assert_equal(r_dense, r_bcast)
                    want_w = expect_warn and order >= 2
                    assert bool(w_dense) == want_w
                    assert bool(w_bcast) == want_w
        for shape in [(0, 8), (2, 0, 8), (0, 0, 8)]:
            for dt, out_dt in [(np.float16, np.float16),
                               (np.float32, np.float32),
                               (np.float64, np.float64),
                               (np.int64, np.float64),
                               (bool, np.float64)]:
                arr = np.empty(shape, dtype=dt)
                for order in (1, 2, 4):
                    got = _kstat(arr, order, -1)
                    assert got.shape == shape[:-1] and got.dtype == out_dt
                    pub = stats.kstat(arr, order, axis=-1)
                    assert pub.shape == shape[:-1] and pub.dtype == out_dt

    @skip_xp_backends(np_only=True, reason="exact NumPy integer reduction")
    @pytest.mark.parametrize("shift", [0, 2**57])
    def test_integer_pair_assignment(self, shift, xp):
        b = 2**56
        x = np.array([[-b-1, -b+1, b-3, b+3],
                      [-b-3, -b+3, b-1, b+1],
                      [-b-3, -b-1, b+1, b+3]], dtype=np.int64)
        assert_equal(stats.kstat(x+shift, n=3, axis=1), [32.*b, -32.*b, 0.])

    @skip_xp_backends(np_only=True, reason="exact NumPy integer reduction")
    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_integer_endpoints(self, dtype, xp):
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        x = np.array([low, low+1, high-3, high], dtype=dtype)
        for r in (3, 4):
            x[-2] = high-r
            expected = (r*r-1)*(2*(high-low)-1-r) / 4
            assert_equal(stats.kstat(x, n=3), expected)

    @skip_xp_backends(np_only=True, reason="integer observations before conversion")
    def test_two_levels(self, xp):
        n = 257
        for k in (1, 120, 123, 128, 129, 134, 137, 256):
            row = [0]*(n-k) + [3]*k
            for last in (3, 2):
                row[-1] = last
                _, _, k3, k4, _, v2 = _exact_kstat_ref(row)
                x = np.array(row, dtype=np.int64) + 2**60
                for data in (x, x[::-1]):
                    assert_equal(stats.kstat(data, 3), float(k3))
                    assert_equal(stats.kstat(data, 4), float(k4))
                    assert_equal(stats.kstatvar(data, 2), float(v2))

    @skip_xp_backends(np_only=True, reason="integer carries before NumPy promotion")
    @pytest.mark.parametrize("size", [5, 7, 129])
    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_full_integer_range(self, size, dtype, xp):
        info = np.iinfo(dtype)
        x = np.full(size, info.min, dtype=dtype)
        x[-1] = info.max
        gap = int(info.max) - int(info.min)
        for j in (2, 3, 4):
            assert_equal(stats.kstat(x, j), gap**j / size)
        assert_equal(stats.kstatvar(x, 1), gap**2 / size**2)
        assert_equal(stats.kstatvar(x, 2), gap**4 / size**2)

    def test_balanced_variance(self, xp):
        n = 100000
        t = 1.e72
        x = xp.asarray([-t, t]*(n//2), dtype=xp.float64)
        expected = -2*n*t**4 / ((n-1)**2*(n-3))
        xp_assert_close(stats.kstatvar(x, 2), xp.asarray(expected, dtype=xp.float64),
                        rtol=1e-10)

    @skip_xp_backends(np_only=True, reason="rounding of individual binary64 terms")
    @pytest.mark.parametrize("e", [32, 340])
    def test_eight_observations(self, e, xp):
        t = 2.**e
        x = np.tile([0., 0., 0., t, 2*t, 3*t, 3*t, 3*t], (3, 1))
        x[:, 0] = np.array([70., 0., -70.])*2.**(-3*e)
        for j in (1, 2, 4):
            values = stats.kstat(x, j, axis=-1)
            assert_equal(values, values[1])
        assert_equal(stats.kstatvar(x, 2, axis=-1), [-1., 0., 1.])
        assert np.count_nonzero(stats.kstat(x, 3, axis=-1)) == 2

    @skip_xp_backends(np_only=True, reason="binary64 rounding of all four orders")
    @pytest.mark.parametrize("e", [32, 200])
    def test_eight_asymmetric(self, e, xp):
        x = np.tile([0., 6., 12., 20., 114., 114., 140., 162.], (3, 1)) * 2.**e
        x[:, 0] = np.array([-105., 0., 105.]) * 2.**(-3*e)
        for data in (x, x[:, ::-1], x[:, [5, 0, 4, 7, 1, 3, 6, 2]]):
            for j, v in enumerate((71., 4584., 360704/7, -336208896/7), 1):
                assert_equal(stats.kstat(data, j, axis=1), v * 2.**(j*e))
            assert_equal(stats.kstatvar(data, 2, axis=1), [520852., 0., -520852.])

    @skip_xp_backends(np_only=True, reason="exact NumPy integers before conversion")
    def test_signed_variance_at_offset(self, xp):
        x = np.array([[0, 4, 0, 6, 39, 35, 39, 33],
                      [0, 0, 0, 13, 39, 39, 39, 26],
                      [0, 18, 0, -1, 39, 21, 39, 40]], dtype=np.int64)
        for data in (x, 2**60 - x, x - 2**60, 2**55 + x):
            assert_equal(stats.kstat(data, 2, axis=1), [338.]*3)
            assert_equal(stats.kstatvar(data, 2, axis=1), [-3696., 0., 2016.])

    def test_joint_bit_incidence(self, xp):
        x = xp.asarray([[0, 3, 5, 6], [1, 2, 4, 7]], dtype=xp.float64)
        xp_assert_close(stats.kstat(x, 3, axis=1),
                        xp.asarray([-16., 16.], dtype=xp.float64))
        y = xp.asarray([[0, 3, 5, 6, 9, 10, 12, 15],
                        [1, 2, 4, 7, 8, 11, 13, 14]], dtype=xp.float64)
        ref = xp.asarray([-14312/35, -32744/35], dtype=xp.float64)
        xp_assert_close(stats.kstat(y, 4, axis=1), ref)

    @skip_xp_backends(np_only=True, reason="ks_compact 18-bit & ks_emit 320-bit bounds")
    def test_compact_18bit_and_emit_320bit_overflow_boundaries(self, xp):
        # 1. ks_compact 18-bit-span boundary (x_i = 2**18 - 1 = 262143) across
        #    n in (12, 18, 32, 128), where 64-bit e and 4*e would overflow.
        hi18 = (1 << 18) - 1
        for n in (12, 18, 32, 128):
            for pat in (
                [0] * (n - 1) + [hi18],
                [hi18] * (n - 1) + [0],
                [0, 1, hi18 - 1, hi18] * (n // 4) + [hi18] * (n % 4),
            ):
                arr = np.array(pat, dtype=np.int64) + np.int64(1 << 58)
                _, _, k3, k4, _, v2 = _exact_kstat_ref(arr)
                assert int(stats.kstat(arr, 3).view(np.uint64)) == _rn_even_bits(
                    k3, 53, -1022, 1023
                )
                assert int(stats.kstat(arr, 4).view(np.uint64)) == _rn_even_bits(
                    k4, 53, -1022, 1023
                )
                assert int(stats.kstatvar(arr, 2).view(np.uint64)) == _rn_even_bits(
                    v2, 53, -1022, 1023
                )

        # 2. ks_emit / ks_short / ks_windows 17-octave span boundary at n = 128
        #    (M = (2 - 2**-52) * 2**17, unit = 2**-52, |v_i| < 2**70), where
        #    left * f and right * dd reach 322..323 bits and require 6 limbs.
        m_hi = float.fromhex("0x1.fffffffffffffp+17")
        stream = np.array(
            [m_hi] * 96 + [-m_hi] * 31 + [1.0, -m_hi, m_hi] + [m_hi] * 12,
            dtype=np.float64,
        )
        for row in (
            stream[:128],
            np.array([m_hi] * 108 + [-m_hi] * 19 + [1.0], dtype=np.float64),
            np.array([m_hi] * 64 + [-m_hi] * 63 + [1.0], dtype=np.float64),
        ):
            _, _, k3, k4, _, v2 = _exact_kstat_ref(row)
            assert int(stats.kstat(row, 3).view(np.uint64)) == _rn_even_bits(
                k3, 53, -1022, 1023
            )
            assert int(stats.kstat(row, 4).view(np.uint64)) == _rn_even_bits(
                k4, 53, -1022, 1023
            )
            assert int(stats.kstatvar(row, 2).view(np.uint64)) == _rn_even_bits(
                v2, 53, -1022, 1023
            )

        wins = np.lib.stride_tricks.sliding_window_view(stream, 128)
        got_w4 = stats.kstat(wins, 4, axis=1)
        got_wv2 = stats.kstatvar(wins, 2, axis=1)
        for idx_w in range(wins.shape[0]):
            _, _, _, k4, _, v2 = _exact_kstat_ref(wins[idx_w])
            assert int(got_w4[idx_w].view(np.uint64)) == _rn_even_bits(
                k4, 53, -1022, 1023
            )
            assert int(got_wv2[idx_w].view(np.uint64)) == _rn_even_bits(
                v2, 53, -1022, 1023
            )

    @skip_xp_backends(np_only=True, reason="non-native byte order and strides")
    @pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4",
                                       ">i8", ">u8", ">f8"])
    @pytest.mark.parametrize("size", [2, 3, 4, 5, 10, 128, 129])
    def test_strided_reductions(self, dtype, size, xp):
        x = np.zeros((size, 3), dtype=dtype)
        x[0] = [0, 1, 15]
        x.flags.writeable = False
        for j in range(1, min(4, size)+1):
            ref = np.array([0., 1., 15.])**j / size
            assert_equal(stats.kstat(x[::-1], j, axis=0), ref)
            if j in (2, 4):
                ref = np.array([0., 1., 15.])**j / size**2
                assert_equal(stats.kstatvar(x, j//2, axis=0), ref)

    @skip_xp_backends(np_only=True, reason="zero strides and output aliasing")
    def test_repeated_axes(self, xp):
        b = 2**60
        x = np.array([0, 3, 5, 6], dtype=np.int64) + b
        rows = np.broadcast_to(x, (7, 4))
        out = stats.kstat(rows, 3, axis=1)
        assert_equal(out, np.full(7, -16.))
        out[0] = 0
        assert out[1] == -16.
        assert_equal(stats.kstat(rows, 3, axis=0), np.zeros(4))
        assert_equal(stats.kstat(rows, 1, axis=0), x.astype(float))
        assert_equal(stats.kstatvar(rows, 2, axis=1), np.full(7, 35/2))

    @skip_xp_backends(np_only=True, reason="overlapping NumPy strides")
    def test_overlapping_windows(self, xp):
        data = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 3], dtype=np.int64)
        x = np.lib.stride_tricks.sliding_window_view(data + 2**60, 4)[::2]
        assert_equal(stats.kstat(x, 2, axis=1)[:2], [0., 1/3])
        for mask in range(32):
            bits = (mask >> np.arange(5, dtype=np.int64)) & 1
            rows = np.lib.stride_tricks.sliding_window_view(bits + 2**60, 4)
            ones = np.array([bits[:-1].sum(), bits[1:].sum()])
            assert_equal(stats.kstat(rows, 2, axis=1), ones*(4-ones)/12)
        for f, orders in [(stats.kstat, (1, 2, 3, 4)), (stats.kstatvar, (1, 2))]:
            for j in orders:
                ref = f(x.copy(), j, axis=1)
                for view in (x, x[:, ::-1]):
                    assert_equal(f(view, j, axis=1), ref)
                    assert_equal(f(view[::-1], j, axis=1), ref[::-1])

    @skip_xp_backends(np_only=True, reason="binary64 batch midpoint decisions")
    @pytest.mark.parametrize("size", [2, 10, 128, 1022, 1024, 4104])
    def test_mean_fields(self, size, xp):
        x = np.ones((129, size))
        u = np.spacing(1.)
        x[:, :size//2] += u
        x[-1, -1] += u
        expected = np.ones(len(x))
        expected[-1] += u
        for data, axis in [(x, -1), (x.T.copy(), 0)]:
            data.flags.writeable = False
            assert_equal(stats.kstat(data, 1, axis=axis), expected)
            assert_equal(stats.kstat(-data, 1, axis=axis), -expected)
            assert_equal(stats.kstat(data, 1, axis=axis, keepdims=True),
                         np.expand_dims(expected, axis))

    @skip_xp_backends(np_only=True, reason="NumPy batch admission and NaN policy")
    def test_mean_exceptions(self, xp):
        x = np.ones(32779)
        for k in range(32768, len(x)):
            x[k] = 2.**60
            assert_equal(stats.kstat(x, 1), (2**60 + len(x)-1) / len(x))
            x[k] = 1.
        x = np.ones((129, 10))
        x[-1, -1] = np.nan
        out = stats.kstat(x, 1, axis=1)
        assert_equal(out[:-1], np.ones(128))
        assert np.isnan(out[-1])
        assert_equal(stats.kstat(x, 1, axis=1, nan_policy='omit'), np.ones(129))
        with pytest.raises(ValueError, match='nan'):
            stats.kstat(x, 1, axis=1, nan_policy='raise')

    @skip_xp_backends(np_only=True, reason="joint integer numerator")
    @pytest.mark.parametrize("length", [129, 511, 512, 513, 1025, 4097, 8192, 8193])
    def test_power_sum_boundaries(self, length, xp):
        # Cross changes in field width and denominator precision. Use an
        # asymmetric row so that reflection exchanges signs at order three.
        x = ((np.arange(length) * 37 % 53) ** 2 - 500).astype(np.float64)
        x[-1] += 2.**-36
        ref = _exact_kstat_ref(x)
        for sign in (-1, 1):
            row = sign*x
            assert_equal(stats.kstat(row, 3), float(sign*ref[2]))
            assert_equal(stats.kstat(row, 4), float(ref[3]))
            assert_equal(stats.kstatvar(row, 2), float(ref[5]))

    @skip_xp_backends(np_only=True, reason="binary64 exponent guard")
    def test_mean_repeated_exceptions(self, xp):
        # Every SIMD lane, a complete tile, and the scalar remainder.
        # The two exceptional words coincide, so XOR alone misses them.
        n = 8207
        for i in [*range(8), *range(8192, 8207)]:
            x = np.ones(n)
            j = 4072 + i % 8
            for value in [2.**60, -2.**60, 2.**-80]:
                x[i] = x[j] = value
                expected = (n-2 + 2*Fraction(value)) / n
                assert_equal(stats.kstat(x, 1), float(expected))
            x[i] = x[j] = np.nan
            x[16:18] = [np.inf, -np.inf]
            with np.errstate(invalid='raise'):
                assert np.isnan(stats.kstat(x, n=1, axis=-1))
            with pytest.raises(ValueError, match='nan'):
                stats.kstat(x, 1, nan_policy='raise')

    @skip_xp_backends(np_only=True, reason="binary64 mapped storage")
    def test_mean_mapped_changes_at_midpoint(self, xp, tmp_path):
        n = 8192
        path = tmp_path / 'observations'
        data = np.memmap(path, dtype=np.float64, mode='w+', shape=(n,))
        data[:] = 1.
        data[0] += 2.**-40  # mean exactly halfway between 1 and its successor
        data.flush()
        mapped = np.memmap(path, dtype=np.float64, mode='r', shape=(n,))
        view = np.asarray(mapped)
        assert np.shares_memory(mapped, view)
        # The address and endpoints stay fixed. The interior perturbation
        # is representable and changes the side of the rounding boundary.
        for a in [0., 1/32, 1/16, 0.25, 0.5, 0.75, 15/16, 31/32, 1.]:
            data[1] = 1. + a*(1-a)*2.**-48
            data.flush()
            want = np.nextafter(1., 2.) if a*(1-a) > 1/32 else 1.
            for x in (mapped, view, view.copy(), view[::-1]):
                assert_equal(stats.kstat(x, 1), want)
                assert_equal(stats.kstat(data=x, n=1, axis=0), want)

    @skip_xp_backends(np_only=True, reason="mean call validation")
    def test_mean_policy_fallbacks(self, xp):
        x = np.array([1., np.nan, 3.])
        assert_equal(stats.kstat(x, 1, nan_policy='omit'), 2.)
        with pytest.raises(ValueError, match='nan'):
            stats.kstat(x, 1, nan_policy='raise')
        assert_equal(stats.kstat(x, 1, keepdims=True), [np.nan])
        for kwds in [{'n': 1}, {'data': x}]:
            with pytest.raises(TypeError):
                stats.kstat(x, 1, **kwds)
        with pytest.raises(TypeError):
            stats.kstat(np.ones(3), 1, extra=0)
        with pytest.raises(ValueError):
            stats.kstat(x, 1, nan_policy='invalid')
        with pytest.raises(np.exceptions.AxisError):
            stats.kstat(x, 1, axis=1)

    @skip_xp_backends(np_only=True, reason="binary64 midpoint decisions")
    def test_dense_rounding_boundaries(self, xp):
        step = np.spacing(1.)
        x = np.ones((3, 256))
        for row, k in zip(x, (127, 128, 129)):
            row[-k:] += step
        assert_equal(stats.kstat(x, 1, axis=1), [1., 1., 1. + step])
        for row, k in zip(x, (127, 128, 129)):
            v = (k*(256-k) / (256*255)) * step**2
            assert_equal(stats.kstat(row), v)
            assert_equal(stats.kstatvar(row, 1), v/256)

        x = np.ones(256)
        m = 2**27 - 1
        x[-1] += m * 2.**-26
        assert_equal(stats.kstat(x), m**2 / 2**60)
        assert_equal(stats.kstatvar(x, 1), m**2 / 2**68)

    @skip_xp_backends(np_only=True, reason="binary64 field admission")
    def test_dense_tails_and_common_columns(self, xp):
        x = np.tile([1., -1.], 4097)
        tiny = 2.**-200
        x[4095:4097] = [-tiny, 2*tiny]
        for a in (x, x[::-1]):
            assert_equal(stats.kstat(a, 1), tiny/x.size)
            assert_equal(stats.kstat(a, 2), (x.size-2)/(x.size-1))
        x.fill(-1.)
        for last in (-1., -1.-2.**-52, -0., tiny):
            x[-1] = last
            gap = 1. + last
            assert_equal(stats.kstat(x, 2), gap**2 / x.size)
            assert_equal(stats.kstatvar(x, 1), gap**2 / x.size**2)

    @skip_xp_backends(np_only=True, reason="NumPy errstate and NaN policy")
    def test_late_exponent_and_nan(self, xp):
        x = np.tile([1., -1.], 128)
        x[-1] = -2.**-90
        x[-2] = 2.**-89
        for a in (x, x[::-1]):
            assert_equal(stats.kstat(a, 1), 2.**-98)
            assert_equal(stats.kstat(a, 2), 254/255)
        x[-3:] = [np.inf, -np.inf, np.nan]
        with np.errstate(invalid='raise'):
            for order in (1, 2, 3, 4):
                assert np.isnan(stats.kstat(x, order))
            assert np.isnan(stats.kstatvar(x, 1))
            assert np.isnan(stats.kstatvar(x, 2))
        with pytest.raises(ValueError, match="1<=n<=4"):
            stats.kstat(np.arange(8.), 5)
        with pytest.raises(ValueError, match="nan"):
            stats.kstat(x, 1, nan_policy='raise')
        x[-3:] = [np.nan, 1., -1.]
        assert_equal(stats.kstat(x, 1, nan_policy='omit'), 1/255)
        for size, tail in [(257, [np.nan, np.inf, -np.inf, 2.]),
                           (4099, [np.inf, -np.inf, np.nan, 2.])]:
            a = np.ones(size)
            a[-4:] = tail
            with np.errstate(invalid='raise'):
                for f in (stats.kstat, stats.kstatvar):
                    for j in (1, 2):
                        assert np.isnan(f(a, j))

    @skip_xp_backends(np_only=True, reason="integer carry detection")
    @pytest.mark.parametrize("dtype, base", [(np.int64, -2**31),
                                             (np.uint64, 0)])
    def test_integer_range_guard(self, dtype, base, xp):
        x = np.full(257, base, dtype=dtype)
        for gap in (1, 2**32 - 1, 2**32):
            x[-1] = base + gap
            diff = int(x[-1]) - base
            assert_equal(stats.kstat(x), diff**2 / 257)
            assert_equal(stats.kstatvar(x, 1), diff**2 / 257**2)

    @skip_xp_backends(np_only=True, reason="NumPy errstate and NaN policy")
    def test_infinite_mean_after_finite_overflow(self, xp):
        from itertools import permutations

        m = np.finfo(float).max
        for tail in ([], [0.]):
            rows = np.array(list(permutations([m, m, -m, -np.inf] + tail)))
            with np.errstate(over='raise', invalid='raise'):
                assert_equal(stats.kstat(rows, 1, axis=1), -np.inf)
        x = np.array([[m, m, -np.inf, 0.], [-m, -m, np.inf, 0.]])
        with np.errstate(over='raise', invalid='raise'):
            for a in (x, x[:, ::-1]):
                assert_equal(stats.kstat(a, 1, axis=1), [-np.inf, np.inf])
                assert_equal(stats.kstat(a[0], 1), -np.inf)
            x[:, -1] = np.nan
            assert np.isnan(stats.kstat(x, 1, axis=1)).all()

    @skip_xp_backends(np_only=True, reason="NumPy batch length boundary")
    def test_integer_column_length_boundary(self, xp):
        x = np.full((2**21, 4), 7, dtype=np.int64)
        assert_equal(stats.kstat(x[:-1], 1, axis=0), [7.]*4)
        x[-1, -1] += 1
        assert_equal(stats.kstat(x, 1, axis=0), [7.]*3 + [7. + 2.**-21])

    @skip_xp_backends(np_only=True, reason="binary64 field collisions")
    def test_small_input_decides_third_sign(self, xp):
        n = 259
        x = np.zeros((3, n))
        x[:, :2] = [1., -1.]
        x[:, -1] = [-2.**-100, 0., 2.**-100]
        numerator = 6*n*2**200 - (n-1)*(n-2)
        expected = numerator / (n*(n-1)*(n-2)*2**300)
        assert_equal(stats.kstat(x, 3, axis=1), [expected, 0., -expected])

    @skip_xp_backends(np_only=True, reason="NumPy tile boundary")
    def test_high_order_tile_boundary(self, xp):
        n = 2**20 + 1
        x = np.zeros(n)
        x[0], x[-1] = 1., 2.
        expected = 9*(n-3)/(n*(n-1))
        assert_equal(stats.kstat(x, 3), expected)
        assert_equal(stats.kstat(-x, 3), -expected)

    @skip_xp_backends(np_only=True, reason="NumPy integer and fraction words")
    def test_translation_at_carry(self, xp):
        n = 259
        for dtype, base in [(np.int64, -2**60), (np.uint64, 2**63)]:
            for gap in (2**32-1, 2**32):
                x = np.full(n, base - 1, dtype=dtype)
                x[-1] = base - 1 + gap
                for order in (3, 4):
                    assert_equal(stats.kstat(x, order), gap**order/n)
        x = np.full(n, -2.**230)
        x[-1] -= np.spacing(-x[-1])
        assert_equal(stats.kstat(x, 3), -(2**178)**3/n)

    @skip_xp_backends(np_only=True, reason="binary64 rounding against fractions")
    def test_centered_reference(self, xp):
        def reference(row):
            _, _, k3, k4, _, v2 = _exact_kstat_ref(row)
            return [float(k3), float(k4), float(v2)]

        rng = np.random.default_rng(13726)
        n = 259
        x = np.column_stack((np.linspace(-2, 3, n), rng.normal(size=n),
                             2.**40 + rng.random(n), np.zeros(n), rng.normal(size=n)))
        x[-3:, -1] = [2.**-450, -2.**-100, 2.**-92]
        x[-1, -1] = 1.
        for data in (x, rng.integers(-2**30, 2**30, x.shape, dtype=np.int64),
                     2**54 + np.arange(x.size, dtype=np.int64).reshape(x.shape)):
            expected = np.array([reference(row) for row in data.T]).T
            for a in (data, data[::-1], data.T.copy().T):
                actual = [stats.kstat(a, 3, axis=0), stats.kstat(a, 4, axis=0),
                          stats.kstatvar(a, 2, axis=0)]
                assert_equal(actual, expected)

    @skip_xp_backends(np_only=True, reason="few-level exact support shortcut")
    def test_few_levels(self, xp):
        base = np.tile([3., 0.], 129)
        rows = [base.copy()]
        for vals in ([2.], [2., 5.], [2., 5., 7.]):
            r = base.copy()
            r[-len(vals):] = vals
            rows.append(r)
        rows.append(np.array([-2.**200, -2.**-200, 0., 2.**200] * 40))
        rows.append(np.array([0, 1, 2, 4] * 40, dtype=np.int64) + 2**60)
        for x in rows:
            ref = [float(v) for v in _exact_kstat_ref(x)]
            for a in (x, x[::-1].copy()):
                got = [stats.kstat(a, 1), stats.kstat(a, 2),
                       stats.kstat(a, 3), stats.kstat(a, 4),
                       stats.kstatvar(a, 1), stats.kstatvar(a, 2)]
                assert_equal(got, ref)
        bad = base.copy()
        bad[-1] = np.nan
        for j in (1, 2, 3, 4):
            assert np.isnan(stats.kstat(bad, j))
        assert np.isnan(stats.kstatvar(bad, 2))

    @skip_xp_backends(np_only=True, reason="binary64 rounding against fractions")
    def test_monotone_and_zero_padded_fields(self, xp):
        rng = np.random.default_rng(27046)
        samples = [
            np.linspace(0., 100., 513),
            np.concatenate([np.zeros(200), rng.standard_normal(313)]),
            np.ldexp(rng.standard_normal(513), rng.integers(-160, 161, 513)),
            np.full(257, -0.),
        ]
        for x in samples:
            q1, q2, _, _, _, _ = _exact_kstat_ref(x)
            k1_ref, k2_ref = float(q1), float(q2)
            for a in (x, x[::-1].copy()):
                k1 = stats.kstat(a, 1)
                assert_equal(k1, k1_ref)
                assert not (k1 == 0. and np.signbit(k1))
                assert_equal(stats.kstat(a, 2), k2_ref)
        mat = np.linspace(0., 100., 2560).reshape(20, 128)
        mat[0, 0] = -0.
        mat[1, :] = -0.
        for axis in (0, -1):
            out = stats.kstat(mat, 1, axis=axis)
            slices = mat if axis == -1 else mat.T
            refs = np.array([float(_exact_kstat_ref(r)[0]) for r in slices])
            assert_equal(out, refs)
            assert not np.any(np.signbit(out[refs == 0.]))

    @skip_xp_backends(np_only=True, reason="binary64 rounding against fractions")
    def test_sterbenz_shifted_offset_clusters(self, xp):
        rng = np.random.default_rng(27046)
        sym = np.concatenate([-np.arange(1, 257, dtype=float), [0.],
                              np.arange(1, 257, dtype=float)])
        clusters = [
            1e6 + np.linspace(0., 100., 513),
            -1e6 - np.linspace(0., 100., 513),
            1e9 + 100.*rng.standard_normal(513),
            -1e9 + 100.*rng.standard_normal(513),
            1e6 + sym,
        ]
        for x in clusters:
            _, k2, k3, k4, _, v2 = _exact_kstat_ref(x)
            ref = [float(k2), float(k3), float(k4), float(v2)]
            for a in (x, x[::-1].copy()):
                got = [stats.kstat(a, 2), stats.kstat(a, 3),
                       stats.kstat(a, 4), stats.kstatvar(a, 2)]
                assert_equal(got, ref)
        for bad in (np.nan, np.inf, -np.inf):
            a = 1e6 + np.linspace(0., 100., 513)
            a[257] = bad
            with np.errstate(invalid='ignore'):
                for order in (2, 3, 4):
                    assert np.isnan(stats.kstat(a, order))
                assert np.isnan(stats.kstatvar(a, 2))

    @skip_xp_backends(np_only=True, reason="overlapping NumPy strides")
    def test_windows_round_at_endpoints(self, xp):
        # One minimum subnormal per period. The first rounded answer
        # remains valid even across the former 4096-window boundary.
        x = np.zeros(4140)
        x[::8] = np.finfo(np.float64).smallest_subnormal
        rows = np.lib.stride_tricks.sliding_window_view(x, 8)
        assert_equal(stats.kstat(rows, 1, axis=1), np.zeros(len(rows)))
        # Exact zero and overflow coexist in a single finite run.
        x[:] = 0.
        x[2] = x[4096] = np.finfo(np.float64).max
        v = stats.kstat(rows, 2, axis=1)
        want = np.zeros(len(rows))
        want[:3] = want[4089:4097] = np.inf
        assert_equal(v, want)
        assert_equal(stats.kstat(rows[::-1, ::-1], 2, axis=1), want[::-1])

    @skip_xp_backends(np_only=True, reason="native rolling variance")
    def test_balanced_overlap(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        for n, seq in [
                (5, [0, 4096, 8192, 20480, 36864, 34816, 46080, 60928,
                     68864, 68480, 87360, 87361, 98, -1]),
                (8, [0, 117649, 235298, 588245, 1058841, 1176490, 1647086,
                     2352980, 2050454, 2485035, 3010168, 3349199, 3532991,
                     4088628, 4088629, -3, 7]),
                # Equal endpoints interrupt unequal balanced exchanges.
                (5, [0, 1, 2, 3, 6, 6, 1, 6, 3, 2, -21, 4, 8])]:
            for dtype in (np.float64, np.int64):
                for sign in (1, -1):
                    x = sign*np.asarray(seq, dtype=dtype)
                    rows = windows(x, n)
                    refs = [_exact_kstat_ref(row) for row in rows]
                    for f, k, j in [(stats.kstat, 2, 1), (stats.kstatvar, 1, 4)]:
                        want = np.array([float(row[j]) for row in refs])
                        assert_equal(f(rows, k, axis=1), want)
                        assert_equal(f(rows[::-1, ::-1], k, axis=1), want[::-1])

        # Equal sums, exchanges and first two rounded variances. A change
        # inside the overlap reaches the last bit only on departure.
        for t in (0., 2.**-51):
            x = np.array([0., 1., 2+t, 3-t, 6., 6., 4.])
            rows = windows(x, 5)
            last = np.nextafter(3.2, 0.) if t else 3.2
            want = np.array([5.3, 5.3, last])
            assert_equal(stats.kstat(rows, 2, axis=1).view('u8'), want.view('u8'))
            assert_equal(stats.kstat(rows[::-1, ::-1], 2, axis=1).view('u8'),
                         want[::-1].view('u8'))

    @skip_xp_backends(np_only=True, reason="disjoint overlaps")
    def test_disjoint_overlaps(self, xp):
        rng = np.random.default_rng(304)
        for n in (5, 8, 31, 64, 128):
            for step in {n//2, (n+1)//2, n-1}:
                x = rng.standard_normal(n+5*step)
                # Reusing an answer moves which suffix the next row shares.
                x[n:n+step] = x[:step]
                x[n+2*step] = 0.
                x.flags.writeable = False
                rows = np.lib.stride_tricks.sliding_window_view(x, n)[::step]
                refs = [_exact_kstat_ref(row) for row in rows]
                for f, k, j in [(stats.kstat, k, k-1) for k in range(1, 5)] + [
                        (stats.kstatvar, 1, 4), (stats.kstatvar, 2, 5)]:
                    want = np.array([float(row[j]) for row in refs])
                    for s in (1, -1):
                        got = f(rows[::s, ::s], k, axis=1)
                        assert_equal(got.view('u8'), want[::s].view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 underflow")
    def test_small_variance_extent(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        h = 2.**-538
        a = np.array([.5, -.75, 0., .125, -.5, .75, -.25, .25])*h
        x = np.r_[a, np.nan, -2*h, 2*h, -2*h, 2*h, -2*h, 2*h]
        rows = windows(x, 5)
        for f, k, j in [(stats.kstat, 2, 1), (stats.kstatvar, 1, 4)]:
            want = np.array([float(_exact_kstat_ref(row)[j])
                             if np.isfinite(row).all() else np.nan for row in rows])
            got = f(rows, k, axis=1)
            assert_equal(got, want)
            assert_equal(got[:4].view('u8'), np.zeros(4, dtype='u8'))
        edge = np.nextafter(h, np.inf)
        assert_equal(stats.kstat(windows(np.array([-h, h, -edge]), 2), 2, axis=1),
                     [0., np.finfo(float).smallest_subnormal])

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_irregular_four(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        x = np.array([0., 19683, 39366, 98415, 104976, 142155, 190998,
                      193671, 246240, 278451, 287910, 348063, 363376, 363377])
        # The first nine replacements balance through the three shared
        # observations. The last does not. Moving an interior value also
        # breaks the balance while keeping both endpoints fixed.
        assert_equal(stats.kstat(windows(x, 4), 2, axis=1),
                     [1807962282.]*10 + [15477775220/12])
        x[5] += 1
        for step in (1, 2, 3):
            a = windows(x, 4)[::step]
            refs = [_exact_kstat_ref(row) for row in a]
            for f, k, col in [(stats.kstat, 2, 1), (stats.kstat, 3, 2),
                              (stats.kstat, 4, 3), (stats.kstatvar, 1, 4),
                              (stats.kstatvar, 2, 5)]:
                want = np.array([float(row[col]) for row in refs])
                for r in (a, a.copy(), a[:, ::-1]):
                    assert_equal(f(r, k, axis=1).view('u8'), want.view('u8'))
                assert_equal(f(a[::-1], k, axis=1), want[::-1])

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_window_shared_displacement(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        # Only the last displacement breaks the translation.
        x = np.arange(10.)
        x[-1] = 10.
        assert_equal(stats.kstat(windows(x, 8), 2, axis=1), [6., 6., 57/8])
        # The same word difference can mean another displacement
        # after an exponent change. Also try descending and alternating
        # runs, a single changed occurrence, and a change through zero.
        for x in (np.arange(-9., 13.), np.arange(18., -2., -1.),
                  np.arange(1., 4., .125), np.resize([1., 1.75], 20),
                  np.array([1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4.])):
            x[-1] = np.nextafter(x[-1], np.inf)
            for n, step in ((4, 1), (5, 2), (8, 1)):
                rows = windows(x, n)[::step]
                refs = [_exact_kstat_ref(row) for row in rows]
                for f, k, col in ((stats.kstat, 2, 1), (stats.kstatvar, 1, 4),
                                  (stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                    want = np.array([float(r[col]) for r in refs])
                    for a, ref in ((rows, want), (rows[::-1, ::-1], want[::-1])):
                        assert_equal(f(a, k, axis=1).view('u8'), ref.view('u8'))

        # The same certificate covers longer fourth-order windows. Its
        # last contact must be recomputed, even after signed underflow.
        for n in (5, 16, 128):
            for scale in (1., 2.**-268, 2.**-300):
                for alternating in (False, True):
                    x = np.arange(n + 5, dtype=float)
                    if alternating:
                        x %= 2
                    x *= scale
                    x[-1] += 3*scale
                    rows = windows(x, n)
                    refs = [_exact_kstat_ref(row) for row in rows]
                    for f, k, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                        want = np.array([float(r[col]) for r in refs])
                        for a, ref in ((rows, want),
                                       (rows[::-1, ::-1], want[::-1])):
                            assert_equal(f(a, k, axis=1).view('u8'), ref.view('u8'))

        # Adjacent exponent fields straddle the direct signed-zero gate.
        # In the upper field, returning the lower field's -0 is wrong.
        for exponent in (-271, -270):
            a = np.ldexp(1.875, exponent)
            rows = windows(np.resize([-a, a], 9), 4)
            refs = [_exact_kstat_ref(row) for row in rows]
            for f, k, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                want = np.array([float(r[col]) for r in refs])
                assert_equal(f(rows, k, axis=1).view('u8'), want.view('u8'))

        # A later displacement run need not start at a requested window.
        # Keep every crossing row for all phases of the requested stride.
        for n, step in ((5, 3), (16, 7), (128, 127)):
            for phase in (0, 1, step-1):
                x = np.r_[np.resize([1., 1.5, 1.25], n+phase),
                          1.125+np.arange(3*n+5)*2.**-20,
                          1.75-np.arange(2*n+7)*2.**-19]
                rows = windows(x, n)[::step]
                refs = [_exact_kstat_ref(row) for row in rows]
                for f, k, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                    want = np.array([float(r[col]) for r in refs])
                    for data, ref in ((rows, want),
                                      (rows[::-1, ::-1], want[::-1])):
                        assert_equal(f(data, k, axis=1).view('u8'), ref.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_long_window_shared_displacement(self, xp):
        from fractions import Fraction
        from numpy.lib.stride_tricks import sliding_window_view as windows

        # Reuse belongs to the relation, including across the former fixed-
        # accumulator boundary. A changed source word ends that reuse.
        for n in (129, 257, 1025):
            for scale in (1., 2.**-268, 2.**-300):
                for alternating in (False, True):
                    x = np.arange(n+4, dtype=float)
                    if alternating:
                        x %= 2
                    x *= scale
                    x[-1] += 3*scale
                    rows = windows(x, n)
                    refs = [_exact_kstat_ref(row) for row in rows]
                    for f, order, col in ((stats.kstat, 4, 3),
                                          (stats.kstatvar, 2, 5)):
                        want = np.array([float(r[col]) for r in refs])
                        for data, ref in ((rows, want),
                                          (rows[::-1, ::-1], want[::-1])):
                            assert_equal(f(data, order, axis=1).view('u8'),
                                         ref.view('u8'))

        # Its coefficient exceeds a machine word. The exact relation must
        # not inherit the short accumulator's coefficient bounds.
        n = 65537
        gap = Fraction(1, 2**20)
        rows = windows(1.+np.arange(n+2)*float(gap), n)
        refs = (-n*n*(n+1)**2*gap**4/120,
                n*(n+1)*(2*n+3)*gap**4/360)
        for (f, order), ref in zip(((stats.kstat, 4), (stats.kstatvar, 2)), refs):
            want = np.full(len(rows), float(ref))
            assert_equal(f(rows, order, axis=1).view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_long_window_displacement_contact(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        # The attained endpoint is generally between requested row ends.
        # Retain the same relation through multiple irregular departures,
        # including after every member of the original run has left.
        rng = np.random.default_rng(7163)
        for n, step in ((129, 1), (130, 3), (257, 17)):
            for relation in (0, 1, 2):
                length = n+2*step+1
                prefix = np.arange(length, dtype=float)
                if relation == 0:
                    prefix[:] = 1.
                elif relation == 1:
                    prefix = 2.-prefix*2.**-14
                else:
                    prefix = np.resize([-1.25, .375], length)
                tail = rng.integers(-47, 48, size=2*n+step)*2.**-11
                tail[1:4] = [-0., 0., np.finfo(float).smallest_subnormal]
                for scale in (1., 2.**-277):
                    x = np.r_[prefix*scale, tail*scale]
                    rows = windows(x, n)[::step]
                    crossing = (length-n)//step+1
                    choices = sorted(set((0, crossing-1, crossing,
                                          crossing+1, length//step+1,
                                          len(rows)-1)))
                    refs = [_exact_kstat_ref(rows[j]) for j in choices]
                    for f, order, col in ((stats.kstat, 4, 3),
                                          (stats.kstatvar, 2, 5)):
                        want = np.array([float(r[col]) for r in refs])
                        actual = f(rows, order, axis=1)
                        assert_equal(actual[choices].view('u8'), want.view('u8'))
                        backward = f(rows[::-1, ::-1], order, axis=1)
                        assert_equal(backward[::-1].view('u8'), actual.view('u8'))
                        # Batching must preserve answers, even though its
                        # second call no longer has the preceding certificate.
                        split = crossing+1
                        separate = np.r_[f(rows[:split], order, axis=1),
                                         f(rows[split:], order, axis=1)]
                        assert_equal(separate.view('u8'), actual.view('u8'))

        # Equal rounded zeros do not determine the next contact. Keep the
        # translated interiors distinct when the SAME new values arrive.
        n = 129
        prefix = (1.+np.arange(n+3)*2.**-14)*2.**-275
        suffix = np.r_[2.**-260, -2.**-259, np.zeros(n+3)]
        scenes = [windows(np.r_[prefix+shift, suffix], n)
                  for shift in (0., 2.**-275)]
        choices = [0, 3, 4, 5, n+4, len(scenes[0])-1]
        for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            answers = [f(rows, order, axis=1) for rows in scenes]
            assert_equal(answers[0][:4].view('u8'), answers[1][:4].view('u8'))
            assert np.any(answers[0][4:6].view('u8') != answers[1][4:6].view('u8'))
            for rows, actual in zip(scenes, answers):
                want = np.array([float(_exact_kstat_ref(rows[j])[col]) for j in choices])
                assert_equal(actual[choices].view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_long_window_shared_incidence(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        rng = np.random.default_rng(2917)
        for n, step in ((129, 1), (130, 3), (257, 79), (1025, 7)):
            # No progression or alternation supplies these overlapping rows.
            # Follow the same source through a finer bit, its departure,
            # zero replacements, and a later nonzero observation.
            x = rng.integers(-127, 128, size=3*n+2*step)*2.**-11
            x[n+step] = np.finfo(float).smallest_subnormal
            x[2*n+step:2*n+step+2] = [-0., 0.]
            rows = windows(x, n)[::step]
            choices = sorted({0, 1, n//step, n//step+1, len(rows)-2, len(rows)-1})
            refs = [_exact_kstat_ref(rows[j]) for j in choices]
            for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                answer = f(rows, order, axis=1)
                want = np.array([float(r[col]) for r in refs])
                assert_equal(answer[choices].view('u8'), want.view('u8'))
                assert_equal(f(rows[::-1, ::-1], order, axis=1)[::-1].view('u8'),
                             answer.view('u8'))
                cut = len(rows)//2
                separately = np.r_[f(rows[:cut], order, axis=1),
                                    f(rows[cut:], order, axis=1)]
                assert_equal(separately.view('u8'), answer.view('u8'))

        # Equal output and equal complete moment values do not identify
        # the next outgoing occurrence. Keep the original incidence.
        n = 129
        x = rng.permutation(np.arange(n+2, dtype=float))
        y = x.copy()
        y[[0, 1]] = y[[1, 0]]
        for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            a, b = [f(windows(z, n), order, axis=1) for z in (x, y)]
            assert_equal(a[0].view('u8'), b[0].view('u8'))
            assert a[1].view('u8') != b[1].view('u8')
            for z, actual in ((x, a), (y, b)):
                want = np.array([float(_exact_kstat_ref(row)[col])
                                 for row in windows(z, n)])
                assert_equal(actual.view('u8'), want.view('u8'))

        # The exact translated reducer has already chosen its reference.
        # Retain that very reference, including negative-field orientation,
        # when its rounded zero is followed by a larger common arrival.
        n = 1025
        for sign in (-1., 1.):
            x = sign*(1.+rng.integers(0, 2**20, n+7)*2.**-52)*2.**-260
            x[-3:] = [2.**-250, -2.**-249, 0.]
            rows = windows(x, n)
            actual = stats.kstatvar(rows, 2, axis=1)
            want = np.array([float(_exact_kstat_ref(row)[5]) for row in rows])
            assert_equal(actual.view('u8'), want.view('u8'))

        n = 129

        # A repeated irregular window has an already available answer,
        # including its zero sign. Changed addresses still determine the
        # later contact; copying the old answer cannot replace that state.
        period = rng.integers(-7, 8, n).astype(float)
        period[5:7] = [0., -0.]
        for scale in (1., 2.**-277):
            x = np.r_[period, period, period[:3]]*scale
            x[-2:] = [2.**-260, -2.**-259] if scale != 1 else [19., -23.]
            rows = windows(x, n)
            for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                actual = f(rows, order, axis=1)
                assert_equal(actual[:n+2].view('u8'),
                             np.full(n+2, actual[0]).view('u8'))
                for j in (0, n+1, n+2, n+3):
                    want = np.float64(float(_exact_kstat_ref(rows[j])[col]))
                    assert_equal(actual[j].view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    @pytest.mark.parametrize('inner', (62, 100))
    def test_long_window_irregular_interior_and_next_contact(self, xp, inner):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        n, step, transitions = 129, 128, 7
        rng = np.random.default_rng(6115)
        source = np.empty(n + transitions*step)
        source[:n] = 1. + rng.permutation(n)*2.**-20
        source[0] = 0.
        for j in range(transitions):
            incoming = source[j*step:j*step+step].copy()
            incoming[[inner, inner+1, inner+2, inner+3]] = incoming[
                [inner+1, inner, inner+3, inner+2]]
            incoming.view('u8')[incoming == 0.] ^= np.uint64(1 << 63)
            source[n+j*step:n+(j+1)*step] = incoming
        source[-1] += 0.125
        words = source.view('u8').copy()
        rows = windows(source, n)[::step]
        for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            want = np.array([float(_exact_kstat_ref(row)[col]) for row in rows])
            assert np.all(want[:-1] == want[0]) and want[-1] != want[-2]
            for view, expected in ((rows, want), (rows[::-1, ::-1], want[::-1])):
                actual = fn(view, order, axis=1)
                assert_equal(actual.view('u8'), expected.view('u8'))
        assert_equal(source.view('u8'), words)

        # The same opening contributions leave distinct incidence. The same
        # arrival then contacts a different departure in the two scenes.
        tail = 3. + np.arange(n-2)*2.**-10
        scenes = (np.r_[0., 2., tail, 1.], np.r_[2., -0., tail, 1.])
        assert scenes[0].view('u8')[0] != scenes[1].view('u8')[1]
        for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            results = []
            for scene in scenes:
                row = windows(scene, n)
                want = np.array([float(_exact_kstat_ref(x)[col]) for x in row])
                got = fn(row, order, axis=1)
                assert_equal(got.view('u8'), want.view('u8'))
                results.append(got)
            assert results[0][0].view('u8') == results[1][0].view('u8')
            assert results[0][1].view('u8') != results[1][1].view('u8')

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    def test_long_window_cross_end_return_changes_direction(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        n, step = 129, 128
        rng = np.random.default_rng(453)
        source = np.empty(n + 2*step)
        source[:n] = 1. + rng.permutation(n)*2.**-20
        source[0] = 0.
        for j in range(2):
            leaving = source[j*step:j*step+step]
            incoming = np.r_[leaving[40:], leaving[:40][::-1]]
            incoming.view('u8')[incoming == 0.] ^= np.uint64(1 << 63)
            source[n+j*step:n+(j+1)*step] = incoming
        source[-1] += 0.125
        original = source.view('u8').copy()
        rows = windows(source, n)[::step]
        for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            want = np.array([float(_exact_kstat_ref(row)[col]) for row in rows])
            assert want[0] == want[1] and want[1] != want[2]
            for view, expected in ((rows, want), (rows[::-1, ::-1], want[::-1])):
                actual = fn(view, order, axis=1)
                assert_equal(actual.view('u8'), expected.view('u8'))
        assert_equal(source.view('u8'), original)

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    def test_long_window_zero_encodings_and_next_contact(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        n, step, transitions = 129, 128, 31
        rng = np.random.default_rng(1653)
        source = np.empty(n + transitions*step)
        source[:n] = 1.+rng.permutation(n)*2.**-20
        source[0] = 0.
        for j in range(transitions):
            incoming = source[j*step:j*step+step][::-1].copy()
            incoming.view('u8')[incoming == 0.] ^= np.uint64(1 << 63)
            source[n+j*step:n+(j+1)*step] = incoming
        source[-1] += 0.125
        words_before = source.view('u8').copy()
        rows = windows(source, n)[::step]
        assert np.any(np.signbit(rows[1][rows[1] == 0.]))
        for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            want = np.array([float(_exact_kstat_ref(row)[col]) for row in rows])
            assert np.all(want[:-1] == want[0])
            assert want[-1] != want[-2]
            for row_view, expected in ((rows, want), (rows[::-1, ::-1], want[::-1])):
                actual = fn(row_view, order, axis=1)
                assert_equal(actual.view('u8'), expected.view('u8'))
        assert_equal(source.view('u8'), words_before)

        # The common exact answer can itself underflow with a sign. Changing
        # source zero encodings must not overwrite that rounded output, and a
        # later nonzero arrival must still use the new source address.
        source[:n] = rng.permutation(np.arange(-64, 65))*2.**-280
        zero = np.flatnonzero(source[:n] == 0.)[0]
        source[0], source[zero] = source[zero], source[0]
        for j in range(transitions):
            incoming = source[j*step:j*step+step][::-1].copy()
            incoming.view('u8')[incoming == 0.] ^= np.uint64(1 << 63)
            source[n+j*step:n+(j+1)*step] = incoming
        source[-1] = 1.
        words_before = source.view('u8').copy()
        rows = windows(source, n)[::step]
        for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            want = np.array([float(_exact_kstat_ref(row)[col]) for row in rows])
            if order == 4:
                assert want[0] == 0. and np.signbit(want[0])
            assert want[-1] != want[-2]
            for row_view, expected in ((rows, want), (rows[::-1, ::-1], want[::-1])):
                actual = fn(row_view, order, axis=1)
                assert_equal(actual.view('u8'), expected.view('u8'))
        assert_equal(source.view('u8'), words_before)

        # A nonfinite occurrence is not a zero representative and affects
        # exactly the requested memberships containing it.
        for nonfinite in (np.nan, np.inf, -np.inf):
            altered = source.copy()
            altered[n+9*step+17] = nonfinite
            rows = windows(altered, n)[::step]
            affected = np.any(~np.isfinite(rows), axis=1)
            for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                with warnings.catch_warnings(), np.errstate(all='ignore'):
                    warnings.simplefilter('ignore', RuntimeWarning)
                    actual = fn(rows, order, axis=1)
                assert_equal(np.isnan(actual), affected)
                indices = np.flatnonzero(~affected)
                want = np.array([float(_exact_kstat_ref(rows[i])[col]) for i in indices])
                assert_equal(actual[indices].view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_long_window_retained_reference_certificate(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        rng = np.random.default_rng(83176)
        for n, step in ((129, 1), (257, 3), (1025, 7)):
            for sign, scale in ((1., 1.), (-1., 1.), (1., 2.**-260)):
                x = sign*(1.+rng.integers(0, 2**20, n+32*step)*2.**-52)*scale
                opening = n+3*step
                x[:opening] = sign*(1.+np.arange(opening)*2.**-52)*scale
                # The actual endpoint is the retained reference. A later
                # arrival extends the lattice; signed zeros
                # and an opposite-sign arrival must keep that same state.
                x[-4*step] = np.finfo(float).smallest_subnormal
                x[-3*step:-3*step+2] = [-0., 0.]
                x[-step] = -sign*2.**-249 if scale != 1 else -3.
                rows = windows(x, n)[::step]
                choices = [0, 3, 4, 5, 28, 29, 30, 31, 32]
                refs = [_exact_kstat_ref(rows[j]) for j in choices]
                for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                    actual = f(rows, order, axis=1)
                    want = np.array([float(ref[col]) for ref in refs])
                    if scale != 1:
                        assert actual[0] == 0
                        assert np.signbit(actual[0]) == (order == 4)
                    # Fraction's zero has no sign. Nonzero results are
                    # independently checked; zero signs must survive both
                    # re-entry and reversal of these same memberships.
                    assert_equal(actual[choices], want)
                    split = np.r_[f(rows[:5], order, axis=1),
                                  f(rows[5:], order, axis=1)]
                    assert_equal(split.view('u8'), actual.view('u8'))
                    assert_equal(f(rows[::-1, ::-1], order, axis=1)[::-1].view('u8'),
                                 actual.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_long_window_fine_contact_keeps_original_lattice(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        rng = np.random.default_rng(3678)
        for n, step in ((129, 1), (257, 3)):
            for sign in (1., -1.):
                for exponent in (-260, 0, 100):
                    for tiny_sign in (1., -1.):
                        length = n+12*step
                        x = sign*np.ldexp(
                            1.+rng.integers(0, 2**18, length)*2.**-52, exponent)
                        x[:n+2*step] = sign*np.ldexp(
                            1.+np.arange(n+2*step)*2.**-52, exponent)
                        x[n+3*step] = tiny_sign*np.finfo(float).smallest_subnormal
                        x[n+7*step] = -0.
                        rows = windows(x, n)[::step]
                        for data in (rows, rows[::-1, ::-1]):
                            choices = (0, 3, 4, 7, 12)
                            refs = [_exact_kstat_ref(data[j]) for j in choices]
                            with np.errstate(all='ignore'):
                                for fn, order, col in ((stats.kstat, 4, 3),
                                                       (stats.kstatvar, 2, 5)):
                                    got = fn(data, order, axis=1)[list(choices)]
                                    want = np.array([float(r[col]) for r in refs])
                                    assert_equal(got.view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_window_residual_departure_reentry(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        n = 129
        rng = np.random.default_rng(40317)
        for sign in (1., -1.):
            x = sign*(1.+rng.integers(0, 2**18, 3*n+8)*2.**-52)
            x[:n+3] = sign*(1.+np.arange(n+3)*2.**-52)
            x[n+4] = np.nextafter(0., 1.)
            x[2*n+6] = -np.nextafter(0., 1.)
            x[2*n+7:2*n+9] = [0., -0.]
            rows = windows(x, n)
            # Arrive, persist, depart, next contact, re-enter, and depart.
            choices = sorted({3, 4, 5, n+4, n+5, n+6,
                              n+7, 2*n+6, 2*n+7, len(rows)-1})
            refs = [_exact_kstat_ref(rows[j]) for j in choices]
            for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                actual = f(rows, order, axis=1)
                want = np.array([float(ref[col]) for ref in refs])
                assert_equal(actual[choices].view('u8'), want.view('u8'))
                for cut in (5, n+5, n+7):
                    split = np.r_[f(rows[:cut], order, axis=1),
                                  f(rows[cut:], order, axis=1)]
                    assert_equal(split.view('u8'), actual.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    def test_long_boundary_multiset_return_and_change(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        rng = np.random.default_rng(89234)
        cases = ((129, 5, 1., 1.), (129, 5, -1., 2.**-260),
                 (129, 17, 1., 1.), (257, 3, -1., 1.),
                 (1025, 5, 1., 1.), (16385, 13, -1., 1.))
        for n, step, sign, scale in cases:
            x = np.empty(n+12*step)
            x[:n] = sign*(1.+rng.integers(0, 256, n)*2.**-30)*scale
            # Every departing block is returned in reverse order. Repeats
            # are intentional and are occurrences, not just distinct values.
            for j in range(12):
                x[n+j*step:n+(j+1)*step] = x[j*step:(j+1)*step][::-1]
            x[-1] += sign*scale*2.**-10
            rows = windows(x, n)[::step]
            first, last = _exact_kstat_ref(rows[0]), _exact_kstat_ref(rows[-1])
            for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                with np.errstate(all='ignore'):
                    got = fn(rows, order, axis=1)
                    reverse = fn(rows[::-1, ::-1], order, axis=1)[::-1]
                    split = np.r_[fn(rows[:5], order, axis=1),
                                  fn(rows[5:], order, axis=1)]
                assert_equal(got.view('u8'), reverse.view('u8'))
                assert_equal(got.view('u8'), split.view('u8'))
                want_first, want_last = np.float64(float(first[col])), np.float64(float(last[col]))
                assert_equal(got[:-1].view('u8'), np.full(len(got)-1, want_first).view('u8'))
                assert_equal(got[-1].view('u8'), want_last.view('u8'))
                if scale == 1.:
                    assert got[-1] != got[0]

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    def test_long_boundary_edge_returns_near_disjoint(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        rng = np.random.default_rng(40572)
        for n, step in ((129, 64), (129, 65), (129, 128), (257, 256)):
            x = np.empty(n+7*step)
            x[:n] = 1.+rng.integers(0, 2**20, n)*2.**-30
            # Each new boundary is the same occurrences in reverse; the
            # last contact changes one occurrence after several returns.
            for j in range(7):
                x[n+j*step:n+(j+1)*step] = x[j*step:(j+1)*step][::-1]
            x[-1] += 2.**-10
            rows = windows(x, n)[::step]
            refs = [_exact_kstat_ref(row) for row in rows]
            for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                actual = fn(rows, order, axis=1)
                want = np.array([float(ref[col]) for ref in refs])
                assert_equal(actual.view('u8'), want.view('u8'))
                assert_equal(actual[:-1].view('u8'),
                             np.full(len(actual)-1, want[0]).view('u8'))
                assert actual[-1] != actual[0]
                assert_equal(fn(rows[::-1, ::-1], order, axis=1)[::-1].view('u8'),
                             actual.view('u8'))
                split = np.r_[fn(rows[:3], order, axis=1), fn(rows[3:], order, axis=1)]
                assert_equal(split.view('u8'), actual.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    def test_long_boundary_equal_powers_different_occurrences(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        left = [i for i in range(32) if i.bit_count() % 2 == 0]
        right = [i for i in range(32) if i.bit_count() % 2 == 1]
        assert set(left) != set(right)
        for degree in range(5):
            assert sum(i**degree for i in left) == sum(i**degree for i in right)
        n, step = 129, 16
        x = np.empty(n+2*step)
        x[:n] = 1.+np.arange(n)*2.**-20
        x[:step] = 1.+np.array(left)*2.**-20
        x[n:n+step] = 1.+np.array(right)*2.**-20
        x[n+step:] = x[step:2*step]
        x[-1] += 2.**-10
        rows = windows(x, n)[::step]
        refs = [_exact_kstat_ref(row) for row in rows]
        for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            got = fn(rows, order, axis=1)
            want = np.array([float(ref[col]) for ref in refs])
            assert_equal(got.view('u8'), want.view('u8'))
            assert_equal(got[0].view('u8'), got[1].view('u8'))
            assert got[1] != got[2]
            assert_equal(fn(rows[::-1, ::-1], order, axis=1)[::-1].view('u8'),
                         got.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    def test_long_boundary_returns_reopen_and_reenter(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        rng = np.random.default_rng(123947)
        for n, step in ((129, 5), (1025, 5)):
            x = np.empty(n+24*step)
            x[:n] = 1.+rng.integers(0, 2**18, n)*2.**-30
            x[3:5] = [0., -0.]
            for j in range(24):
                incoming = (x[j*step:(j+1)*step][::-1] if j % 2 == 0 else
                            1.+rng.integers(0, 2**18, step)*2.**-30)
                x[n+j*step:n+(j+1)*step] = incoming
            rows = windows(x, n)[::step]
            choices = (0, 1, 2, 3, 7, 8, 12, 23, 24)
            refs = [_exact_kstat_ref(rows[j]) for j in choices]
            for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                got = fn(rows, order, axis=1)
                want = np.array([float(ref[col]) for ref in refs])
                assert_equal(got[list(choices)].view('u8'), want.view('u8'))
                assert_equal(fn(rows[::-1, ::-1], order, axis=1)[::-1].view('u8'),
                             got.view('u8'))
                split = np.r_[fn(rows[:9], order, axis=1), fn(rows[9:], order, axis=1)]
                assert_equal(split.view('u8'), got.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 overlapping source")
    def test_long_boundary_support_and_sum_are_not_returns(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        n = 129
        cases = ((3, [1., 1., 1.+2.**-10], [1., 1.+2.**-10, 1.+2.**-10]),
                 (2, [1., 1.+2.**-10], [1.+2.**-11, 1.+2.**-11]))
        for step, old, new in cases:
            x = np.empty(n+2*step)
            x[:n] = 1.+np.arange(n)*2.**-20
            x[:step] = old
            x[n:n+step] = new
            x[n+step:] = x[step:2*step]
            x[-1] += 2.**-10
            rows = windows(x, n)[::step]
            refs = [_exact_kstat_ref(row) for row in rows]
            for fn, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                got = fn(rows, order, axis=1)
                want = np.array([float(ref[col]) for ref in refs])
                assert_equal(got.view('u8'), want.view('u8'))
                assert got[0] != got[1]

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_window_one_bit_scene(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        rng = np.random.default_rng(6203)
        for n, step in ((129, 1), (257, 3), (1025, 7), (4097, 13)):
            bits = rng.integers(0, 2, n+5*step+5)
            for sign, scale in ((1., 1.), (-1., 1.), (1., 2.**-277)):
                source = sign*(1.+bits*.25)*scale
                for crossing in (False, True):
                    if crossing:
                        source[n+2*step] = np.finfo(float).smallest_subnormal
                    rows = windows(source, n)[::step]
                    choices = sorted({0, 1, 2, 3, len(rows)-1})
                    refs = [_exact_kstat_ref(rows[j]) for j in choices]
                    for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                        actual = f(rows, order, axis=1)
                        want = np.array([float(r[col]) for r in refs])
                        assert_equal(actual[choices].view('u8'), want.view('u8'))
                        assert_equal(f(rows[::-1, ::-1], order, axis=1)[::-1].view('u8'),
                                     actual.view('u8'))

        # Complementary populations have the same even-order answers.
        # Keep the unfurled population for the SAME outgoing/incoming words.
        n = 129
        scenes = [windows(np.r_[np.ones(n-c), np.full(c+1, 1.25)], n)
                  for c in (30, n-30)]
        for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            answers = [f(rows, order, axis=1) for rows in scenes]
            assert_equal(answers[0][0].view('u8'), answers[1][0].view('u8'))
            assert answers[0][1].view('u8') != answers[1][1].view('u8')
            for rows, actual in zip(scenes, answers):
                want = np.array([float(_exact_kstat_ref(row)[col]) for row in rows])
                assert_equal(actual.view('u8'), want.view('u8'))

        zeros = np.resize([0., -0.], 650)
        for f, order in ((stats.kstat, 4), (stats.kstatvar, 2)):
            actual = f(windows(zeros, 129), order, axis=1)
            assert_equal(actual.view('u8'), np.zeros(len(actual), dtype=np.uint64))

        # A short progression contributes more than its first difference
        # to the following source scan. Those skipped fraction bits still
        # belong to every window containing the attained participants.
        source = np.resize([1., 1.25], 137)
        source[:4] = [1., 1.25, 1.5, 1.75]
        for sign in (1., -1.):
            rows = windows(sign*source, 129)
            refs = [_exact_kstat_ref(row) for row in rows]
            for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                want = np.array([float(r[col]) for r in refs])
                assert_equal(f(rows, order, axis=1).view('u8'), want.view('u8'))

        # A one-bit prefix shorter than the requested membership cannot
        # supply a certificate for its unobserved remainder.
        source = np.r_[1., 1.25, np.finfo(float).smallest_subnormal,
                       np.resize([-2., .5, 3.], 132)]
        rows = windows(source, 129)
        refs = [_exact_kstat_ref(row) for row in rows]
        for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
            want = np.array([float(r[col]) for r in refs])
            assert_equal(f(rows, order, axis=1).view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_long_window_level_exit(self, xp):
        from numpy.lib.stride_tricks import sliding_window_view as windows

        # The first incoming participant is admitted, the second is a
        # third level. The return belongs to the last COMPLETE window.
        n = 129
        source = np.resize([1., 1.25, 1.25, 1.], n+30)
        source[n+6:n+9] = [1.25, 2.5, 1.]
        for scale in (1., 2.**-277):
            rows = windows(source*scale, n)[::3]
            refs = [_exact_kstat_ref(row) for row in rows]
            for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                want = np.array([float(r[col]) for r in refs])
                for data, expected in ((rows, want),
                                       (rows[::-1, ::-1], want[::-1])):
                    assert_equal(f(data, order, axis=1).view('u8'),
                                 expected.view('u8'))

    @skip_xp_backends(np_only=True, reason="window result storage")
    def test_level_cache_lifetime(self, xp):
        from unittest.mock import patch
        from numpy.lib.stride_tricks import sliding_window_view as windows

        n = 257
        for dtype in (np.bool_, np.int64, np.float64):
            source = np.resize(np.array([0, 1], dtype=dtype), n+31)
            rows = windows(source, n)
            want = float(_exact_kstat_ref(rows[0])[5])
            allocations = []
            original_empty = np.empty

            def empty(*args, **kwargs):
                result = original_empty(*args, **kwargs)
                allocations.append(result.nbytes)
                return result

            with patch.object(np, 'empty', empty):
                result = stats.kstatvar(rows, 2, axis=1)
            assert_equal(result, np.full(len(rows), want))
            assert allocations == [result.nbytes]

        # A repeated population precedes changed and revisited populations,
        # followed by a third level. All still refer to the actual source.
        source = np.resize([0., 1.], 171)
        source[138:142] = 1.
        source[146:150] = 0.
        source[158] = 2.5
        opening = np.zeros(267)
        opening[129:131] = 1.
        opening[261] = 2.5
        for sequence in (source, opening):
            for scale in (1., 2.**-277):
                all_rows = windows(sequence*scale, 129)
                for rows in (all_rows, all_rows[::3], all_rows[::-1, ::-1]):
                    refs = [_exact_kstat_ref(row) for row in rows]
                    for f, order, col in ((stats.kstat, 1, 0), (stats.kstat, 2, 1),
                                          (stats.kstat, 3, 2), (stats.kstat, 4, 3),
                                          (stats.kstatvar, 1, 4), (stats.kstatvar, 2, 5)):
                        want = np.array([float(ref[col]) for ref in refs])
                        assert_equal(f(rows, order, axis=1).view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="signed bin transfer")
    def test_signed_bin_transfer(self, xp):
        values = [1., -1., 2.**-100, -2.**-100, 2.**-500,
                  -2.**-700, np.finfo(float).smallest_subnormal]
        source = np.resize(values, 131)
        for row in (source, -source, source[::-1], np.repeat(source, 2)[::2]):
            refs = _exact_kstat_ref(row)
            for f, order, col in ((stats.kstat, 1, 0), (stats.kstat, 2, 1),
                                  (stats.kstat, 3, 2), (stats.kstat, 4, 3),
                                  (stats.kstatvar, 1, 4), (stats.kstatvar, 2, 5)):
                expected = np.float64(float(refs[col]))
                assert_equal(f(row, order).view('u8'), expected.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_window_hidden_coefficient_next_contact(self, xp):
        from fractions import Fraction
        from numpy.lib.stride_tricks import sliding_window_view as windows

        # Each signed multiplicity changes exactly one of the first four
        # power sums. A common large participant hides that distinction in
        # the current float. Its common departure makes it observable.
        weights = ((1, -8, 0, 8, -1), (-1, 16, -30, 16, -1),
                   (-1, 2, 0, -2, 1), (1, -4, 6, -4, 1))
        for omitted, weight in enumerate(weights, 1):
            scenes = []
            for sign in (1, -1):
                core = np.repeat(np.arange(-2, 3),
                                 np.maximum(sign*np.array(weight), 0))*2.**-240
                source = np.r_[1., core, np.zeros(128-len(core)), 2.**-240]
                scenes.append(windows(source, 129))
            moments = [[sum(Fraction(float(x))**j for x in rows[0])
                        for j in range(1, 5)] for rows in scenes]
            assert [a == b for a, b in zip(*moments)] == [
                j != omitted for j in range(1, 5)]
            for f, order, col in ((stats.kstat, 4, 3), (stats.kstatvar, 2, 5)):
                answers = [f(rows, order, axis=1) for rows in scenes]
                assert_equal(answers[0][0].view('u8'), answers[1][0].view('u8'))
                assert answers[0][1].view('u8') != answers[1][1].view('u8')
                for rows, actual in zip(scenes, answers):
                    want = np.array([float(_exact_kstat_ref(row)[col]) for row in rows])
                    assert_equal(actual.view('u8'), want.view('u8'))

        # At n=363, 77 ones and 286 zeros give exactly zero k4.
        # The finer participants make its exact sign observable as -0;
        # an interval that could not certify the result is not +0 evidence.
        n = 363
        source = np.r_[np.ones(77), np.zeros(n-77), 0.]
        for epsilon in (np.finfo(float).smallest_subnormal, 2.**-100):
            source[n-4:n] = np.arange(1, 5)*epsilon
            rows = windows(source, n)
            want = np.array([float(_exact_kstat_ref(row)[3]) for row in rows])
            assert np.signbit(want[0])
            if epsilon < 2.**-100:
                assert_equal(want[0].view('u8'), np.float64(-0.).view('u8'))
            else:
                assert want[0] != 0
            assert want[1] != 0
            assert_equal(stats.kstat(rows, 4, axis=1).view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="binary64 rolling state")
    def test_window_boundary_changes(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        t = np.finfo(float).smallest_subnormal
        # Every outgoing pair is the reverse of its replacement. All
        # sums are 3*t, until the last replacement breaks the tie.
        x = np.resize(np.array([0., t, t, 0.]), 6 + 2*4132)
        x[-1] += t
        for sign in (-1, 1):
            rows = windows(sign*x, 6)[::2]
            want = np.full(4133, sign*0.)
            want[-1] = sign*t
            for a, ref in ((rows, want), (rows[::-1, ::-1], want[::-1])):
                assert_equal(stats.kstat(a, 1, axis=1).view('u8'), ref.view('u8'))
        # Equal sums do not establish equal second moments.
        rows = windows(np.array([0., 2., 0., 0., 0., 0., 1., 1.]), 6)[::2]
        assert_equal(stats.kstat(rows, 1, axis=1), [1/3, 1/3])
        assert_equal(stats.kstat(rows, 2, axis=1), [2/3, 4/15])
        # Translation changes both raw sums while preserving the numerator.
        ramp = windows(np.arange(4140.), 8)
        for a in (ramp, ramp[::-1, ::-1]):
            assert_equal(stats.kstat(a, 2, axis=1), np.full(len(a), 6.))
            assert_equal(stats.kstatvar(a, 1, axis=1), np.full(len(a), .75))
        # Identical variance and replacements, different next variances.
        for middle, last in ((1., .5), (-1., 4.5)):
            rows = windows(np.array([0., middle, 2.]), 2)
            assert_equal(stats.kstat(rows, 2, axis=1), [.5, last])
        # A common interior need not be symmetric about the endpoints.
        rows = windows(np.array([0., 0., 1., 5., 4., 2.]), 4)
        assert_equal(stats.kstat(rows, 2, axis=1), [17/3, 17/3, 10/3])
        # Reflection preserves variance and reverses the third statistic.
        rows = windows(np.array([0., 1., 3., 2., 0.]), 3)[::2]
        for a in (rows, rows.copy(), rows[::-1, ::-1]):
            assert_equal(stats.kstat(a, 2, axis=1), [7/3, 7/3])
            assert_equal(stats.kstatvar(a, 1, axis=1), [7/9, 7/9])
            sign = -1 if a.strides[0] < 0 else 1
            assert_equal(stats.kstat(a, 3, axis=1), sign*np.array([10/3, -10/3]))
        # Equal exponents alone miss a sign change or zero. A single
        # exponent field with negative sign reverses the word difference.
        for values in ((-1., -1.25, -1.5, -1.75, -1.),
                       (1., 1.25, -1., 1.75, -0.), (1., 1., 1., 1., 2.)):
            a = windows(np.array(values), 4)
            assert_equal(stats.kstat(a, 1, axis=1), np.sum(a, axis=1)/4)
            d = 4*np.sum(a*a, axis=1) - np.sum(a, axis=1)**2
            assert_equal(stats.kstat(a, 2, axis=1), d/12)
        for sign in (-1., 1.):
            a = windows(sign*np.array([1., 1.125, 1.5, 1.25, 1.875, 1.75]), 4)
            for f, j in [(stats.kstat, 3), (stats.kstat, 4), (stats.kstatvar, 2)]:
                assert_equal(f(a, j, axis=1), f(a.copy(), j, axis=1))
        rows = windows(np.array([0., 2., 1., 0., 0., 0., 2., 0., 1., 1.]), 6)[::2]
        assert_equal(stats.kstat(rows, 2, axis=1), [.7, .7, 2/3])
        # Crossing an excluded exponent or NaN must reset the reference.
        rows = windows(np.array([t, t, np.nan, 1., 2., 1., t, t]), 2)
        assert_equal(stats.kstat(rows, 1, axis=1), [t, np.nan, np.nan, 1.5, 1.5, .5, t])
        assert_equal(stats.kstat(rows, 1, axis=1, nan_policy='omit'),
                     [t, t, 1., 1.5, 1.5, .5, t])
        with pytest.raises(ValueError, match='nan'):
            stats.kstat(rows, 1, axis=1, nan_policy='raise')

        # The first NaN rules out precisely the starts that contain it.
        x = np.arange(17., dtype=np.float64)
        x[5] = np.nan
        rows = windows(x, 6)[::2]
        assert_equal(stats.kstat(rows, 1, axis=1), [np.nan]*3 + [8.5, 10.5, 12.5])
        x[5] = np.inf
        assert_equal(stats.kstat(rows, 1, axis=1), [np.inf]*3 + [8.5, 10.5, 12.5])
        assert_equal(stats.kstat(rows[:2, :], 1, axis=1), [np.inf]*2)
        x[5] = np.nan
        assert_equal(stats.kstat(rows[:2, :], 1, axis=1), [np.nan]*2)

    @skip_xp_backends(np_only=True, reason="binary64 integer field width")
    def test_window_carries(self, xp):
        for e in (39, 42, 67, 68, 74):
            x = np.full(129, 2.**e)
            x[0] = 1.
            rows = np.lib.stride_tricks.sliding_window_view(x, 128)
            for data in (rows, rows.copy()):
                assert_equal(stats.kstat(data, 1, axis=1),
                             [(127*2**e+1)/128, 2.**e])
                assert_equal(stats.kstat(data, 2, axis=1), [((2**e-1)**2)/128, 0.])

    @skip_xp_backends(np_only=True, reason="overlapping binary64 rows")
    @pytest.mark.parametrize('func, order, finite, omitted', [
        (stats.kstat, 2, 1., .5), (stats.kstatvar, 1, 1/3, .25)])
    def test_variance_window_nan_policy(self, func, order, finite, omitted, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        x = np.array([0., 1., np.nan, 2., 3., 4., 5., 6.])
        rows = windows(x, 3)
        # Omission changes both the numerator and the effective count.
        for step in (1, -1):
            a = rows[::step, ::step]
            expected = np.array([np.nan]*3 + [finite]*3)[::step]
            assert_equal(func(a, order, axis=1), expected)
            assert_equal(func(a.T, n=order, axis=0), expected)
            assert_equal(func(a, order, axis=1, keepdims=True), expected[:, None])
            assert_equal(func(a, order, axis=1, nan_policy='omit'),
                         np.array([omitted]*3 + [finite]*3)[::step])
            with pytest.raises(ValueError, match='nan'):
                func(a, order, axis=1, nan_policy='raise')

        # The first excluded observation can follow complete windows.
        x = np.arange(15.)
        x[[4, 9]] = np.nan
        rows = windows(x, 3)[::2]
        want = [finite, np.nan, np.nan, finite, np.nan, finite, finite]
        for step in (1, -1):
            assert_equal(func(rows[::step, ::step], order, axis=1), want[::step])

        # A NaN suppresses the invalid operation only in the rows it covers.
        for data, want, invalid in [
            ([0., np.inf, 1., -np.inf, 2., 3., 4.], [np.nan]*4 + [finite], 4),
            ([np.inf, 1., np.nan, 2., 3., 4., np.inf, 5.],
             [np.nan]*3 + [finite, np.nan, np.nan], 2),
            ([2.**120, 1., np.nan, 2., 1., 0., -np.inf],
             [np.nan]*3 + [finite, np.nan], 1),
        ]:
            rows = windows(np.asarray(data), 3)
            for step in (1, -1):
                with np.errstate(invalid='warn'), pytest.warns(RuntimeWarning) as seen:
                    result = func(rows[::step, ::step], order, axis=1)
                assert_equal(result, want[::step])
                assert len(seen) == invalid

    @skip_xp_backends(np_only=True, reason="overlapping NumPy strides")
    def test_windows_recover_after_exception(self, xp):
        data = np.zeros(384)
        data[40::79] = 1.
        data[91] = np.nan
        data[202] = 2.**-500
        data[299] = 2.**200
        x = np.lib.stride_tricks.sliding_window_view(data, 32)[::3]
        for f, j in [(stats.kstat, 3), (stats.kstat, 4), (stats.kstatvar, 2)]:
            ref = f(x.copy(), j, axis=1)
            assert_equal(f(x, j, axis=1), ref)
            assert_equal(f(x[::-1, ::-1], j, axis=1), ref[::-1])
        assert_equal(stats.kstat(x, 4, axis=1)[4], 1/32)
        # A NaN in a window masks the invalid operation from infinity.
        for f, j in [(stats.kstat, 3), (stats.kstat, 4), (stats.kstatvar, 2)]:
            x = np.array([np.inf, 1., np.nan, 2., 3., 4., -np.inf, 5., 6., 7., 8., 9.])
            rows = np.lib.stride_tricks.sliding_window_view(x, 5)
            for a in (rows, rows[::-1, ::-1]):
                with np.errstate(invalid='warn'), pytest.warns(RuntimeWarning) as seen:
                    got = f(a, j, axis=1)
                assert len(seen) == 4
                assert_equal(np.isnan(got), np.isnan(a).any(axis=1) |
                             np.isinf(a).any(axis=1))
                with pytest.raises(ValueError, match='nan'):
                    f(a, j, axis=1, nan_policy='raise')
            x[0] = x[6] = 0.
            assert_equal(f(rows, j, axis=1, nan_policy='omit'),
                         f(rows.copy(), j, axis=1, nan_policy='omit'))

    @skip_xp_backends(
        np_only=True, reason="NumPy strides, signed zero, narrow midpoints"
    )
    def test_negative_stride_and_signed_zero_few_levels(self, xp):
        rng = np.random.default_rng(27047)
        arr = 1e6 + np.linspace(0., 100., 513)
        mat = np.vstack([arr, rng.standard_normal(513)])
        for f, orders in [(stats.kstat, (1, 2, 3, 4)), (stats.kstatvar, (1, 2))]:
            for j in orders:
                assert_equal(f(arr[::-1], j), f(arr, j))
                ref = f(mat, j, axis=1)
                assert_equal(f(mat[:, ::-1], j, axis=1), ref)
                assert_equal(f(mat[::-1, ::-1], j, axis=1), ref[::-1])

        sz = np.array([0., -0., 1., 2., 3.] * 100, dtype=np.float64)
        ref_sz = [float(v) for v in _exact_kstat_ref(sz)]
        for a in (sz, sz[::-1]):
            got = [stats.kstat(a, 1), stats.kstat(a, 2),
                   stats.kstat(a, 3), stats.kstat(a, 4),
                   stats.kstatvar(a, 1), stats.kstatvar(a, 2)]
            assert_equal(got, ref_sz)
        imin = np.iinfo(np.int64).min
        ix = np.array([imin, 0, 1, 2] * 50, dtype=np.int64)
        ref_ix = [float(v) for v in _exact_kstat_ref(ix)]
        assert_equal([stats.kstat(ix, j) for j in (1, 2, 3, 4)], ref_ix[:4])
        assert_equal([stats.kstatvar(ix, j) for j in (1, 2)], ref_ix[4:])

        for dt, step, eps, ulp in [(np.float32, 2.**-22, 2.**-80, 2.**-23),
                                   (np.float16, 2.**-9, 2.**-24, 2.**-10)]:
            base = np.zeros((3, 256), dtype=dt)
            base[:, :64] = dt(4.)
            base[:, 64:128] = dt(step)
            base[:, -1] = np.array([-eps, 0., eps], dtype=dt)
            exp = np.array([1., 1., 1. + ulp], dtype=dt)
            for sign in (-1, 1):
                got = stats.kstat(sign * base, 1, axis=1)
                assert got.dtype == dt
                assert_equal(got, sign * exp)

    @skip_xp_backends(
        np_only=True, reason="binary64 multiscale tails and Sterbenz guards"
    )
    def test_mirror_inversion_and_multiscale_tails(self, xp):
        x = np.array([-9., -9., -9., -4., 4., 9., 9., 9.])
        y = 54. / x
        assert_equal(stats.kstat(x, 1), 0.)
        assert_equal(stats.kstat(x, 3), 0.)
        assert_equal(stats.kstat(y, 1), 0.)
        assert_equal(stats.kstat(y, 3), 0.)
        assert_equal(stats.kstatvar(x, 2), -1251/20)
        assert_equal(stats.kstatvar(y, 2), 11377341/15680)
        assert_equal(stats.kstatvar(y[::-1], 2), 11377341/15680)

        z = np.zeros(32779)
        z[0], z[1] = 1., -1.
        assert_equal(stats.kstat(z, 1), 0.)
        assert_equal(stats.kstat(z, 2), 2 / (z.size - 1))
        z[32775] = 2.**50
        assert_equal(stats.kstat(z, 1), 2.**50 / z.size)
        z[32775] = 2.**-100
        assert_equal(stats.kstat(z, 1), 2.**-100 / z.size)

        base = 1e6 + np.linspace(0., 100., 1024)
        for spike in (1e6 + 1e4, -1e6, 0.):
            a = base.copy()
            a[77] = spike
            k2_ref = float(_exact_kstat_ref(a)[1])
            assert_equal(stats.kstat(a, 2), k2_ref)
            assert_equal(stats.kstat(a[::-1], 2), k2_ref)
        for bad in (np.nan, np.inf, -np.inf):
            a = base.copy()
            a[77] = bad
            with np.errstate(invalid='ignore'):
                assert np.isnan(stats.kstat(a, 2))

    @skip_xp_backends(np_only=True, reason="exact NumPy bool fast path")
    def test_overlapping_boolean_bytes(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        # Noncanonical true bytes, both word boundaries and both directions.
        x = np.resize(np.array([0, 2, 0, 255, 1, 0, 0], dtype=np.uint8), 520)
        x[64:129] = 0
        x[129:258] = 7
        x.flags.writeable = False
        for n in (4, 63, 64, 65, 127, 128, 129, 257):
            for step in (1, n-1):
                a = windows(x.view(bool), n)[::step]
                for f, k in [(stats.kstat, j) for j in (1, 2, 3, 4)] + [
                        (stats.kstatvar, 1), (stats.kstatvar, 2)]:
                    want = f(a.view(np.uint8) != 0, k, axis=1)
                    assert_equal(f(a, k, axis=1), want)
                    assert_equal(f(a[::-1, ::-1].T, k, axis=0), want[::-1])

    @skip_xp_backends(np_only=True, reason="two-level rolling windows")
    def test_window_level_change(self, xp):
        # A late second level, complement counts, then a third level
        # partway through a step. Compare each occurrence to fractions.
        for dtype, low, high in [(np.float64, -1.25, 2.**17),
                                 (np.int64, -2**63, 2**63-1),
                                 (np.uint64, 2**64-1, 0)]:
            x = np.full(38, low, dtype=dtype)
            x[[10, 11, 14, 15, 16, 18, 19, 20, 23, 25, 26, 28]] = high
            x[30] = 3
            x.flags.writeable = False
            for step in (1, 3, 7):
                a = np.lib.stride_tricks.sliding_window_view(x, 8)[::step]
                refs = [_exact_kstat_ref(row) for row in a]
                for f, k, col in [(stats.kstat, j, j-1) for j in range(1, 5)] + [
                        (stats.kstatvar, 1, 4), (stats.kstatvar, 2, 5)]:
                    want = np.array([float(row[col]) for row in refs])
                    for s in (1, -1):
                        got = f(a[::s, ::s], k, axis=1)
                        assert_equal(got.view('u8'), want[::s].view('u8'))

    @skip_xp_backends(np_only=True, reason="overlapping two-level observations")
    def test_level_boundaries(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        for n in (127, 128, 129, 257):
            # The same first population permits three new ones, then a
            # fall by two. A step of three can skip an unvisited count.
            labels = np.zeros(n+12, dtype=np.uint8)
            labels[3:5] = 2
            labels[n:n+3] = 255
            labels[n+6:n+8] = 1
            for x in (labels.view(bool), np.where(labels, -1.25, 3.5),
                      np.where(labels, -2.**-500, 2.**-500)):
                rows = windows(x, n)[::3]
                refs = [_exact_kstat_ref(row) for row in rows]
                for f, k, j in [(stats.kstat, k, k-1) for k in range(1, 5)] + [
                        (stats.kstatvar, 1, 4), (stats.kstatvar, 2, 5)]:
                    want = np.array([float(r[j]) for r in refs])
                    for s in (1, -1):
                        got = f(rows[::s].T, k, axis=0)
                        assert_equal(got.view('u8'), want[::s].view('u8'))

        # With a tiny signed gap, third-order complements can round
        # to opposite signed zeros. A balanced population is exact +0.
        for n in (128, 130):
            x = np.r_[np.zeros(n), np.full(n, 2.**-500)]
            got = stats.kstat(windows(x, n), 3, axis=1)
            want = np.zeros(n+1)
            want[n//2+1:n] = -0.
            assert_equal(got.view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="native mean continuation")
    def test_mean_batch_continuation(self, xp):
        from fractions import Fraction

        # A later row leaves the common packed scale. Earlier outputs and
        # the result allocation still belong to this same public call.
        for n in (3, 129):
            for dtype in (np.float64, np.int64, np.uint64):
                for position in (0, 127, 128, 200):
                    source = np.ones((257, n), dtype=dtype)
                    source[position, 0] = 2.**-1000 if dtype == np.float64 else 2**40
                    source[-2:] = 0
                    if dtype == np.float64:
                        source[-2, 0] = -np.finfo(float).smallest_subnormal
                        source[-1] = -0.
                    want = np.ones(len(source))
                    for i in (position, len(source)-2, len(source)-1):
                        want[i] = float(sum(Fraction(x.item()) for x in source[i])/n)
                    for data in (source, np.asfortranarray(source)):
                        data.flags.writeable = False
                        result = stats.kstat(data, 1, axis=1)
                        assert_equal(result.view('u8'), want.view('u8'))
                        assert not np.shares_memory(result, data)

    @skip_xp_backends(np_only=True, reason="integer batch fields")
    def test_mean_integer_batch_full_range(self, xp):
        from fractions import Fraction

        for dtype in (np.int64, np.uint64):
            limits = np.iinfo(dtype)
            for n in (1, 2, 3, 127, 128, 129, 255, 256, 257, 4097):
                source = np.empty((7, n), dtype=dtype)
                source[0] = limits.max
                source[1] = limits.min
                source[2] = np.resize(np.array([limits.max, limits.min], dtype=dtype), n)
                source[3] = np.resize(np.array([limits.max, 0, 1], dtype=dtype), n)
                source[4] = np.resize(np.array([limits.min, 1, 0], dtype=dtype), n)
                source[5] = 0
                source[6] = np.arange(n, dtype=dtype)
                want = np.array([float(sum(Fraction(x.item()) for x in row)/n)
                                 for row in source])
                # Cross vector and batch boundaries, retaining a scalar tail.
                source = np.resize(source, (129, n))
                want = np.resize(want, len(source))
                for data in (source, np.asfortranarray(source), source[:, ::-1]):
                    data.flags.writeable = False
                    result = stats.kstat(data, 1, axis=1)
                    assert_equal(result.view('u8'), want.view('u8'))

            # The former 32-bit value guard also imposed a 2^21 count cut.
            # Full integer totals fit the existing 128-bit path beyond it.
            n = (1 << 21) + 1
            source = np.full((2, n), limits.max, dtype=dtype)
            source[0, ::2] = limits.min
            want = np.array([float(Fraction(((n+1)//2)*int(limits.min)
                                            + (n//2)*int(limits.max), n)),
                             float(limits.max)])
            for data in (source, np.asfortranarray(source)):
                data.flags.writeable = False
                assert_equal(stats.kstat(data, 1, axis=1).view('u8'), want.view('u8'))

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_scale_probe_same_return_different_continuations(self, xp):
        for dtype in (np.float16, np.float32, np.float64):
            n = 8193
            a = np.ones(n, dtype=dtype)
            b = a.copy()
            # Both first two probe positions are 1. The later value is
            # outside that provisional field and must still be admitted.
            b[-2] = 1024.
            refs = [_exact_kstat_ref(row) for row in (a, b)]
            for row, ref in zip((a, b), refs):
                for view in (row, row[::-1], np.repeat(row, 2)[::2]):
                    for order in (1, 2):
                        assert_equal(stats.kstat(view, order),
                                     dtype(float(ref[order-1])))
            assert stats.kstat(a, 1) != stats.kstat(b, 1)

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_scale_retry_preserves_unvisited_peak(self, xp):
        # A late upper outlier forces a retry. An earlier, smaller value has
        # already been admitted; a larger value in the unvisited suffix must
        # still participate in the exact peak and the final statistic.
        n = 8193
        for dtype in (np.float16, np.float32, np.float64):
            for pos in (200, n // 2, n - 2):
                for later in (False, True):
                    row = np.ones(n, dtype=dtype)
                    row[160] = -8.
                    row[pos] = -1024.
                    if later:
                        row[-1] = 2048.
                    ref = _exact_kstat_ref(row)
                    for data in (row, row[::-1], np.repeat(row, 2)[::2]):
                        for order in (1, 2):
                            assert_equal(stats.kstat(data, order),
                                         dtype(float(ref[order - 1])))

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_peak_retry_uses_observed_block_and_suffix(self, xp):
        # The upper outlier can be inside a completed block; a larger
        # unvisited value, signed zeros and the scalar tail still participate.
        for dtype, word in ((np.float16, 'u2'), (np.float32, 'u4'),
                            (np.float64, 'u8')):
            for n in (2049, 4096, 65539):
                for pos in (n//4+2, n//2+2, n-2):
                    for sign in (-1., 1.):
                        row = np.ones(n, dtype=dtype)
                        row[::3] = 0.
                        row[1::6] = -0.
                        row[160] = -8.
                        row[pos] = sign*1024.
                        row[-1] = -sign*2048.
                        ints = row.astype(np.int64)
                        s = int(ints.sum())
                        q = int((ints*ints).sum())
                        want = np.array([float(Fraction(s, n)),
                                         float(Fraction(n*q-s*s, n*(n-1)))],
                                        dtype=dtype)
                        for data in (row, row[::-1], np.repeat(row, 2)[::2]):
                            got = np.array([stats.kstat(data, 1), stats.kstat(data, 2)])
                            assert_equal(got.view(word), want.view(word))

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_peak_retry_varied_occurrences(self, xp):
        rng = np.random.default_rng(318091)
        for n in (129, 257, 1025, 2049, 4095, 4096, 4097):
            for j in range(24):
                row = rng.integers(-32, 33, n).astype(np.float64)
                row[::7], row[1::11] = 0., -0.
                row[n//4] = (-1.)**j * 2.**(20+j % 25)
                row[-1] = (-1.)**(j+1) * 2.**(25+j % 25)
                if j == 22:
                    row[n//2] = np.inf
                elif j == 23:
                    row[n//2] = np.nan
                if j < 22:
                    vals = [int(x) for x in row]
                    s = sum(vals)
                    q = sum(x*x for x in vals)
                    want = (float(Fraction(s, n)),
                            float(Fraction(n*q-s*s, n*(n-1))))
                for data in (row, row[::-1], np.repeat(row, 2)[::2]):
                    with warnings.catch_warnings(), np.errstate(all='ignore'):
                        warnings.simplefilter('ignore', RuntimeWarning)
                        got = (stats.kstat(data, 1), stats.kstat(data, 2))
                    if j < 22:
                        assert_equal(np.asarray(got).view('u8'),
                                     np.asarray(want).view('u8'))
                    elif j == 22:
                        assert got[0] == np.inf and np.isnan(got[1])
                    else:
                        assert np.isnan(got[0]) and np.isnan(got[1])

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_narrow_mean_midpoint_keeps_relation(self, xp):
        # The same binary64 midpoint can describe an exact tie or values on
        # either side. Preserve both parities and signs on the original row.
        for dtype, word, p, emin, emax, exponent in (
                (np.float16, 'u2', 11, -14, 15, -14),
                (np.float32, 'u4', 24, -126, 127, -26)):
            base = dtype(2.**exponent)
            steps = (np.nextafter(base, dtype(-np.inf)), base,
                     np.nextafter(base, dtype(np.inf)))
            for n in (256, 512, 1024):
                for count in (n//4, 3*n//4):
                    for low in steps:
                        row = np.ones(n, dtype=dtype)
                        row[2:2+count] = np.nextafter(dtype(1), dtype(np.inf))
                        row[0], row[1] = low, -base
                        for sign in (1, -1):
                            values = row * dtype(sign)
                            exact = sum(Fraction(float(x)) for x in values)/n
                            want = _rn_even_bits(exact, p, emin, emax)
                            for data in (values, values[::-1], np.repeat(values, 2)[::2]):
                                got = np.asarray(stats.kstat(data, 1))
                                assert int(got.view(word)) == want
                # The direct homogeneous mean path has its own retained sum.
                row = np.ones(n, dtype=dtype)
                row[:n//2] = np.nextafter(dtype(1), dtype(np.inf))
                for sign in (1, -1):
                    values = row * dtype(sign)
                    exact = sum(Fraction(float(x)) for x in values)/n
                    want = _rn_even_bits(exact, p, emin, emax)
                    assert int(np.asarray(stats.kstat(values, 1)).view(word)) == want
            # Odd denominators reach the general quotient rather than the
            # power-of-two mean shortcut. Build both endpoint parities from
            # the desired midpoint and verify the residual is representable.
            for n in (129, 257, 511, 1023):
                for parity in (0, 1):
                    lower = dtype((n-2)/n)
                    if int(np.asarray(lower).view(word)) & 1 != parity:
                        lower = np.nextafter(lower, dtype(np.inf))
                    upper = np.nextafter(lower, dtype(np.inf))
                    residual = n*(Fraction(float(lower)) + Fraction(float(upper)))/2 - (n-2)
                    first = dtype(float(residual))
                    second = dtype(float(residual - Fraction(float(first))))
                    assert Fraction(float(first)) + Fraction(float(second)) == residual
                    row = np.ones(n, dtype=dtype)
                    row[:2] = (first, second)
                    for sign in (1, -1):
                        values = row * dtype(sign)
                        exact = sum(Fraction(float(x)) for x in values)/n
                        want = _rn_even_bits(exact, p, emin, emax)
                        assert int(np.asarray(stats.kstat(values, 1)).view(word)) == want
            if dtype is np.float32:
                # The tiny value falls outside the field lattice. Its side
                # remains unknown to the fast path and must not become a tie.
                tiny = np.nextafter(dtype(0), dtype(1))
                for n in (256, 512, 1024):
                    for count in (n//4, 3*n//4):
                        for tail_sign in (-1, 1):
                            row = np.ones(n, dtype=dtype)
                            row[2:2+count] = np.nextafter(dtype(1), dtype(np.inf))
                            row[:2] = (tail_sign*tiny, dtype(0))
                            for sign in (-1, 1):
                                values = row * dtype(sign)
                                exact = sum(Fraction(float(x)) for x in values)/n
                                want = _rn_even_bits(exact, p, emin, emax)
                                for data in (values, values[::-1], np.repeat(values, 2)[::2]):
                                    got = np.asarray(stats.kstat(data, 1))
                                    assert int(got.view(word)) == want
                # The binary64 enclosure can straddle its own midpoint even
                # though both ends select the same requested binary32 value.
                for n in (256, 512, 1024):
                    stepped = np.array([base], dtype=dtype).view('u4')
                    stepped[0] += n//32
                    for tail_sign in (-1, 1):
                        row = np.ones(n, dtype=dtype)
                        row[:3] = (stepped.view(dtype)[0], -base, tail_sign*tiny)
                        for sign in (-1, 1):
                            values = row * dtype(sign)
                            exact = sum(Fraction(float(x)) for x in values)/n
                            want = _rn_even_bits(exact, p, emin, emax)
                            for data in (values, values[::-1], np.repeat(values, 2)[::2]):
                                got = np.asarray(stats.kstat(data, 1))
                                assert int(got.view(word)) == want

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_mean_retains_odd_denominator_source_fraction(self, xp):
        # These rows retain the same quotient and remainder but alter the
        # discarded source fraction. Both signs and endpoint parities matter.
        for dtype, word, p, emin, emax in (
                (np.float16, 'u2', 11, -14, 15),
                (np.float32, 'u4', 24, -126, 127),
                (np.float64, 'u8', 53, -1022, 1023)):
            for parity in (0, 1):
                quotient = 3*(1 << (p-2)) + parity
                step = Fraction(1, 1 << (p-1))
                for tail in range(4):
                    for sign in (-1, 1):
                        row = sign*np.array([float(2*quotient*step),
                                             float((quotient+1)*step),
                                             float(Fraction(tail, 1 << (p+1)))],
                                            dtype=dtype)
                        expected = sign*(quotient + (tail > 2 or
                                                     (tail == 2 and parity)))*step
                        want = _rn_even_bits(expected, p, emin, emax)
                        for view in (row, row[::-1], np.repeat(row, 2)[::2]):
                            got = np.asarray(stats.kstat(view, 1))
                            assert int(got.view(word)) == want

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_mean_format_interoperation_retains_source(self, xp):
        # These are the same represented occurrences in each input format.
        # A binary32 result alone loses the part above the binary16 midpoint.
        half = np.ones(8192, dtype=np.float16)
        half[:len(half)//2] = np.nextafter(np.float16(1), np.float16(np.inf))
        half[-2:] = (2, np.nextafter(np.float16(0), np.float16(1)))
        exact = sum(Fraction(float(x)) for x in half)/len(half)
        assert exact == 1 + Fraction(1, 2**11) + Fraction(1, 2**37)
        results = {}
        for dtype, word, p, emin, emax in (
                (np.float16, 'u2', 11, -14, 15),
                (np.float32, 'u4', 24, -126, 127),
                (np.float64, 'u8', 53, -1022, 1023)):
            values = half.astype(dtype)
            for sign in (-1, 1):
                signed = sign*values
                want = _rn_even_bits(sign*exact, p, emin, emax)
                for row in (signed, signed[::-1], np.repeat(signed, 2)[::2]):
                    got = np.asarray(stats.kstat(row, 1))
                    assert got.dtype == np.dtype(dtype)
                    assert int(got.view(word)) == want
                results[dtype, sign] = got
        for sign in (-1, 1):
            # Both results come from the same source, but narrowing the
            # intermediate binary32 answer is not a return to that source.
            assert (results[np.float32, sign].astype(np.float16).view('u2')
                    != results[np.float16, sign].view('u2'))

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_narrow_mean_underflow_keeps_sign(self, xp):
        # Different counts and layouts preserve the signed result when one
        # represented source value contributes less than half a target unit.
        for dtype, word in ((np.float16, 'u2'), (np.float32, 'u4')):
            tiny = np.nextafter(dtype(0), dtype(1))
            sign_word = 1 << (np.dtype(dtype).itemsize * 8 - 1)
            for n in (255, 256, 257):
                for sign in (-1, 1):
                    values = np.zeros(n, dtype=dtype)
                    values[0] = sign * tiny
                    for row in (values, values[::-1], np.repeat(values, 2)[::2]):
                        got = np.asarray(stats.kstat(row, 1))
                        assert int(got.view(word)) == (sign_word if sign < 0 else 0)

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_narrow_subnormal_occurrences_return(self, xp):
        # Every half-precision subnormal, and binary32 subnormals on both
        # sides of each possible leading-bit position, survive the public
        # reduction in either traversal. The mean of two identical values
        # is the original represented value.
        half = np.arange(1, 1 << 10, dtype=np.uint16)
        single = np.array(sorted({m for bit in range(23)
                                  for m in ((1 << bit) - 1, 1 << bit,
                                            (1 << bit) + 1)
                                  if 0 < m < 1 << 23}), dtype=np.uint32)
        for magnitude, sign, dtype, word in ((half, 1 << 15, np.float16, 'u2'),
                                              (single, 1 << 31, np.float32, 'u4')):
            words = np.concatenate((magnitude, magnitude | sign))
            values = words.view(dtype)
            rows = np.stack((values, values), axis=1)
            for data in (rows, rows[:, ::-1], np.repeat(rows, 2, axis=1)[:, ::2]):
                result = np.asarray(stats.kstat(data, 1, axis=1))
                assert_equal(result.view(word), words)

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_narrow_subnormal_vector_zero_and_tail(self, xp):
        rng = np.random.default_rng(318093)
        for dtype, word, p, emin, emax, fbits, signbit in (
                (np.float16, 'u2', 11, -14, 15, 10, 15),
                (np.float32, 'u4', 24, -126, 127, 23, 31)):
            uint = np.uint16 if dtype is np.float16 else np.uint32
            for n in (129, 257):
                words = rng.integers(1, 1 << fbits, size=n, dtype=uint)
                words |= rng.integers(0, 2, size=n, dtype=uint) << signbit
                words[:2] = (0, 1 << signbit)
                row = words.view(dtype)
                values = [Fraction(float(x)) for x in row]
                total = sum(values)
                squares = sum(x*x for x in values)
                expected = (total/n, (n*squares-total*total)/(n*(n-1)))
                for data in (row, row[::-1], np.repeat(row, 2)[::2]):
                    for order, exact in enumerate(expected, 1):
                        got = np.asarray(stats.kstat(data, order))
                        assert int(got.view(word)) == _rn_even_bits(exact, p, emin, emax)

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_narrow_peak_return_with_subnormal_occurrences(self, xp):
        rng = np.random.default_rng(318092)
        for dtype, word, p, emin, emax in ((np.float16, 'u2', 11, -14, 15),
                                           (np.float32, 'u4', 24, -126, 127)):
            tiny = np.nextafter(dtype(0), dtype(1), dtype=dtype)
            for n in (129, 1025, 4096, 4097):
                for j in range(3):
                    row = rng.integers(-32, 33, n).astype(dtype)
                    row[::7], row[1::11] = 0., -0.
                    row[2] = (-1.)**j * tiny
                    exponent = (6+j) if dtype == np.float16 else (20+j)
                    row[n//4], row[-1] = 2.**exponent, -2.**(exponent+1)
                    vals = [Fraction(float(x)) for x in row]
                    s = sum(vals)
                    q = sum(x*x for x in vals)
                    expected = (s/n, (n*q-s*s)/(n*(n-1)))
                    for data in (row, row[::-1], np.repeat(row, 2)[::2]):
                        for order, exact in enumerate(expected, 1):
                            got = np.asarray(stats.kstat(data, order))
                            assert int(got.view(word)) == _rn_even_bits(exact, p, emin, emax)

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_zero_samples_recover_later_scale(self, xp):
        n = 8193
        for dtype in (np.float16, np.float32, np.float64):
            row = np.zeros(n, dtype=dtype)
            # Every position in the record probe is zero. The
            # first nonzero proposes a scale; a later one needs a retry.
            row[2] = 0.25
            row[4] = 1024.
            row[6] = -2.**-10
            ref = _exact_kstat_ref(row)
            for data in (row, row[::-1], np.repeat(row, 2)[::2]):
                for order in (1, 2):
                    want = dtype(float(ref[order-1]))
                    assert_equal(stats.kstat(data, order), want)
            for value in (np.inf, np.nan):
                data = row.copy()
                data[4] = value
                with np.errstate(all='ignore'):
                    if np.isnan(value):
                        assert np.isnan(stats.kstat(data, 1))
                    else:
                        assert_equal(stats.kstat(data, 1), np.inf)
            assert_equal(stats.kstat(np.zeros(n, dtype=dtype), 1), dtype(0))
            late = np.zeros(n, dtype=dtype)
            late[-3] = -0.25
            assert_equal(stats.kstat(late, 1), dtype(float(Fraction(-1, 4*n))))
            late[-3] = -0.
            assert_equal(stats.kstat(late, 1), dtype(0))

    @skip_xp_backends(np_only=True, reason="exact field guard")
    def test_zero_guard_and_tail(self, xp):
        for n in (4097, 8193):
            x = np.ones(n)
            x[::3] = 0.
            x[1::6] = -0.
            for tail in (False, True):
                row = x.copy()
                if tail:
                    row[n//2] = 2.**-45
                want = float(_exact_kstat_ref(row)[0])
                for data in (row, row[::-1]):
                    got = stats.kstat(data, 1)
                    assert_equal(got, want)
            for pos in (0, n//2, n-1):
                row = x.copy()
                row[pos] = np.inf
                assert_equal(stats.kstat(row, 1), np.inf)
            for scale in (-400, 0, 400):
                row = np.ldexp(x, scale)
                row[1] = np.ldexp(1., scale-45)
                row[n//2] = -np.ldexp(1., scale-46)
                row[-1] = np.ldexp(1., scale+40)
                want = float(_exact_kstat_ref(row)[0])
                for data in (row, row[::-1], np.repeat(row, 2)[::2]):
                    assert_equal(stats.kstat(data, 1), want)
        a = np.ones(8193)
        a[::7] = 2.**-45
        b = a.copy()
        b[1] = 0.5
        for row in (a, b):
            assert_equal(stats.kstat(row, 1), float(_exact_kstat_ref(row)[0]))
        assert stats.kstat(a, 1) != stats.kstat(b, 1)

    @skip_xp_backends(np_only=True, reason="late support and policy changes")
    def test_long_window_departures(self, xp):
        windows = np.lib.stride_tricks.sliding_window_view
        x = np.full(147, -2**63, dtype=np.int64)
        x[131:139] = 2**63-1
        x[139] = 17
        rows = windows(x, 129)[::3]
        refs = [_exact_kstat_ref(row) for row in rows]
        for f, k, j in [(stats.kstat, k, k-1) for k in range(1, 5)] + [
                (stats.kstatvar, 1, 4), (stats.kstatvar, 2, 5)]:
            want = np.array([float(r[j]) for r in refs])
            for s in (1, -1):
                assert_equal(f(rows[::s, ::-1], k, axis=1), want[::s])
        y = np.resize([1., 2.], 266)
        y[131] = np.nan
        rows = windows(y, 129)
        for f, k in ((stats.kstat, 4), (stats.kstatvar, 2)):
            full = f(rows, k, axis=1)
            starts = np.arange(len(rows))
            assert_equal(np.isnan(full), (starts >= 3) & (starts <= 131))
            omitted = f(rows, k, axis=1, nan_policy='omit')
            assert_equal(omitted[3], f(np.delete(rows[3], 128), k))
            with pytest.raises(ValueError, match="nan"):
                f(rows, k, axis=1, nan_policy='raise')

    @skip_xp_backends(np_only=True, reason="exact NumPy bool fast path")
    def test_bool_exact_multidim(self, xp):
        def exact_bool(row):
            n = len(row)
            c = int(np.count_nonzero(row))
            if n == 1:
                return [float(Fraction(c, 1))]
            p, d = c * (n - c), n - 2 * c
            k1 = Fraction(c, n)
            k2 = Fraction(p, n*(n - 1))
            v1 = k2 / n
            if n == 2:
                return [float(k1), float(k2), float(v1)]
            k3 = Fraction(p*d, n*(n - 1)*(n - 2))
            if n == 3:
                return [float(k1), float(k2), float(k3), float(v1)]
            k4 = Fraction(p*(n*(n + 1) - 6*p), n*(n - 1)*(n - 2)*(n - 3))
            v2 = Fraction(p*((2*n - 3)*d*d - n*(n - 2)),
                          2*n*n*(n - 1)**2*(n - 2)*(n - 3))
            return [float(v) for v in (k1, k2, k3, k4, v1, v2)]

        rng = np.random.default_rng(27048)
        for arr in [
            np.array([True]),
            np.array([False, True, False, True, True]),
            np.zeros(200, dtype=bool),
            np.ones(200, dtype=bool),
            rng.random(1000) < 0.37,
            np.frombuffer(b'\x02\x00\x05\x00\x01\x03\x00\x07', dtype=bool),
        ]:
            ref = exact_bool(arr)
            k1 = stats.kstat(arr, 1)
            assert k1.dtype == np.float64 and k1.ndim == 0
            assert_equal(k1, ref[0])
            if arr.size >= 4:
                for a in (arr, arr[::-1]):
                    got = [stats.kstat(a, 1), stats.kstat(a, 2),
                           stats.kstat(a, 3), stats.kstat(a, 4),
                           stats.kstatvar(a, 1), stats.kstatvar(a, 2)]
                    assert all(g.dtype == np.float64 for g in got)
                    assert_equal(got, ref)
        mat = rng.random((7, 25)) < 0.42
        for axis in (0, 1):
            slices = mat if axis == 1 else mat.T
            refs = np.array([exact_bool(r) for r in slices])
            for idx, (f, j) in enumerate([(stats.kstat, 1), (stats.kstat, 2),
                                          (stats.kstat, 3), (stats.kstat, 4),
                                          (stats.kstatvar, 1), (stats.kstatvar, 2)]):
                got = f(mat, j, axis=axis)
                assert got.dtype == np.float64 and got.shape == (len(slices),)
                assert_equal(got, refs[:, idx])
        assert_equal(stats.kstat(mat, 4, axis=None), exact_bool(mat.ravel())[3])
        bcast = np.broadcast_to(mat[0], (5, 25))
        out = stats.kstatvar(bcast, 2, axis=1)
        assert out.shape == (5,) and out.dtype == np.float64
        assert_equal(out, np.full(5, exact_bool(mat[0])[5]))

    @skip_xp_backends(np_only=True, reason="exact NumPy layout & zero-stride check")
    def test_zero_stride_and_keepdims_batch_mean(self, xp):
        z0 = np.broadcast_to(np.array([-0.0], dtype=np.float64), (8,))
        for n in (1, 2, 3, 4):
            val = stats.kstat(z0, n)
            assert val == 0.0 and not np.signbit(val)
        big = np.broadcast_to(np.array([2**53 + 1], dtype=np.int64), (8,))
        assert_equal(stats.kstat(big, 1), float(2**53))
        assert_equal(stats.kstat(big, 2), 0.0)
        rng = np.random.default_rng(27049)
        mat = rng.normal(size=(64, 32))
        res0 = stats.kstat(mat, 1, axis=0, keepdims=True)
        res1 = stats.kstat(mat, 1, axis=1, keepdims=True)
        assert res0.shape == (1, 32) and res1.shape == (64, 1)
        assert_equal(res0[0], stats.kstat(mat, 1, axis=0))
        assert_equal(res1[:, 0], stats.kstat(mat, 1, axis=1))

    @skip_xp_backends(np_only=True, reason="exact NumPy rounding")
    def test_fast_paths_match_exact_oracle(self, xp):
        rng = np.random.default_rng(27050)
        fmt_spec = {
            np.float16: (11, -14, 15, np.uint16),
            np.float32: (24, -126, 127, np.uint32),
            np.float64: (53, -1022, 1023, np.uint64),
        }

        def assert_exact_1d(arr, order, var):
            out_dt = (np.float16 if arr.dtype.type is np.float16
                      else (np.float32 if arr.dtype.type is np.float32
                            else np.float64))
            p, emin, emax, ut = fmt_spec[out_dt]
            got = (stats.kstatvar(arr, order // 2)
                   if var else stats.kstat(arr, order))
            q_all = _exact_kstat_ref(arr)
            q = q_all[4 if order == 2 else 5] if var else q_all[order - 1]
            assert got.dtype == out_dt and got.ndim == 0
            assert int(got.view(ut)) == _rn_even_bits(q, p, emin, emax)
            return got

        f64_long = rng.standard_normal(512)
        f64_shift = 1e6 + np.linspace(0., 100., 513)
        f32_long = rng.standard_normal(1024).astype(np.float32)
        f16_long = rng.uniform(-2.0, 2.0, 1024).astype(np.float16)
        f32_mid = np.zeros(256, dtype=np.float32)
        f32_mid[:64] = np.float32(4.0)
        f32_mid[64:128] = np.float32(2.0**-22)
        f32_mid[-1] = np.float32(2.0**-80)
        wide_row = np.array([1.0, 2.0, 3.0, 4.0, 2.0**220] + [0.0] * 251)
        sym_grid = np.linspace(-2.0, 2.0, 257)
        trans_i64 = np.arange(257, dtype=np.int64) + 2**54
        short_compact = np.array([0, 3, 5, 6, 9, 10, 12, 15], dtype=np.int64)
        short_words = np.arange(32, dtype=np.int64) * ((1 << 20) + 1)

        for arr, order, var in [
            (np.broadcast_to(np.array([-0.0]), (16,)), 1, False),
            (rng.random(512) < 0.4, 4, True),
            (f32_long, 2, False),
            (f32_long, 4, True),
            (f32_long[::2], 4, True),
            (f16_long, 2, False),
            (f16_long, 4, True),
            (f32_mid, 1, False),
            (np.arange(257, dtype=np.int64), 1, False),
            (np.arange(257, dtype=np.int64), 2, False),
            (f64_long, 2, False),
            (f64_long[::2], 2, False),
            (f64_long[::2], 4, True),
            (f64_shift, 2, False),
            (short_compact, 4, False),
            (short_words, 4, False),
            (np.tile([0.0, 1.0, 2.0, 3.0], 64), 4, False),
            (f64_long, 4, True),
            (rng.standard_normal(4500), 4, False),
            (sym_grid, 3, False),
            (trans_i64, 4, False),
            (wide_row, 4, False),
        ]:
            assert_exact_1d(arr, order, var)

        # Pearson kurtosis sign boundary (N = 137, >4 distinct levels):
        # exact V crosses zero between adjacent float64 values of delta
        # (+3.256e-36 vs -3.686e-37), sitting ~12 orders of magnitude inside
        # ks_enclose's ~1e-24 error radius so the enclosure straddles zero.
        u_bi = np.concatenate([
            np.linspace(-1.0 - 1e-4, -1.0 + 1e-4, 67),
            np.linspace(1.0 - 1e-4, 1.0 + 1e-4, 67),
        ])
        t_f = 1.308394589776343
        for delta, want_pos in [(1.0026260033391207e-08, True),
                                (1.0026260033391208e-08, False)]:
            sample = np.concatenate([u_bi, [-t_f, t_f, delta]])
            got = assert_exact_1d(sample, 4, True)
            assert bool(got > 0.0) is want_pos
            assert abs(float(got)) < 1e-35


@make_xp_test_case(stats.kstatvar)
class TestKstatVar:
    @skip_xp_backends(np_only=True, reason="exact NumPy integer reduction")
    @pytest.mark.parametrize("n, ref", [(1, 35/48), (2, 553/144)])
    def test_exact_translated_variances(self, n, ref, xp):
        x = np.array([0, 1, 2, 4], dtype=np.int64) + 2**60
        assert_equal(stats.kstatvar(x, n=n), ref)

    @skip_xp_backends(np_only=True, reason="non-contiguous axis=None dispatch")
    def test_noncontiguous_and_broadcast_axis_none(self, xp):
        base = np.arange(1, 17, dtype=np.int64).reshape(4, 4) + np.int64(2**55)
        for view in (base.T, base[:, ::2], np.broadcast_to(base[0], (4, 4))):
            _, _, _, _, v1, v2 = _exact_kstat_ref(view.ravel())
            assert int(stats.kstatvar(view, 1, axis=None).view(np.uint64)) == _rn_even_bits(
                v1, 53, -1022, 1023
            )
            assert int(stats.kstatvar(view, 2, axis=None).view(np.uint64)) == _rn_even_bits(
                v2, 53, -1022, 1023
            )

    @skip_xp_backends(np_only=True, reason="binary64 final rounding")
    def test_last_bit_negative_variance(self, xp):
        x = np.array([-1., -1., 1., 1.])
        assert_equal(stats.kstatvar(x), -8/9)

    @skip_xp_backends(np_only=True, reason="binary64 final rounding")
    @pytest.mark.parametrize("e", [16, 32, 340])
    def test_joint_rounding(self, e, xp):
        t = 2.**e
        x = np.tile([0.]*8 + [4*t]*5 + [5*t]*2, (3, 1))
        x[:, 0] = np.array([-273., 0., 273.]) * 2.**(-3*e-2)
        assert_equal(stats.kstatvar(x, n=2, axis=1), [-1., 0., 1.])
        k4 = -375/7 * t**4 if e < 256 else -np.inf
        for n, ref in enumerate([2*t, 5*t**2, 225/91 * t**3, k4], 1):
            assert_equal(stats.kstat(x, n=n, axis=1), np.full(3, ref))

    @skip_xp_backends(np_only=True, reason="mapped observations")
    def test_mapped_reductions(self, xp, tmp_path):
        path = tmp_path / "mapped"
        data = np.memmap(path, dtype=np.float64, mode="w+", shape=(8192,))
        data[:] = 1.
        data[0] += 2.**-40
        data[1] += 2.**-52
        assert_equal(stats.kstat(data, 1), np.nextafter(1., 2.))
        t = 2.**16
        data[:15] = [273.*2.**-50] + [0.]*7 + [4*t]*5 + [5*t]*2
        assert_equal(stats.kstatvar(data[:15], 2), 1.)

    @skip_xp_backends(np_only=True, reason="read-only binary64 mapping")
    @pytest.mark.parametrize("parity", [0, 1])
    def test_mapped_reflection(self, parity, xp, tmp_path):
        n, h = 8192, 2.**-52
        lo = 1. + parity*h
        hi = lo + h
        path = tmp_path / "mapped"
        data = np.memmap(path, dtype=np.float64, mode="w+", shape=(n,))
        data[:] = lo
        x = np.memmap(path, dtype=np.float64, mode="r", shape=(n,))
        view = np.asarray(x)
        assert np.shares_memory(x, view) and not x.flags.writeable
        for i, j in [(0, 3), (0, -3), (-8, 8), (0, 0), (8, -8)]:
            data[0] = lo + (n//2 + i)*h
            data[1] = lo + j*h
            data.flush()
            # The midpoint lies between lo and hi. Reflect each observation
            # without rounding lo + hi, which would move the reference.
            reflected = lo + (hi - x)
            q = Fraction(lo) + Fraction(h)*Fraction(n//2 + i + j, n)
            for row in (x, view):
                assert_equal(stats.kstat(row, 1), float(q))
            assert_equal(stats.kstat(reflected, 1), float(Fraction(lo)+Fraction(hi)-q))
            if i + j == 0:
                v = Fraction(h)**2 * ((n//2 + i)**2 + j*j - n//4) / (n-1)
                assert_equal(stats.kstat(x, 2), float(v))
                assert_equal(stats.kstat(reflected, 2), float(v))

    @skip_xp_backends(np_only=True, reason="exact multi-block accumulation")
    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_power_bin_boundaries(self, dtype, xp):
        block = 1 << 16
        # Zero block, largest exponent and smallest subnormal. Both merge
        # directions must retain the carry at each power's upper boundary.
        x = np.zeros(3*block, dtype=dtype)
        x[0], x[-1] = np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal
        for row in (x, x[::-1].copy()):
            n = len(row)
            a, b = Fraction(float(row[0])), Fraction(float(row[-1]))
            s = [a**k + b**k for k in range(1, 5)]
            d = n*s[1] - s[0]**2
            f = n**3*s[3] - 4*n*n*s[0]*s[2] + 6*n*s[0]**2*s[1] - 3*s[0]**4
            expected = [s[0]/n, d/(n*(n-1)),
                        (n*n*s[2]-3*n*s[0]*s[1]+2*s[0]**3)/(n*(n-1)*(n-2)),
                        ((n+1)*f-3*(n-1)*d*d)/(n*n*(n-1)*(n-2)*(n-3))]
            bits = np.dtype(dtype).itemsize * 8
            p, emin, emax = {16: (11, -14, 15), 32: (24, -126, 127),
                             64: (53, -1022, 1023)}[bits]
            for order, value in enumerate(expected, 1):
                got = stats.kstat(row, order)
                assert int(got.view(f"u{bits//8}")) == _rn_even_bits(value, p, emin, emax)

    @skip_xp_backends(np_only=True, reason="binary64 giant fiber exact rounding")
    def test_positive_normal_giant_rounding_fiber(self, xp):
        t = 2.0**250
        a = 2.0**200
        r = 2.0**198
        base = [a] * 8 + [a + 4.0 * t] * 5 + [a + 5.0 * t] * 2
        x = np.array([base, base, base], dtype=np.float64)
        x[0, 0] = a - r
        x[2, 0] = a + r
        assert np.all(x > 0) and np.all(np.isfinite(x))
        for j in (1, 2, 3, 4):
            vals = stats.kstat(x, j, axis=1)
            assert np.all(np.isfinite(vals))
            assert_equal(vals, np.full(3, vals[1]))
        got_v2 = stats.kstatvar(x, 2, axis=1)
        t_i, r_i = 1 << 250, 1 << 198
        v_pos = (Fraction(4 * t_i**3 * r_i, 273)
                 + Fraction(142 * t_i**2 * r_i**2, 1911)
                 - Fraction(4 * t_i * r_i**3, 105)
                 + Fraction(r_i**4, 225))
        v_neg = (Fraction(-4 * t_i**3 * r_i, 273)
                 + Fraction(142 * t_i**2 * r_i**2, 1911)
                 + Fraction(4 * t_i * r_i**3, 105)
                 + Fraction(r_i**4, 225))
        assert_equal(got_v2, [float(v_neg), 0.0, float(v_pos)])
        assert got_v2[2] - got_v2[0] > 6.97e283

    @skip_xp_backends(np_only=True, reason="exact Pearson kurtosis sign boundary")
    def test_kurtosis_sign_boundary(self, xp):
        samples = [
            np.array([-1., -1., 1., 1.]),
            np.array([-1., 0., 0., 1.]),
            np.array([-3., -3., -3., -1., 1., 3., 3., 3.]),
            np.array([-3., -3., -3., -2., 2., 3., 3., 3.]),
            np.array([-3., -3., -3., 0., 0., 3., 3., 3.]),
            np.array([0.] * 8 + [4.] * 5 + [5.] * 2),
        ]
        for arr in samples:
            xs = [Fraction(v) for v in arr.tolist()]
            n = len(xs)
            mu = sum(xs) / n
            m2 = sum((v - mu)**2 for v in xs) / n
            m4 = sum((v - mu)**4 for v in xs) / n
            c_n = Fraction(n * n - 3, (n - 1)**2)
            v_exact = Fraction(n, (n - 2) * (n - 3)) * (m4 - c_n * m2 * m2)
            assert_equal(stats.kstatvar(arr, 2), float(v_exact))

    @skip_xp_backends(np_only=True, reason="unaligned NumPy buffer views")
    @pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
    def test_unaligned_views(self, dtype, xp):
        src = np.linspace(-3.0, 7.0, 257, dtype=dtype)
        raw = bytearray(1 + src.nbytes)
        raw[1:] = src.tobytes()
        unaligned = np.frombuffer(raw, dtype=dtype, offset=1)
        assert not unaligned.flags.aligned
        for order in (1, 2, 3, 4):
            assert_equal(stats.kstat(unaligned, order), stats.kstat(src, order))
        for order in (1, 2):
            assert_equal(stats.kstatvar(unaligned, order),
                         stats.kstatvar(src, order))

    @pytest.mark.filterwarnings("ignore:invalid value encountered")  # Dask
    def test_empty_input(self, xp):
        x = xp.asarray([])
        with eager_warns(SmallSampleWarning, match=too_small_1d_not_omit, xp=xp):
            res = stats.kstatvar(x)
        xp_assert_equal(res, xp.asarray(xp.nan))

    def test_nan_input(self, xp):
        data = xp.arange(10.)
        data = xp.where(data == 6, xp.nan, data)

        xp_assert_equal(stats.kstat(data), xp.asarray(xp.nan))

    def test_bad_arg(self, xp):
        # Raise ValueError is n is not 1 or 2.
        data = xp.asarray([1])
        n = 10
        message = 'Only n=1 or n=2 supported.'
        with pytest.raises(ValueError, match=message):
            stats.kstatvar(data, n=n)

    def test_against_R_mathworld(self, xp):
        # Test against reference values computed using formulas exactly as
        # they appear at https://mathworld.wolfram.com/k-Statistic.html
        # This is *really* similar to how they appear in the implementation,
        # but that could change, and this should not.
        n = len(x_kstat)
        k2 = 12.65006954022974  # see source code in TestKstat
        k4 = -141.6682291883626

        res = stats.kstatvar(xp.asarray(x_kstat), 1)
        ref = k2 / n
        xp_assert_close(res, xp.asarray(ref))

        res = stats.kstatvar(xp.asarray(x_kstat), 2)
        # *unbiased estimator* for var(k2)
        ref = (2*k2**2*n + (n-1)*k4) / (n * (n+1))
        xp_assert_close(res, xp.asarray(ref))

    def test_large_mean(self, xp):
        # see `TestKstat.test_large_mean`
        x = xp.asarray([0., 1., 2., 4., 9.], dtype=xp.float64) + 1e15
        xp_assert_close(stats.kstatvar(x), xp.asarray(27637/300, dtype=xp.float64))


class TestPpccPlot:
    def setup_method(self):
        self.x = _old_loggamma_rvs(5, size=500, random_state=7654321) + 5

    def test_basic(self):
        N = 5
        svals, ppcc = stats.ppcc_plot(self.x, -10, 10, N=N)
        ppcc_expected = [0.21139644, 0.21384059, 0.98766719, 0.97980182,
                         0.93519298]
        assert_allclose(svals, np.linspace(-10, 10, num=N))
        assert_allclose(ppcc, ppcc_expected)

    def test_dist(self):
        # Test that we can specify distributions both by name and as objects.
        svals1, ppcc1 = stats.ppcc_plot(self.x, -10, 10, dist='tukeylambda')
        svals2, ppcc2 = stats.ppcc_plot(self.x, -10, 10,
                                        dist=stats.tukeylambda)
        assert_allclose(svals1, svals2, rtol=1e-20)
        assert_allclose(ppcc1, ppcc2, rtol=1e-20)
        # Test that 'tukeylambda' is the default dist
        svals3, ppcc3 = stats.ppcc_plot(self.x, -10, 10)
        assert_allclose(svals1, svals3, rtol=1e-20)
        assert_allclose(ppcc1, ppcc3, rtol=1e-20)

    @pytest.mark.skipif(not have_matplotlib, reason="no matplotlib")
    @pytest.mark.thread_unsafe(reason="matplotlib's pyplot state is not thread-safe")
    @pytest.mark.usefixtures("mpl_agg")
    def test_plot_kwarg(self):
        # Check with the matplotlib.pyplot module
        fig = plt.figure()
        ax = fig.add_subplot(111)
        stats.ppcc_plot(self.x, -20, 20, plot=plt)
        fig.delaxes(ax)

        # Check that a Matplotlib Axes object is accepted
        ax = fig.add_subplot(111)
        stats.ppcc_plot(self.x, -20, 20, plot=ax)
        plt.close()

    def test_invalid_inputs(self):
        # `b` has to be larger than `a`
        assert_raises(ValueError, stats.ppcc_plot, self.x, 1, 0)

        # Raise ValueError when given an invalid distribution.
        assert_raises(ValueError, stats.ppcc_plot, [1, 2, 3], 0, 1,
                      dist="plate_of_shrimp")

    def test_empty(self):
        # For consistency with probplot return for one empty array,
        # ppcc contains all zeros and svals is the same as for normal array
        # input.
        svals, ppcc = stats.ppcc_plot([], 0, 1)
        assert_allclose(svals, np.linspace(0, 1, num=80))
        assert_allclose(ppcc, np.zeros(80, dtype=float))


class TestPpccMax:
    def test_ppcc_max_bad_arg(self):
        # Raise ValueError when given an invalid distribution.
        data = [1]
        assert_raises(ValueError, stats.ppcc_max, data, dist="plate_of_shrimp")

    def test_ppcc_max_basic(self):
        x = stats.tukeylambda.rvs(-0.7, loc=2, scale=0.5, size=10000,
                                  random_state=1234567) + 1e4
        assert_almost_equal(stats.ppcc_max(x), -0.71215366521264145, decimal=7)

    def test_dist(self):
        x = stats.tukeylambda.rvs(-0.7, loc=2, scale=0.5, size=10000,
                                  random_state=1234567) + 1e4

        # Test that we can specify distributions both by name and as objects.
        max1 = stats.ppcc_max(x, dist='tukeylambda')
        max2 = stats.ppcc_max(x, dist=stats.tukeylambda)
        assert_almost_equal(max1, -0.71215366521264145, decimal=5)
        assert_almost_equal(max2, -0.71215366521264145, decimal=5)

        # Test that 'tukeylambda' is the default dist
        max3 = stats.ppcc_max(x)
        assert_almost_equal(max3, -0.71215366521264145, decimal=5)

    def test_brack(self):
        x = stats.tukeylambda.rvs(-0.7, loc=2, scale=0.5, size=10000,
                                  random_state=1234567) + 1e4
        assert_raises(ValueError, stats.ppcc_max, x, brack=(0.0, 1.0, 0.5))

        assert_almost_equal(stats.ppcc_max(x, brack=(0, 1)),
                            -0.71215366521264145, decimal=7)

        assert_almost_equal(stats.ppcc_max(x, brack=(-2, 2)),
                            -0.71215366521264145, decimal=7)


@make_xp_test_case(stats.boxcox_llf)
class TestBoxcox_llf:

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_basic(self, dtype, xp):
        dt = getattr(xp, dtype)
        x = stats.norm.rvs(size=10000, loc=10, random_state=54321)
        lmbda = 1
        llf = stats.boxcox_llf(lmbda, xp.asarray(x, dtype=dt))
        llf_expected = -x.size / 2. * np.log(np.sum(x.std()**2))
        xp_assert_close(llf, xp.asarray(llf_expected, dtype=dt))

    @skip_xp_backends(np_only=True,
                      reason='array-likes only accepted for NumPy backend.')
    def test_array_like(self, xp):
        x = stats.norm.rvs(size=100, loc=10, random_state=54321)
        lmbda = 1
        llf = stats.boxcox_llf(lmbda, x)
        llf2 = stats.boxcox_llf(lmbda, list(x))
        xp_assert_close(llf, llf2, rtol=1e-12)

    def test_2d_input(self, xp):
        # Note: boxcox_llf() was already working with 2-D input (sort of), so
        # keep it like that.  boxcox() doesn't work with 2-D input though, due
        # to brent() returning a scalar.
        x = stats.norm.rvs(size=100, loc=10, random_state=54321)
        lmbda = 1
        llf = stats.boxcox_llf(lmbda, x)
        llf2 = stats.boxcox_llf(lmbda, np.vstack([x, x]).T)
        xp_assert_close(xp.asarray([llf, llf]), xp.asarray(llf2), rtol=1e-12)

    def test_empty(self, xp):
        message = "One or more sample arguments is too small..."
        with eager_warns(SmallSampleWarning, match=message, xp=xp):
            assert xp.isnan(xp.asarray(stats.boxcox_llf(1, xp.asarray([]))))

    def test_gh_6873(self, xp):
        # Regression test for gh-6873.
        # This example was taken from gh-7534, a duplicate of gh-6873.
        data = xp.asarray([198.0, 233.0, 233.0, 392.0])
        llf = stats.boxcox_llf(-8, data)
        # The expected value was computed with mpmath.
        xp_assert_close(llf, xp.asarray(-17.93934208579061))

    def test_instability_gh20021(self, xp):
        data = xp.asarray([2003, 1950, 1997, 2000, 2009], dtype=xp.float64)
        llf = stats.boxcox_llf(1e-8, data)
        # The expected value was computed with mpsci, set mpmath.mp.dps=100
        # expect float64 output for integer input
        xp_assert_close(llf, xp.asarray(-15.32401272869016598, dtype=xp.float64),
                        rtol=5e-7)  # bumped tolerance from 1e-7 for Accelerate

    def test_axis(self, xp):
        data = xp.asarray([[100, 200], [300, 400]])
        llf_axis_0 = stats.boxcox_llf(1, data, axis=0)
        llf_0 = xp.stack([
            stats.boxcox_llf(1, data[:, 0]),
            stats.boxcox_llf(1, data[:, 1]),
        ])
        xp_assert_close(llf_axis_0, llf_0)
        llf_axis_1 = stats.boxcox_llf(1, data, axis=1)
        llf_1 = xp.stack([
            stats.boxcox_llf(1, data[0, :]),
            stats.boxcox_llf(1, data[1, :]),
        ])
        xp_assert_close(llf_axis_1, llf_1)


# This is the data from GitHub user Qukaiyi, given as an example
# of a data set that caused boxcox to fail.
_boxcox_data = [
    15957, 112079, 1039553, 711775, 173111, 307382, 183155, 53366, 760875,
    207500, 160045, 473714, 40194, 440319, 133261, 265444, 155590, 36660,
    904939, 55108, 138391, 339146, 458053, 63324, 1377727, 1342632, 41575,
    68685, 172755, 63323, 368161, 199695, 538214, 167760, 388610, 398855,
    1001873, 364591, 1320518, 194060, 194324, 2318551, 196114, 64225, 272000,
    198668, 123585, 86420, 1925556, 695798, 88664, 46199, 759135, 28051,
    345094, 1977752, 51778, 82746, 638126, 2560910, 45830, 140576, 1603787,
    57371, 548730, 5343629, 2298913, 998813, 2156812, 423966, 68350, 145237,
    131935, 1600305, 342359, 111398, 1409144, 281007, 60314, 242004, 113418,
    246211, 61940, 95858, 957805, 40909, 307955, 174159, 124278, 241193,
    872614, 304180, 146719, 64361, 87478, 509360, 167169, 933479, 620561,
    483333, 97416, 143518, 286905, 597837, 2556043, 89065, 69944, 196858,
    88883, 49379, 916265, 1527392, 626954, 54415, 89013, 2883386, 106096,
    402697, 45578, 349852, 140379, 34648, 757343, 1305442, 2054757, 121232,
    606048, 101492, 51426, 1820833, 83412, 136349, 1379924, 505977, 1303486,
    95853, 146451, 285422, 2205423, 259020, 45864, 684547, 182014, 784334,
    174793, 563068, 170745, 1195531, 63337, 71833, 199978, 2330904, 227335,
    898280, 75294, 2011361, 116771, 157489, 807147, 1321443, 1148635, 2456524,
    81839, 1228251, 97488, 1051892, 75397, 3009923, 2732230, 90923, 39735,
    132433, 225033, 337555, 1204092, 686588, 1062402, 40362, 1361829, 1497217,
    150074, 551459, 2019128, 39581, 45349, 1117187, 87845, 1877288, 164448,
    10338362, 24942, 64737, 769946, 2469124, 2366997, 259124, 2667585, 29175,
    56250, 74450, 96697, 5920978, 838375, 225914, 119494, 206004, 430907,
    244083, 219495, 322239, 407426, 618748, 2087536, 2242124, 4736149, 124624,
    406305, 240921, 2675273, 4425340, 821457, 578467, 28040, 348943, 48795,
    145531, 52110, 1645730, 1768364, 348363, 85042, 2673847, 81935, 169075,
    367733, 135474, 383327, 1207018, 93481, 5934183, 352190, 636533, 145870,
    55659, 146215, 73191, 248681, 376907, 1606620, 169381, 81164, 246390,
    236093, 885778, 335969, 49266, 381430, 307437, 350077, 34346, 49340,
    84715, 527120, 40163, 46898, 4609439, 617038, 2239574, 159905, 118337,
    120357, 430778, 3799158, 3516745, 54198, 2970796, 729239, 97848, 6317375,
    887345, 58198, 88111, 867595, 210136, 1572103, 1420760, 574046, 845988,
    509743, 397927, 1119016, 189955, 3883644, 291051, 126467, 1239907, 2556229,
    411058, 657444, 2025234, 1211368, 93151, 577594, 4842264, 1531713, 305084,
    479251, 20591, 1466166, 137417, 897756, 594767, 3606337, 32844, 82426,
    1294831, 57174, 290167, 322066, 813146, 5671804, 4425684, 895607, 450598,
    1048958, 232844, 56871, 46113, 70366, 701618, 97739, 157113, 865047,
    194810, 1501615, 1765727, 38125, 2733376, 40642, 437590, 127337, 106310,
    4167579, 665303, 809250, 1210317, 45750, 1853687, 348954, 156786, 90793,
    1885504, 281501, 3902273, 359546, 797540, 623508, 3672775, 55330, 648221,
    266831, 90030, 7118372, 735521, 1009925, 283901, 806005, 2434897, 94321,
    309571, 4213597, 2213280, 120339, 64403, 8155209, 1686948, 4327743,
    1868312, 135670, 3189615, 1569446, 706058, 58056, 2438625, 520619, 105201,
    141961, 179990, 1351440, 3148662, 2804457, 2760144, 70775, 33807, 1926518,
    2362142, 186761, 240941, 97860, 1040429, 1431035, 78892, 484039, 57845,
    724126, 3166209, 175913, 159211, 1182095, 86734, 1921472, 513546, 326016,
    1891609
]


class TransformTest:
    def test_nan_policy(self):
        transform = getattr(stats, self.transform)
        normmax = getattr(stats, f"{self.transform}_normmax")
        special_transform = getattr(special, self.transform, _yeojohnson_transform)

        rng = np.random.default_rng(5908294582456923546)
        x = rng.random(10)
        x[3] = np.nan

        # lmb provided
        lmb = 1.0

        with pytest.raises(ValueError, match="The input contains nan values"):
            transform(x, lmb, nan_policy='raise')

        res = transform(x, lmb, nan_policy='propagate')
        np.testing.assert_allclose(res, special_transform(x, 1.))

        res = transform(x, lmb, nan_policy='omit')
        np.testing.assert_allclose(res, transform(x, lmb, nan_policy='propagate'))

        # lmb not provided
        with pytest.raises(ValueError, match="The input contains nan values"):
            transform(x, nan_policy='raise')

        res = transform(x, nan_policy='propagate')
        np.testing.assert_equal(res[0], special_transform(x, np.nan))
        np.testing.assert_equal(res[1], np.nan)

        kwarg = {'method': 'mle'} if transform == stats.boxcox else {}
        res = transform(x, nan_policy='omit')
        lmb = normmax(x, nan_policy='omit', **kwarg)
        ref = transform(x, lmb)
        np.testing.assert_allclose(res[0], ref)
        np.testing.assert_allclose(res[1], lmb)


class TestBoxcox(TransformTest):
    transform = 'boxcox'

    def test_fixed_lmbda(self):
        x = _old_loggamma_rvs(5, size=50, random_state=12345) + 5
        xt = stats.boxcox(x, lmbda=1)
        assert_allclose(xt, x - 1)
        xt = stats.boxcox(x, lmbda=-1)
        assert_allclose(xt, 1 - 1/x)

        xt = stats.boxcox(x, lmbda=0)
        assert_allclose(xt, np.log(x))

        # Also test that array_like input works
        xt = stats.boxcox(list(x), lmbda=0)
        assert_allclose(xt, np.log(x))

        # test that constant input is accepted; see gh-12225
        xt = stats.boxcox(np.ones(10), 2)
        assert_equal(xt, np.zeros(10))

    def test_lmbda_None(self):
        # Start from normal rv's, do inverse transform to check that
        # optimization function gets close to the right answer.
        lmbda = 2.5
        x = stats.norm.rvs(loc=10, size=50000, random_state=1245)
        x_inv = (x * lmbda + 1)**(-lmbda)
        xt, maxlog = stats.boxcox(x_inv)

        assert_almost_equal(maxlog, -1 / lmbda, decimal=2)

    def test_alpha(self):
        rng = np.random.RandomState(1234)
        x = _old_loggamma_rvs(5, size=50, random_state=rng) + 5

        # Some regular values for alpha, on a small sample size
        _, _, interval = stats.boxcox(x, alpha=0.75)
        assert_allclose(interval, [4.004485780226041, 5.138756355035744])
        _, _, interval = stats.boxcox(x, alpha=0.05)
        assert_allclose(interval, [1.2138178554857557, 8.209033272375663])

        # Try some extreme values, see we don't hit the N=500 limit
        x = _old_loggamma_rvs(7, size=500, random_state=rng) + 15
        _, _, interval = stats.boxcox(x, alpha=0.001)
        assert_allclose(interval, [0.3988867, 11.40553131])
        _, _, interval = stats.boxcox(x, alpha=0.999)
        assert_allclose(interval, [5.83316246, 5.83735292])

    def test_boxcox_bad_arg(self):
        # Raise ValueError if any data value is negative.
        x = np.array([-1, 2])
        assert_raises(ValueError, stats.boxcox, x)
        # Raise ValueError if data is constant.
        assert_raises(ValueError, stats.boxcox, np.array([1]))
        # Raise ValueError if data is not 1-dimensional.
        assert_raises(ValueError, stats.boxcox, np.array([[1], [2]]))

    def test_empty(self):
        assert_(stats.boxcox([]).shape == (0,))

    def test_gh_6873(self):
        # Regression test for gh-6873.
        y, lam = stats.boxcox(_boxcox_data)
        # The expected value of lam was computed with the function
        # powerTransform in the R library 'car'.  I trust that value
        # to only about five significant digits.
        assert_allclose(lam, -0.051654, rtol=1e-5)

    @pytest.mark.parametrize("bounds", [(-1, 1), (1.1, 2), (-2, -1.1)])
    def test_bounded_optimizer_within_bounds(self, bounds):
        # Define custom optimizer with bounds.
        def optimizer(fun):
            return optimize.minimize_scalar(fun, bounds=bounds,
                                            method="bounded")

        _, lmbda = stats.boxcox(_boxcox_data, lmbda=None, optimizer=optimizer)
        assert bounds[0] < lmbda < bounds[1]

    def test_bounded_optimizer_against_unbounded_optimizer(self):
        # Test whether setting bounds on optimizer excludes solution from
        # unbounded optimizer.

        # Get unbounded solution.
        _, lmbda = stats.boxcox(_boxcox_data, lmbda=None)

        # Set tolerance and bounds around solution.
        bounds = (lmbda + 0.1, lmbda + 1)
        options = {'xatol': 1e-12}

        def optimizer(fun):
            return optimize.minimize_scalar(fun, bounds=bounds,
                                            method="bounded", options=options)

        # Check bounded solution. Lower bound should be active.
        _, lmbda_bounded = stats.boxcox(_boxcox_data, lmbda=None,
                                        optimizer=optimizer)
        assert lmbda_bounded != lmbda
        assert_allclose(lmbda_bounded, bounds[0])

    @pytest.mark.parametrize("optimizer", ["str", (1, 2), 0.1])
    def test_bad_optimizer_type_raises_error(self, optimizer):
        # Check if error is raised if string, tuple or float is passed
        with pytest.raises(ValueError, match="`optimizer` must be a callable"):
            stats.boxcox(_boxcox_data, lmbda=None, optimizer=optimizer)

    def test_bad_optimizer_value_raises_error(self):
        # Check if error is raised if `optimizer` function does not return
        # `OptimizeResult` object

        # Define test function that always returns 1
        def optimizer(fun):
            return 1

        message = "return an object containing the optimal `lmbda`"
        with pytest.raises(ValueError, match=message):
            stats.boxcox(_boxcox_data, lmbda=None, optimizer=optimizer)

    @pytest.mark.parametrize(
            "bad_x", [np.array([1, -42, 12345.6]), np.array([np.inf, 42, 1])]
        )
    def test_negative_x_value_raises_error(self, bad_x):
        """Test boxcox_normmax raises ValueError if x contains non-positive values."""
        message = "only positive, finite, real numbers"
        with pytest.raises(ValueError, match=message):
            stats.boxcox_normmax(bad_x)

    @pytest.mark.parametrize('x', [
        # Attempt to trigger overflow in power expressions.
        np.array([2003.0, 1950.0, 1997.0, 2000.0, 2009.0,
                  2009.0, 1980.0, 1999.0, 2007.0, 1991.0]),
        # Attempt to trigger overflow with a large optimal lambda.
        np.array([2003.0, 1950.0, 1997.0, 2000.0, 2009.0]),
        # Attempt to trigger overflow with large data.
        np.array([2003.0e200, 1950.0e200, 1997.0e200, 2000.0e200, 2009.0e200])
    ])
    def test_overflow(self, x):
        with pytest.warns(UserWarning, match="The optimal lambda is"):
            xt_bc, lam_bc = stats.boxcox(x)
            assert np.all(np.isfinite(xt_bc))

    def test_confidence_interval_nan_policy(self):
        # other outputs with `nan_policy` tested in superclass
        rng = np.random.default_rng(5908294582456923546)
        x = rng.random(10)
        x[3] = np.nan
        alpha = 0.5

        with pytest.raises(ValueError, match="The input contains nan values"):
            stats.boxcox(x, alpha=alpha, nan_policy='raise')

        res = stats.boxcox(x, alpha=alpha, nan_policy='propagate')[2]
        np.testing.assert_equal(res, (np.nan, np.nan))

        res = stats.boxcox(x, alpha=alpha, nan_policy='omit')[2]
        ref = stats.boxcox(x[~np.isnan(x)], alpha=alpha)[2]
        np.testing.assert_allclose(res, ref)


class NormmaxTest:
    def test_nan_policy(self):
        transform_normmax = getattr(stats, self.transform_normmax)
        rng = np.random.default_rng(5908294582456923546)
        x = rng.random(10)
        x[3] = np.nan

        with pytest.raises(ValueError, match="The input contains nan values"):
            transform_normmax(x, nan_policy='raise')

        res = transform_normmax(x, nan_policy='propagate')
        np.testing.assert_equal(res, np.nan)

        res = transform_normmax(x, nan_policy='omit')
        ref = transform_normmax(x[~np.isnan(x)])
        np.testing.assert_allclose(res, ref, rtol=2e-7)


class TestBoxcoxNormmax(NormmaxTest):
    transform_normmax = 'boxcox_normmax'

    def setup_method(self):
        self.x = _old_loggamma_rvs(5, size=50, random_state=12345) + 5

    def test_pearsonr(self):
        maxlog = stats.boxcox_normmax(self.x)
        assert_allclose(maxlog, 1.804465, rtol=1e-6)

    def test_mle(self):
        maxlog = stats.boxcox_normmax(self.x, method='mle')
        assert_allclose(maxlog, 1.758101, rtol=1e-6)

        # Check that boxcox() uses 'mle'
        _, maxlog_boxcox = stats.boxcox(self.x)
        assert_allclose(maxlog_boxcox, maxlog)

    def test_all(self):
        maxlog_all = stats.boxcox_normmax(self.x, method='all')
        assert_allclose(maxlog_all, [1.804465, 1.758101], rtol=1e-6)

    @pytest.mark.parametrize("method", ["mle", "pearsonr", "all"])
    @pytest.mark.parametrize("bounds", [(-1, 1), (1.1, 2), (-2, -1.1)])
    def test_bounded_optimizer_within_bounds(self, method, bounds):

        def optimizer(fun):
            return optimize.minimize_scalar(fun, bounds=bounds,
                                            method="bounded")

        maxlog = stats.boxcox_normmax(self.x, method=method,
                                      optimizer=optimizer)
        assert np.all(bounds[0] < maxlog)
        assert np.all(maxlog < bounds[1])

    @pytest.mark.slow
    def test_user_defined_optimizer(self):
        # tests an optimizer that is not based on scipy.optimize.minimize
        lmbda = stats.boxcox_normmax(self.x)
        lmbda_rounded = np.round(lmbda, 5)
        lmbda_range = np.linspace(lmbda_rounded-0.01, lmbda_rounded+0.01, 1001)

        class MyResult:
            pass

        def optimizer(fun):
            # brute force minimum over the range
            objs = []
            for lmbda in lmbda_range:
                objs.append(fun(lmbda))
            res = MyResult()
            res.x = lmbda_range[np.argmin(objs)]
            return res

        lmbda2 = stats.boxcox_normmax(self.x, optimizer=optimizer)
        assert lmbda2 != lmbda                 # not identical
        assert_allclose(lmbda2, lmbda, 1e-5)   # but as close as it should be

    def test_user_defined_optimizer_and_brack_raises_error(self):
        optimizer = optimize.minimize_scalar

        # Using default `brack=None` with user-defined `optimizer` works as
        # expected.
        stats.boxcox_normmax(self.x, brack=None, optimizer=optimizer)

        # Using user-defined `brack` with user-defined `optimizer` is expected
        # to throw an error. Instead, users should specify
        # optimizer-specific parameters in the optimizer function itself.
        with pytest.raises(ValueError, match="`brack` must be None if "
                                             "`optimizer` is given"):

            stats.boxcox_normmax(self.x, brack=(-2.0, 2.0),
                                 optimizer=optimizer)

    @pytest.mark.parametrize(
        'x', ([2003.0, 1950.0, 1997.0, 2000.0, 2009.0],
              [0.50000471, 0.50004979, 0.50005902, 0.50009312, 0.50001632]))
    def test_overflow(self, x):
        message = "The optimal lambda is..."
        with pytest.warns(UserWarning, match=message):
            lmbda = stats.boxcox_normmax(x, method='mle')
        assert np.isfinite(special.boxcox(x, lmbda)).all()
        # 10000 is safety factor used in boxcox_normmax
        ymax = np.finfo(np.float64).max / 10000
        x_treme = np.max(x) if lmbda > 0 else np.min(x)
        y_extreme = special.boxcox(x_treme, lmbda)
        assert_allclose(y_extreme, ymax * np.sign(lmbda))

    def test_negative_ymax(self):
        with pytest.raises(ValueError, match="`ymax` must be strictly positive"):
            stats.boxcox_normmax(self.x, ymax=-1)

    @pytest.mark.parametrize("x", [
        # positive overflow in float64
        np.array([2003.0, 1950.0, 1997.0, 2000.0, 2009.0],
                 dtype=np.float64),
        # negative overflow in float64
        np.array([0.50000471, 0.50004979, 0.50005902, 0.50009312, 0.50001632],
                 dtype=np.float64),
        # positive overflow in float32
        np.array([200.3, 195.0, 199.7, 200.0, 200.9],
                 dtype=np.float32),
        # negative overflow in float32
        np.array([2e-30, 1e-30, 1e-30, 1e-30, 1e-30, 1e-30],
                 dtype=np.float32),
    ])
    @pytest.mark.parametrize("ymax", [1e10, 1e30, None])
    # TODO: add method "pearsonr" after fix overflow issue
    @pytest.mark.parametrize("method", ["mle"])
    def test_user_defined_ymax_input_float64_32(self, x, ymax, method):
        # Test the maximum of the transformed data close to ymax
        with pytest.warns(UserWarning, match="The optimal lambda is"):
            kwarg = {'ymax': ymax} if ymax is not None else {}
            lmb = stats.boxcox_normmax(x, method=method, **kwarg)
            x_treme = [np.min(x), np.max(x)]
            ymax_res = max(abs(stats.boxcox(x_treme, lmb)))
            if ymax is None:
                # 10000 is safety factor used in boxcox_normmax
                ymax = np.finfo(x.dtype).max / 10000
            assert_allclose(ymax, ymax_res, rtol=1e-5)

    @pytest.mark.parametrize("x", [
        # positive overflow in float32 but not float64
        [200.3, 195.0, 199.7, 200.0, 200.9],
        # negative overflow in float32 but not float64
        [2e-30, 1e-30, 1e-30, 1e-30, 1e-30, 1e-30],
    ])
    # TODO: add method "pearsonr" after fix overflow issue
    @pytest.mark.parametrize("method", ["mle"])
    def test_user_defined_ymax_inf(self, x, method):
        x_32 = np.asarray(x, dtype=np.float32)
        x_64 = np.asarray(x, dtype=np.float64)

        # assert overflow with float32 but not float64
        with pytest.warns(UserWarning, match="The optimal lambda is"):
            stats.boxcox_normmax(x_32, method=method)
        stats.boxcox_normmax(x_64, method=method)

        # compute the true optimal lambda then compare them
        lmb_32 = stats.boxcox_normmax(x_32, ymax=np.inf, method=method)
        lmb_64 = stats.boxcox_normmax(x_64, ymax=np.inf, method=method)
        assert_allclose(lmb_32, lmb_64, rtol=1e-2)

    def test_nan_policy_all(self):
        # `nan_policy` with other `method`s tested in superclass
        rng = np.random.default_rng(5908294582456923546)
        x = rng.random(10)
        x[3] = np.nan

        with pytest.raises(ValueError, match="The input contains nan values"):
            stats.boxcox_normmax(x, method='all', nan_policy='raise')

        res = stats.boxcox_normmax(x, method='all', nan_policy='propagate')
        np.testing.assert_equal(res, (np.nan, np.nan))

        res = stats.boxcox_normmax(x, method='all', nan_policy='omit')
        ref = stats.boxcox_normmax(x[~np.isnan(x)], method='all')
        np.testing.assert_allclose(res, ref, rtol=2e-7)


class TestBoxcoxNormplot:
    def setup_method(self):
        self.x = _old_loggamma_rvs(5, size=500, random_state=7654321) + 5

    def test_basic(self):
        N = 5
        lmbdas, ppcc = stats.boxcox_normplot(self.x, -10, 10, N=N)
        ppcc_expected = [0.57783375, 0.83610988, 0.97524311, 0.99756057,
                         0.95843297]
        assert_allclose(lmbdas, np.linspace(-10, 10, num=N))
        assert_allclose(ppcc, ppcc_expected)

    @pytest.mark.skipif(not have_matplotlib, reason="no matplotlib")
    @pytest.mark.thread_unsafe(reason="matplotlib's pyplot state is not thread-safe")
    @pytest.mark.usefixtures("mpl_agg")
    def test_plot_kwarg(self):
        # Check with the matplotlib.pyplot module
        fig = plt.figure()
        ax = fig.add_subplot(111)
        stats.boxcox_normplot(self.x, -20, 20, plot=plt)
        fig.delaxes(ax)

        # Check that a Matplotlib Axes object is accepted
        ax = fig.add_subplot(111)
        stats.boxcox_normplot(self.x, -20, 20, plot=ax)
        plt.close()

    def test_invalid_inputs(self):
        # `lb` has to be larger than `la`
        assert_raises(ValueError, stats.boxcox_normplot, self.x, 1, 0)
        # `x` can not contain negative values
        assert_raises(ValueError, stats.boxcox_normplot, [-1, 1], 0, 1)

    def test_empty(self):
        assert_(stats.boxcox_normplot([], 0, 1).size == 0)


@make_xp_test_case(stats.yeojohnson_llf)
class TestYeojohnson_llf:

    def test_array_like(self):
        x = stats.norm.rvs(size=100, loc=0, random_state=54321)
        lmbda = 1
        llf = stats.yeojohnson_llf(lmbda, x)
        llf2 = stats.yeojohnson_llf(lmbda, list(x))
        assert_allclose(llf, llf2, rtol=1e-12)

    def test_2d_input(self, xp):
        x = stats.norm.rvs(size=100, loc=10, random_state=54321)
        x = xp.asarray(x)
        lmbda = 1
        ref = stats.yeojohnson_llf(lmbda, x)
        res = stats.yeojohnson_llf(lmbda, xp.stack([x, x]).T)
        xp_assert_close(res, xp.stack((ref, ref)), rtol=1e-12)

    def test_empty(self, xp):
        message = "One or more sample arguments is too small..."
        with eager_warns(SmallSampleWarning, match=message, xp=xp):
            assert xp.isnan(stats.yeojohnson_llf(1, xp.asarray([])))

    @skip_xp_backends('jax.numpy', reason="JIT can't special-case for all >0 / <0")
    def test_gh24172(self, xp):
        # Test all negative and all positive data
        data = xp.asarray([10, 10, 10, 9.9], dtype=xp.float64)
        # The expected value was computed with mpsci, set mpmath.mp.dps=100
        # 1. Test precision loss
        xp_assert_close(stats.yeojohnson_llf(-14, data),
                        xp.asarray(12.418595783381280, dtype=xp.float64), rtol=1e-7)
        xp_assert_close(stats.yeojohnson_llf(16, -data),
                        xp.asarray(12.418595783381280, dtype=xp.float64), rtol=1e-7)
        # 2. Test overflow
        xp_assert_close(stats.yeojohnson_llf(-20, data),
                        xp.asarray(12.360966379200528, dtype=xp.float64), rtol=1e-7)
        xp_assert_close(stats.yeojohnson_llf(20, -data),
                        xp.asarray(12.380287243698629, dtype=xp.float64), rtol=1e-7)

    @pytest.mark.parametrize("lmb, ref",
                             [(-1.,  6.757930444097559),
                              (0., 11.90755408530727),
                              (1., 14.179952211901629),
                              (2., 13.040657538043835)])
    def test_against_reference(self, lmb, ref, xp):
        # Reference values generated with mpsci, e.g.
        # import numpy as np
        # from mpmath import mp
        # from mpsci.stats import yeojohnson_llf
        # mp.dps = 100
        # rng = np.random.default_rng(78435782834992002)
        # x = rng.uniform(-1, 1, size=25)
        # float(yeojohnson_llf(-1, x))  # 6.757930444097559
        rng = np.random.default_rng(78435782834992002)
        x = rng.uniform(-1, 1, size=25)
        res = stats.yeojohnson_llf(lmb, xp.asarray(x.tolist()))
        xp_assert_close(res, xp.asarray(ref))


class TestYeojohnson(TransformTest):
    transform = 'yeojohnson'

    def test_fixed_lmbda(self):
        rng = np.random.RandomState(12345)

        # Test positive input
        x = _old_loggamma_rvs(5, size=50, random_state=rng) + 5
        assert np.all(x > 0)
        xt = stats.yeojohnson(x, lmbda=1)
        assert_allclose(xt, x)
        xt = stats.yeojohnson(x, lmbda=-1)
        assert_allclose(xt, 1 - 1 / (x + 1))
        xt = stats.yeojohnson(x, lmbda=0)
        assert_allclose(xt, np.log(x + 1))
        xt = stats.yeojohnson(x, lmbda=1)
        assert_allclose(xt, x)

        # Test negative input
        x = _old_loggamma_rvs(5, size=50, random_state=rng) - 5
        assert np.all(x < 0)
        xt = stats.yeojohnson(x, lmbda=2)
        assert_allclose(xt, -np.log(-x + 1))
        xt = stats.yeojohnson(x, lmbda=1)
        assert_allclose(xt, x)
        xt = stats.yeojohnson(x, lmbda=3)
        assert_allclose(xt, 1 / (-x + 1) - 1)

        # test both positive and negative input
        x = _old_loggamma_rvs(5, size=50, random_state=rng) - 2
        assert not np.all(x < 0)
        assert not np.all(x >= 0)
        pos = x >= 0
        xt = stats.yeojohnson(x, lmbda=1)
        assert_allclose(xt[pos], x[pos])
        xt = stats.yeojohnson(x, lmbda=-1)
        assert_allclose(xt[pos], 1 - 1 / (x[pos] + 1))
        xt = stats.yeojohnson(x, lmbda=0)
        assert_allclose(xt[pos], np.log(x[pos] + 1))
        xt = stats.yeojohnson(x, lmbda=1)
        assert_allclose(xt[pos], x[pos])

        neg = ~pos
        xt = stats.yeojohnson(x, lmbda=2)
        assert_allclose(xt[neg], -np.log(-x[neg] + 1))
        xt = stats.yeojohnson(x, lmbda=1)
        assert_allclose(xt[neg], x[neg])
        xt = stats.yeojohnson(x, lmbda=3)
        assert_allclose(xt[neg], 1 / (-x[neg] + 1) - 1)

    @pytest.mark.parametrize('lmbda', [0, .1, .5, 2])
    def test_lmbda_None(self, lmbda):
        # Start from normal rv's, do inverse transform to check that
        # optimization function gets close to the right answer.

        def _inverse_transform(x, lmbda):
            x_inv = np.zeros(x.shape, dtype=x.dtype)
            pos = x >= 0

            # when x >= 0
            if abs(lmbda) < np.spacing(1.):
                x_inv[pos] = np.exp(x[pos]) - 1
            else:  # lmbda != 0
                x_inv[pos] = np.power(x[pos] * lmbda + 1, 1 / lmbda) - 1

            # when x < 0
            if abs(lmbda - 2) > np.spacing(1.):
                x_inv[~pos] = 1 - np.power(-(2 - lmbda) * x[~pos] + 1,
                                           1 / (2 - lmbda))
            else:  # lmbda == 2
                x_inv[~pos] = 1 - np.exp(-x[~pos])

            return x_inv

        n_samples = 20000
        rng = np.random.RandomState(1234567)
        x = rng.normal(loc=0, scale=1, size=(n_samples))

        x_inv = _inverse_transform(x, lmbda)
        xt, maxlog = stats.yeojohnson(x_inv)

        assert_allclose(maxlog, lmbda, atol=1e-2)

        assert_almost_equal(0, np.linalg.norm(x - xt) / n_samples, decimal=2)
        assert_almost_equal(0, xt.mean(), decimal=1)
        assert_almost_equal(1, xt.std(), decimal=1)

    def test_empty(self):
        assert_(stats.yeojohnson([]).shape == (0,))

    def test_array_like(self):
        x = stats.norm.rvs(size=100, loc=0, random_state=54321)
        xt1, _ = stats.yeojohnson(x)
        xt2, _ = stats.yeojohnson(list(x))
        assert_allclose(xt1, xt2, rtol=1e-12)

    @pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
    def test_input_dtype_complex(self, dtype):
        x = np.arange(6, dtype=dtype)
        err_msg = ('Yeo-Johnson transformation is not defined for complex '
                   'numbers.')
        with pytest.raises(ValueError, match=err_msg):
            stats.yeojohnson(x)

    @pytest.mark.parametrize('dtype', [np.int8, np.uint8, np.int16, np.int32])
    def test_input_dtype_integer(self, dtype):
        x_int = np.arange(8, dtype=dtype)
        x_float = np.arange(8, dtype=np.float64)
        xt_int, lmbda_int = stats.yeojohnson(x_int)
        xt_float, lmbda_float = stats.yeojohnson(x_float)
        assert_allclose(xt_int, xt_float, rtol=1e-7)
        assert_allclose(lmbda_int, lmbda_float, rtol=1e-7)

    def test_input_high_variance(self):
        # non-regression test for gh-10821
        x = np.array([3251637.22, 620695.44, 11642969.00, 2223468.22,
                      85307500.00, 16494389.89, 917215.88, 11642969.00,
                      2145773.87, 4962000.00, 620695.44, 651234.50,
                      1907876.71, 4053297.88, 3251637.22, 3259103.08,
                      9547969.00, 20631286.23, 12807072.08, 2383819.84,
                      90114500.00, 17209575.46, 12852969.00, 2414609.99,
                      2170368.23])
        xt_yeo, lam_yeo = stats.yeojohnson(x)
        xt_box, lam_box = stats.boxcox(x + 1)
        assert_allclose(xt_yeo, xt_box, rtol=1e-6)
        assert_allclose(lam_yeo, lam_box, rtol=1e-6)

    @pytest.mark.parametrize('x', [
        np.array([1.0, float("inf"), 2.0]),
        np.array([1.0, -float("inf"), 2.0]),
        np.array([-1.0, float("inf"), -float("inf"), 1.0])
    ])
    def test_nonfinite_input(self, x):
        with pytest.raises(ValueError, match='Yeo-Johnson input must be finite'):
            xt_yeo, lam_yeo = stats.yeojohnson(x)

    @pytest.mark.parametrize('x', [
        # Attempt to trigger overflow in power expressions.
        np.array([2003.0, 1950.0, 1997.0, 2000.0, 2009.0,
                  2009.0, 1980.0, 1999.0, 2007.0, 1991.0]),
        # Attempt to trigger overflow with a large optimal lambda.
        np.array([2003.0, 1950.0, 1997.0, 2000.0, 2009.0]),
        # Attempt to trigger overflow with large data.
        np.array([2003.0e200, 1950.0e200, 1997.0e200, 2000.0e200, 2009.0e200])
    ])
    def test_overflow(self, x):
        # non-regression test for gh-18389

        def optimizer(fun, lam_yeo):
            out = optimize.fminbound(fun, -lam_yeo, lam_yeo, xtol=1.48e-08)
            result = optimize.OptimizeResult()
            result.x = out
            return result

        with np.errstate(all="raise"):
            xt_yeo, lam_yeo = stats.yeojohnson(x)
            xt_box, lam_box = stats.boxcox(
                x + 1, optimizer=partial(optimizer, lam_yeo=lam_yeo))
            assert np.isfinite(np.var(xt_yeo))
            assert np.isfinite(np.var(xt_box))
            assert_allclose(lam_yeo, lam_box, rtol=1e-6)
            assert_allclose(xt_yeo, xt_box, rtol=1e-4)

    @pytest.mark.parametrize('x', [
        np.array([2003.0, 1950.0, 1997.0, 2000.0, 2009.0,
                  2009.0, 1980.0, 1999.0, 2007.0, 1991.0]),
        np.array([2003.0, 1950.0, 1997.0, 2000.0, 2009.0])
    ])
    @pytest.mark.parametrize('scale', [1, 1e-12, 1e-32, 1e-150, 1e32, 1e200])
    @pytest.mark.parametrize('sign', [1, -1])
    def test_overflow_underflow_signed_data(self, x, scale, sign):
        # non-regression test for gh-18389
        with np.errstate(all="raise"):
            xt_yeo, lam_yeo = stats.yeojohnson(sign * x * scale)
            assert np.all(np.sign(sign * x) == np.sign(xt_yeo))
            assert np.isfinite(lam_yeo)
            assert np.isfinite(np.var(xt_yeo))

    @pytest.mark.parametrize('x', [
        np.array([0, 1, 2, 3]),
        np.array([0, -1, 2, -3]),
        np.array([0, 0, 0])
    ])
    @pytest.mark.parametrize('sign', [1, -1])
    @pytest.mark.parametrize('brack', [None, (-2, 2)])
    def test_integer_signed_data(self, x, sign, brack):
        with np.errstate(all="raise"):
            x_int = sign * x
            x_float = x_int.astype(np.float64)
            lam_yeo_int = stats.yeojohnson_normmax(x_int, brack=brack)
            xt_yeo_int = stats.yeojohnson(x_int, lmbda=lam_yeo_int)
            lam_yeo_float = stats.yeojohnson_normmax(x_float, brack=brack)
            xt_yeo_float = stats.yeojohnson(x_float, lmbda=lam_yeo_float)
            assert np.all(np.sign(x_int) == np.sign(xt_yeo_int))
            assert np.isfinite(lam_yeo_int)
            assert np.isfinite(np.var(xt_yeo_int))
            assert lam_yeo_int == lam_yeo_float
            assert np.all(xt_yeo_int == xt_yeo_float)


class TestYeojohnsonNormmax(NormmaxTest):
    transform_normmax = 'yeojohnson_normmax'

    def setup_method(self):
        self.x = _old_loggamma_rvs(5, size=50, random_state=12345) + 5

    def test_mle(self):
        maxlog = stats.yeojohnson_normmax(self.x)
        assert_allclose(maxlog, 1.876393, rtol=1e-6)

    def test_darwin_example(self):
        # test from original paper "A new family of power transformations to
        # improve normality or symmetry" by Yeo and Johnson.
        x = [6.1, -8.4, 1.0, 2.0, 0.7, 2.9, 3.5, 5.1, 1.8, 3.6, 7.0, 3.0, 9.3,
             7.5, -6.0]
        lmbda = stats.yeojohnson_normmax(x)
        assert np.allclose(lmbda, 1.305, atol=1e-3)


@make_xp_test_case(stats.median_test)
class TestMedianTest:

    def test_bad_n_samples(self, xp):
        message = "median_test requires two or more samples."
        with pytest.raises(ValueError, match=message):
            stats.median_test(xp.asarray([1, 2, 3]))

    def test_empty_sample(self, xp):
        # Each sample must contain at least one value.
        message = "All axis-slices of one or more sample arguments..."
        x = xp.asarray([])
        y = xp.asarray([1, 2, 3])
        with pytest.warns(SmallSampleWarning, match=message):
            res = stats.median_test(x, y)
        nan = xp.asarray(xp.nan, dtype=x.dtype)
        xp_assert_equal(res.statistic, nan)
        xp_assert_equal(res.pvalue, xp.asarray(np.nan))

    @skip_xp_backends("jax.numpy", reason="JAX can't branch based on array values")
    def test_empty_when_ties_ignored(self, xp):
        # The grand median is 1, and all values in the first argument are
        # equal to the grand median.  With ties="ignore", those values are
        # ignored, which results in the first sample being (in effect) empty.
        # This should raise a ValueError.
        x = xp.asarray([1, 1, 1, 1])
        y = xp.asarray([2, 0, 1])
        z = xp.asarray([2, 0])
        with pytest.raises(ValueError, match="All values in sample..."):
            stats.median_test(x, y, z, ties="ignore")

    @skip_xp_backends("jax.numpy", reason="JAX can't branch based on array values")
    @pytest.mark.parametrize("ties", ['below', 'above'])
    def test_empty_contingency_row(self, ties, xp):
        # The grand median is 1, and with the default ties="below", all the
        # values in the samples are counted as being below the grand median.
        # This would result a row of zeros in the contingency table, which is
        # an error.
        x = xp.ones(3)
        with pytest.raises(match=f"All values are {ties} the grand median"):
            stats.median_test(x, x, ties=ties)

    def test_bad_ties_nan_policy(self, xp):
        x, y = xp.asarray([1, 2, 3]), xp.asarray([4, 5])
        message = "invalid 'ties' option 'foo'..."

        with pytest.raises(ValueError, match=message):
            stats.median_test(x, y, ties="foo")

        message = "nan_policy must be one of..."
        with pytest.raises(ValueError, match=message):
            stats.median_test(x, y, nan_policy="foobar")

    def test_simple(self, xp):
        x = xp.asarray([1., 2., 3.])
        y = xp.asarray([1., 2., 3.])
        stat, p, med, tbl = stats.median_test(x, y)

        # The median is floating point, but this equality test should be safe.
        xp_assert_equal(med, xp.asarray(2.0))

        xp_assert_equal(tbl, xp.asarray([[1, 1], [2, 2]], dtype=xp.int64))

        # The expected values of the contingency table equal the contingency
        # table, so the statistic should be 0 and the p-value should be 1.
        xp_assert_equal(stat, xp.asarray(0.))
        xp_assert_equal(p, xp.asarray(1.))

    def test_ties_options(self, xp):
        # Test the contingency table calculation.
        x = xp.asarray([1., 2., 3., 4.])
        y = xp.asarray([5., 6.])
        z = xp.asarray([7., 8., 9.])
        # grand median is 5.

        # Default 'ties' option is "below".
        stat, p, m, tbl = stats.median_test(x, y, z)
        xp_assert_equal(m, xp.asarray(5.))
        xp_assert_equal(tbl, xp.asarray([[0, 1, 3], [4, 1, 0]], dtype=xp.int64))

        stat, p, m, tbl = stats.median_test(x, y, z, ties="ignore")
        xp_assert_equal(m, xp.asarray(5.))
        xp_assert_equal(tbl, xp.asarray([[0, 1, 3], [4, 0, 0]], dtype=xp.int64))

        stat, p, m, tbl = stats.median_test(x, y, z, ties="above")
        xp_assert_equal(m, xp.asarray(5.))
        xp_assert_equal(tbl, xp.asarray([[0, 2, 3], [4, 0, 0]], dtype=xp.int64))

    def test_nan_policy_options(self, xp):
        x = xp.asarray([1., 2., np.nan])
        y = xp.asarray([4., 5., 6.])

        s, p, m, t = stats.median_test(x, y, nan_policy='propagate')
        nan = xp.asarray(xp.nan)
        xp_assert_equal(s, nan)
        xp_assert_equal(p, nan)
        xp_assert_equal(m, nan)
        xp_assert_equal(t, xp.asarray([[0, 0], [0, 0]], dtype=xp.int64))

        if is_lazy_array(x):
            message = "nan_policy='omit' is not supported for lazy arrays."
            with pytest.raises(TypeError, match=message):
                stats.median_test(x, y, nan_policy='omit')

            message = "nan_policy='raise' is not supported for lazy arrays."
            with pytest.raises(TypeError, match=message):
                stats.median_test(x, y, nan_policy='raise')

            return

        s, p, m, t = stats.median_test(x, y, nan_policy='omit')
        xp_assert_close(s, xp.asarray(0.31250000000000006))
        xp_assert_close(p, xp.asarray(0.57615012203057869))
        xp_assert_equal(m, xp.asarray(4.0))
        xp_assert_equal(t, xp.asarray([[0, 2], [2, 1]], dtype=xp.int64))

        message = "The input contains nan values"
        with pytest.raises(ValueError, match=message):
            stats.median_test(x, y, nan_policy='raise')

    @pytest.mark.parametrize('kwargs', [{}, {'lambda_': 0}, {'correction': False}])
    def test_basic(self, kwargs, xp):
        # median_test calls chi2_contingency to compute the test statistic
        # and p-value.  Make sure it hasn't screwed up the call...

        x = xp.asarray([1., 2., 3., 4., 5.])
        y = xp.asarray([2., 4., 6., 8.])

        stat, p, m, tbl = stats.median_test(x, y, **kwargs)
        exp_stat, exp_p = _chi2_contingency_2d(tbl, **kwargs)
        xp_assert_equal(m, xp.asarray(4.))
        xp_assert_equal(tbl, xp.asarray([[1, 2], [4, 2]], dtype=xp.int64))
        xp_assert_close(stat, exp_stat)
        xp_assert_close(p, exp_p)

    @pytest.mark.parametrize("correction", [False, True])
    def test_result(self, correction, xp):
        x = xp.asarray([1, 2, 3])
        res = stats.median_test(x, x, correction=correction)
        assert res.statistic is res[0]
        assert res.pvalue is res[1]
        assert res.median is res[2]
        assert res.table is res[3]

    @pytest.mark.parametrize('dtype', [None, 'float32', 'float64'])
    def test_multidimensional(self, dtype, xp):
        dtype = xpx.default_dtype(xp) if dtype is None else getattr(xp, dtype)
        rng = np.random.default_rng(723482348929883)
        x = rng.random((3, 15))
        y = rng.random(16)
        x = xp.asarray(x, dtype=dtype)
        y = xp.asarray(y, dtype=dtype)

        res = stats.median_test(x, y)
        for i in range(3):
            xi = x[i, ...]
            ref = stats.median_test(xi, y)
            xp_assert_close(res.statistic[i], ref.statistic)
            xp_assert_close(res.pvalue[i], ref.pvalue)
            xp_assert_close(res.median[i], ref.median)
            xp_assert_equal(res.table[i, ...], ref.table)


@make_xp_test_case(stats.false_discovery_control)
class TestFDRControl:
    @skip_xp_backends(eager_only=True)
    def test_input_validation_ps(self, xp):
        message = "All values in `ps` must lie between 0. and 1."
        with pytest.raises(ValueError, match=message):
            stats.false_discovery_control(xp.asarray([-1, 0.5, 0.7]))
        with pytest.raises(ValueError, match=message):
            stats.false_discovery_control(xp.asarray([0.5, 0.7, 2]))
        with pytest.raises(ValueError, match=message):
            stats.false_discovery_control(xp.asarray([0.5, 0.7, xp.nan]))

    def test_input_validation(self, xp):
        message = "`ps` must contain only real numbers."
        with pytest.raises(ValueError, match=message):
            stats.false_discovery_control(xp.asarray([1+1j, 2+2j]))

        message = "Unrecognized `method` 'YAK'"
        with pytest.raises(ValueError, match=message):
            stats.false_discovery_control(xp.asarray([0.5, 0.7, 0.9]), method='YAK')

        message = "`axis` must be an integer or `None`"
        with pytest.raises(ValueError, match=message):
            stats.false_discovery_control(xp.asarray([0.5, 0.7, 0.9]), axis=1.5)
        with pytest.raises(ValueError, match=message):
            stats.false_discovery_control(xp.asarray([0.5, 0.7, 0.9]), axis=(1, 2))

    def test_against_TileStats(self, xp):
        # See reference [3] of false_discovery_control
        ps = xp.asarray([0.005, 0.009, 0.019, 0.022, 0.051, 0.101, 0.361, 0.387])
        res = stats.false_discovery_control(ps)
        ref = xp.asarray([0.036, 0.036, 0.044, 0.044, 0.082, 0.135, 0.387, 0.387])
        xp_assert_close(res, ref, atol=1e-3)

    @pytest.mark.parametrize("case",
                             [([0.24617028, 0.01140030, 0.05652047, 0.06841983,
                                0.07989886, 0.01841490, 0.17540784, 0.06841983,
                                0.06841983, 0.25464082], 'bh'),
                              ([0.72102493, 0.03339112, 0.16554665, 0.20039952,
                                0.23402122, 0.05393666, 0.51376399, 0.20039952,
                                0.20039952, 0.74583488], 'by')])
    def test_against_R(self, case, xp):
        # Test against p.adjust, e.g.
        # p = c(0.22155325, 0.00114003,..., 0.0364813 , 0.25464082)
        # p.adjust(p, "BY")
        ref, method = case
        rng = np.random.default_rng(6134137338861652935)
        ps = stats.loguniform.rvs(1e-3, 0.5, size=10, random_state=rng).tolist()
        ps[3] = ps[7]  # force a tie
        res = stats.false_discovery_control(xp.asarray(ps), method=method)
        xp_assert_close(res, xp.asarray(ref), atol=1e-6)

    def test_axis_None(self, xp):
        rng = np.random.default_rng(6134137338861652935)
        ps = stats.loguniform.rvs(1e-3, 0.5, size=(3, 4, 5), random_state=rng)
        ps = xp.asarray(ps)
        res = stats.false_discovery_control(ps, axis=None)
        ref = stats.false_discovery_control(xp_ravel(ps))
        xp_assert_equal(res, ref)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_axis(self, axis, xp):
        rng = np.random.default_rng(6134137338861652935)
        ps = stats.loguniform.rvs(1e-3, 0.5, size=(3, 4, 5), random_state=rng)
        res = stats.false_discovery_control(xp.asarray(ps), axis=axis)
        ref = np.apply_along_axis(stats.false_discovery_control, axis, ps)
        xp_assert_close(res, xp.asarray(ref))  # torch isn't *equal*

    def test_edge_cases(self, xp):
        ps = xp.asarray([0.25])
        xp_assert_equal(stats.false_discovery_control(ps), ps)

        ps = xp.asarray([])
        xp_assert_equal(stats.false_discovery_control(ps), ps)

        if is_numpy(xp):
            xp_assert_equal(stats.false_discovery_control(0.25), 0.25)


@pytest.mark.uses_xp_capabilities(False, reason="not used in this test yet")
class TestCommonAxis:
    # More thorough testing of `axis` in `test_axis_nan_policy`,
    # but those tests aren't run with array API yet. This class
    # is in `test_morestats` instead of `test_axis_nan_policy`
    # because there is no reason to run `test_axis_nan_policy`
    # with the array API CI job right now.

    @pytest.mark.parametrize('case', [(stats.sem, {}),
                                      (stats.kstat, {'n': 4}),
                                      (stats.kstat, {'n': 2}),
                                      (stats.variation, {})])
    def test_axis(self, case, xp):
        if is_torch(xp) and case[0] == stats.variation:
            pytest.xfail(reason="copysign doesn't accept scalar array-api-compat#271")
        fun, kwargs = case
        rng = np.random.default_rng(24598245982345)
        x = xp.asarray(rng.random((6, 7)))

        res = fun(x, **kwargs, axis=0)
        ref = xp.stack([fun(x[:, i], **kwargs) for i in range(x.shape[1])])
        xp_assert_close(res, ref)

        res = fun(x, **kwargs, axis=1)
        ref = xp.stack([fun(x[i, :], **kwargs) for i in range(x.shape[0])])
        xp_assert_close(res, ref)

        res = fun(x, **kwargs, axis=None)
        ref = fun(xp.reshape(x, (-1,)), **kwargs)
        xp_assert_close(res, ref)


# Bind the eager function before the xp fixture wraps scipy.stats functions.
_binomtest_for_pickle = partial(stats.binomtest)


@make_xp_test_case(stats.binomtest)
def test_pickle_binomtest_result(xp):
    result = _binomtest_for_pickle(xp.asarray([4]), xp.asarray([11]),
                                  alternative="less")
    result.extra = {"estimate": result.statistic}
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is type(result)
    assert restored.extra["estimate"] is restored.statistic
    ci, expected = (r.proportion_ci(method="wilson") for r in (restored, result))
    xp_assert_close(ci.low, expected.low)
    xp_assert_close(ci.high, expected.high)
