"""Bound the finite bad-pair main term and the error from small conductors."""

from fractions import Fraction as Q
from math import factorial, gcd, isqrt, lcm, prod, sqrt

from verify_chen_one_nine_middle_budget import LOWER_LOG, PAIR_BUDGET, SWITCH_WIDTH, UPPER_LOG
from verify_chen_one_nine_triangular import common, st, truncated, weighted_radial_intervals

LEVEL_SCALE = Q(24, 25)
FIRST_CUTOFF = LEVEL_SCALE * Q(19, 96)
SMALL_PRIME_DEFICIT = Q('0.87')
SMALL_EXPONENT = Q('0.01')
RATIO_ERROR = Q('0.000001')
DENSITY_BOUND = Q('7.176')
RESIDUAL_RANK_LIMIT = 34
SMALL_CONDUCTOR_LEVEL = Q('0.49')
LARGEST_PRIME_SPLIT = Q('0.10')
RESTRICTED_LEVEL = Q('0.55')
RESTRICTED_CUTOFF = RESTRICTED_LEVEL / 3
RESTRICTED_DENSITY_BOUND = Q('7.328')
HIGH_CONDUCTOR_BUDGET = Q('0.0075')
COARSE_SWITCH_WIDTH = Q('0.0012')
COARSE_HIGH_CONDUCTOR_BUDGET = Q('0.0037')
EDGE_DENSITY_BOUND = Q('8.174')
CORE_SMOOTHING = Q('0.000001')
CORE_TRANSITION = Q('0.0001')
CORE_HIGH_CONDUCTOR_BUDGET = Q('0.0223')
CORE_PROJECTED_CONDUCTOR = Q('0.4932')
CORE_PROJECTED_COFACTOR = Q('0.0563')
NARROW_CORE_LEVEL = Q('0.538')
NARROW_CORE_DENSITY_BOUND = Q('7.467')
NARROW_CORE_HIGH_CONDUCTOR_BUDGET = Q('0.0080')
PLAIN_WEIL_LEVEL = Q('0.5293')
MEDIUM_RESERVE = Q('0.005')
REFINED_SQUARE_CAP = Q('0.938')
REFINED_RESERVE = Q('0.0164')
REFINED_DENSITY_BOUND = Q('7.3923')
REFINED_HIGH_CONDUCTOR_BUDGET = Q('0.0157')
MODULUS_GCD_EXPONENT = Q('0.025')
PROJECTED_CONDUCTOR_EXPONENT = Q('0.07')
SHORT_PAIR_EXPONENT = Q('0.02')
COMPLETION_PADDING = Q('0.01')
WIDE_COMPLETION_DERIVATIVE = Q(40, 9) / COMPLETION_PADDING
NARROW_COMPLETION_DERIVATIVE = Q(1560) / COMPLETION_PADDING
FIRST_POISSON_CUTOFF_EXPONENT = Q('0.01')
SECOND_POISSON_CUTOFF_EXPONENT = Q('0.023')


def cap(exponent):
    return min((LEVEL_SCALE + exponent) / 2, LEVEL_SCALE * Q(57, 64) - 3 * exponent / 2)


def restricted_cap(exponent):
    """Use a higher level only when the largest sieve prime exceeds N^0.10."""
    ceiling = SMALL_CONDUCTOR_LEVEL if exponent <= LARGEST_PRIME_SPLIT else RESTRICTED_LEVEL
    return min(cap(exponent), ceiling)


def refined_cap(exponent):
    level = restricted_cap(exponent)
    if exponent <= LARGEST_PRIME_SPLIT:
        return level
    return min(level, (REFINED_SQUARE_CAP + exponent) / 2)


def edge_cap(exponent):
    return min(cap(exponent), SMALL_CONDUCTOR_LEVEL)


def verify_medium_capacities(*, restricted=False, square_cap=LEVEL_SCALE, reserve=MEDIUM_RESERVE,
                             level_limit=RESTRICTED_LEVEL):
    """Check the size conditions for three groups of modulus factors."""
    # Work in base x, where N/5 <= x <= N, and allow multiplicative
    # 1.001 enlargement of the logarithmic prime intervals.
    scale = Q('1.001')
    grid = Q('1.001')
    assert LOWER_LOG / (LOWER_LOG - truncated.log_upper(5)) < scale
    spectral = Q(7, 32)
    medium_limit = Q('0.34')
    sigma = Q('0.003')
    carrier = scale * grid * LEVEL_SCALE * Q(153, 256)
    selected = scale * FIRST_CUTOFF
    assert sigma < reserve and medium_limit < Q(1, 2)
    # An atom whose largest prime has exponent in [p_lo, p_hi] is assigned
    # the carrier grid * max_{t in the interval} cap(t). Group 2 is that prime.
    twice_carrier_minus_selected = scale * (grid * square_cap + (grid - 1) * FIRST_CUTOFF)
    twice_carrier_plus_three_selected = scale * grid * LEVEL_SCALE * Q(57, 32)
    if restricted:
        carrier = scale * grid * level_limit
        selected = carrier / 3
        twice_carrier_plus_three_selected = 2 * carrier + 3 * selected
    second_size = max(twice_carrier_minus_selected + 2 * reserve, medium_limit + carrier + reserve)
    third_size = twice_carrier_plus_three_selected + spectral * scale + reserve
    fourth_size = ((2 + 2 * spectral) * carrier + (3 - 4 * spectral) * selected
                   + (1 + 2 * spectral) * reserve)
    assert second_size < 1 - 8 * sigma
    assert max(third_size, fourth_size) < 2 - 15 * sigma
    if restricted:
        assert third_size < Q('1.878') + reserve - MEDIUM_RESERVE
        assert fourth_size < Q('1.742') + (1 + 2 * spectral) * (reserve - MEDIUM_RESERVE)
    print('Medium monomial exponent bounds:', *(f'{float(x):.9f}' for x in
          (second_size, third_size, fourth_size)), flush=True)
    return second_size


def verify_reciprocity_phase(second_size):
    """Check the cost of separating the Poisson weight and reciprocity phase."""
    pi_lower, pi_upper = Q('3.14'), Q(22, 7)
    psi_l1 = Q(3, 2)
    derivative_l1 = 2 * 16**3
    assert derivative_l1 < 6 * (2 * pi_lower)**4
    assert Q(5, 2) * derivative_l1 + 8 * 16**2 < 100 * (2 * pi_lower)**3
    assert 3 * psi_l1 * (2 * psi_l1 + 3 * Q(13, 2)) < 11**2

    # On a dyadic frequency shell with lower endpoint M in natural units,
    # the log cutoff evaluates the Poisson transform at |t| >= M/16.
    amplitude = 6 * 16**4
    derivative = 100 * 16**3
    assert 3 * amplitude * (2 * amplitude + 3 * derivative) < 1_600_000**2
    assert 6 < 34**2 and 360 * pi_upper < 34**2
    assert 2 * pi_upper * Q(15, 2) / 64 < truncated.log_lower(Q(8, 3))

    linear_total = diagonal_total = spectral_total = Q(4)
    for j in range(-6, 16):
        shell = Q(2)**j
        poiss = min(11, 1_600_000 * truncated.upper_sqrt(shell) / shell**4)
        phase = 34 * truncated.upper_sqrt(1 + shell)
        growth = max(1, 2 * shell)
        linear_total += 2 * poiss * phase * growth
        diagonal_total += 2 * poiss * phase * truncated.upper_sqrt(growth)
        # The second part of (P1) can make bare spectral growth B^(21/16).
        spectral_total += 2 * poiss * phase * 2**((21 * max(0, j + 1) + 15) // 16)
    # Two signs, the cost 2M for linear growth in the bare bound, and
    # sqrt(1+M) <= (3/2)sqrt(M) for M >= 2. The tail is geometric in M^-2.
    tail = 4 * 1_600_000 * 34 * Q(3, 2) / 2**32 / (1 - Q(1, 4))
    assert linear_total + tail < 450_000
    assert diagonal_total + tail < 73_000
    assert 2**21 < 3**16
    spectral_tail = Q(2 * 3 * 1_600_000 * 34 * 3, 2**24)
    assert spectral_total + spectral_tail < 2_030_000
    print(f'Reciprocity phase with linear frequency growth: {float(linear_total + tail):.3f}', flush=True)
    print(f'Reciprocity phase with spectral frequency growth: {float(spectral_total + spectral_tail):.3f}',
          flush=True)

    # The diagonal estimate is relative to U^2/Q, on a single medium block
    # after freezing the factorizations, with D_0 <= x^(second_size - 1).
    log_x = LOWER_LOG - truncated.log_upper(5)
    saving = (1 - second_size) / 2
    assert saving * log_x > 2
    diagonal = (182 * 4 * 73_000 * (1 + log_x + truncated.log_upper(2))**2
                * truncated.exp_neg_upper(saving * log_x))
    assert diagonal < Q('2e-13')
    # Sum over short-column gcd t and modulus gcd g after (V7).
    assert (1 + Q(2, 3)) * (1 + 2) * diagonal < Q('8.1e-13')
    print(f'Local zero-difference bound relative to U^2/Q: {float(diagonal):.5g}', flush=True)

    # The modulus in the first Poisson term fits below the long column.
    assert (Q('0.552') - Q('1.001')**2 * RESTRICTED_LEVEL) * log_x > truncated.log_upper(16)
    first_poisson_log = truncated.log_upper(8192) + truncated.log_upper(1 + log_x) - Q('0.432') * log_x
    assert first_poisson_log < -1900

    # Direct tail for the two-modulus Poisson sum, beyond x^(1/5) natural frequencies.
    tail_saving = Q(3, 5) + Q('0.66') - 2 * Q('0.552')
    assert truncated.log_upper(2048) - tail_saving * log_x < -709


def primes_through(cutoff):
    prime = bytearray(b'\x01') * (cutoff + 1)
    prime[:2] = b'\x00\x00'
    for p in range(2, isqrt(cutoff) + 1):
        if prime[p]:
            start = p * p
            prime[start::p] = b'\x00' * ((cutoff - start) // p + 1)
    return tuple(p for p, is_prime in enumerate(prime) if is_prime)


def verify_spectral_packet_factor():
    """Bound the packet Euler products for a residue of size at most 5*x."""
    cutoff = 11_000

    def local_log_upper(p, *, distinct_primes=False):
        r = truncated.exp_neg_upper(Q(25, 32) * truncated.log_lower(p))
        if distinct_primes:
            v = r * truncated.exp_neg_upper(truncated.log_lower(p) / 2)
            return (truncated.log_upper(1 + 2 * v / (1 - v) + 2 * v / (1 - v)**2)
                    + 2 * truncated.log_upper(1 / (1 - r)))
        return truncated.log_upper(1 + 3 * r) + 3 * truncated.log_upper(1 / (1 - r))

    primes = [(p, truncated.log_lower(p)) for p in primes_through(cutoff)]

    def packet_bound(log_residue, split, *, distinct_primes=False):
        # Spend log(p) from the factorization of the residue to include p.
        # The exact gain divided by log(p) decreases in p.
        rate = local_log_upper(split, distinct_primes=distinct_primes) / truncated.log_lower(split)
        head = sum(max(Q(0), local_log_upper(p, distinct_primes=distinct_primes) - rate * log_p)
                   for p, log_p in primes if p <= split)
        return head + rate * log_residue, rate

    at_lower, rate = packet_bound(LOWER_LOG + truncated.log_upper(5), LOWER_LOG)
    at_upper, _ = packet_bound(UPPER_LOG + truncated.log_upper(5), cutoff)
    assert at_lower < 32 and at_upper < 36
    # (97) inserts this coefficient-square factor before the fourth root in (101).
    assert rate < Q('0.001')
    print(f'Logarithms of the spectral coefficient-square factors: '
          f'{float(at_lower):.8f}, {float(at_upper):.8f}', flush=True)
    distinct_lower, distinct_rate = packet_bound(
        LOWER_LOG + truncated.log_upper(5), LOWER_LOG, distinct_primes=True,
    )
    distinct_upper, _ = packet_bound(
        UPPER_LOG + truncated.log_upper(5), cutoff, distinct_primes=True,
    )
    assert distinct_lower < 17 and distinct_upper < 18 and distinct_rate < Q('0.001')
    print(f'Logarithms of the distinct-prime coefficient-square factors: '
          f'{float(distinct_lower):.8f}, {float(distinct_upper):.8f}', flush=True)

    # Only the four spectral monomials and the listed factors are included.
    log_x = LOWER_LOG - truncated.log_upper(5)
    saving = 2 - Q('1.878')
    assert rate < saving
    log_scale_bound = truncated.log_upper(15 * 2_030_000) + (
        truncated.log_upper(8) + 32 - saving * log_x
    ) / 4
    assert log_scale_bound < -114
    print(f'Logarithmic bound for the listed spectral factors: {float(log_scale_bound):.8f}',
          flush=True)

    # For p >= 256, k+1 <= p^(k/8). For smaller primes the ratio
    # (k+2)/(k+1) is below p^(1/8) from k=15 onward.
    assert 17**8 < 2 * 16**8
    divisor_constant_log = sum(
        max(truncated.log_upper(k + 1) - Q(k, 8) * log_p for k in range(17))
        for p, log_p in primes if p < 256
    )
    assert divisor_constant_log < 11
    assert Q(9, 4) * Q('0.02788885') - Q('0.184') / 4 > Q(1, 60)


def verify_projected_dispersion():
    """Check the two local costs of conditioning on the common modulus."""
    log_x = LOWER_LOG - truncated.log_upper(5)
    assert Q('0.001') * log_x > Q('0.04') * truncated.log_upper(5)
    log_factor = 1 + log_x
    for saving in map(Q, ('0.02', '0.04', '0.16', '0.067', '0.279', '0.578')):
        assert saving * log_x > 2

    # Relative to A*B*M_lambda*x, for the correction on T < f | ell.
    correction = 16 * log_factor * (
        2 * truncated.exp_neg_upper(Q('0.04') * log_x)
        + 3 * log_factor * truncated.exp_neg_upper(Q('0.02') * log_x)
        + 2 * truncated.exp_neg_upper(Q('0.16') * log_x)
    )
    exp_minus_71 = Q(common.exp_bounds(Q(-71, 4))[0], common.LOG_SCALE)**4
    assert correction < exp_minus_71

    # Relative to A^2*A_Lambda^2*V*U^2/Y. Include both mixed terms.
    divisors = 2**RESIDUAL_RANK_LIMIT
    phi_ratio = 8 * log_factor
    projected_square = 128 * divisors**2 * phi_ratio**2 * (
        3 * divisors * truncated.exp_neg_upper(Q('0.279') * log_x)
        + divisors**2 * truncated.exp_neg_upper(Q('0.578') * log_x)
    )
    projected_cross = 512 * divisors**2 * phi_ratio * truncated.exp_neg_upper(Q('0.067') * log_x)
    exp_minus_243 = Q(common.exp_bounds(Q(-243, 16))[0], common.LOG_SCALE)**16
    assert projected_square + projected_cross < exp_minus_243
    print('Local projection costs: character correction < exp(-71), quadrature < exp(-243)', flush=True)


def verify_common_factor_split():
    """Check local bounds for the enlarged projection and large common factors."""
    log_five = truncated.log_upper(5)
    log_x = LOWER_LOG - log_five
    assert Q('0.001') * log_x > Q('0.08') * log_five
    assert Q('0.056') < Q('0.10')
    log_factor = 1 + log_x
    phi_ratio = 8 * log_factor
    divisors = 2**RESIDUAL_RANK_LIMIT
    for power, saving in ((2, Q('0.0125')), (2, Q('0.027')), (16, Q(31, 600))):
        assert saving * log_x > power

    def threshold(power):
        pieces = (power + 19) // 20
        return Q(common.exp_bounds(Q(-power, pieces))[0], common.LOG_SCALE)**pieces

    correction = 16 * log_factor * (
        2 * truncated.exp_neg_upper(Q('0.08') * log_x)
        + 3 * log_factor * truncated.exp_neg_upper(Q('0.0125') * log_x)
        + 2 * truncated.exp_neg_upper(Q('0.104') * log_x)
    )
    assert correction < threshold(36)
    projected_square = 128 * divisors**4 * phi_ratio**2 * (
        3 * truncated.exp_neg_upper(Q('0.183') * log_x)
        + truncated.exp_neg_upper(Q('0.498') * log_x)
    )
    projected_cross = 512 * divisors**2 * phi_ratio * truncated.exp_neg_upper(Q('0.027') * log_x)
    assert projected_square + projected_cross < threshold(60)

    # Raw off-diagonal count with g > K, its period mean, and the
    # retained-character period mean. The logarithmic moment is at 10*x.
    shifted_log = 1 + log_x + truncated.log_upper(10)
    off_diagonal = 800 * shifted_log**16 * truncated.exp_neg_upper(Q(31, 600) * log_x)
    off_diagonal += (
        256 * (1 + phi_ratio * 3**RESIDUAL_RANK_LIMIT)
        * truncated.exp_neg_upper(Q('0.055') * log_x)
    )
    assert off_diagonal < threshold(95)

    # Delete exact products in the first moment and in the two mixed terms.
    assert truncated.log_upper(8) + 11 + log_five / 8 - Q('0.323') * log_x < -1400
    assert (truncated.log_upper(128) + truncated.log_upper(divisors) + truncated.log_upper(phi_ratio)
            + 11 + log_five / 8
            - Q('0.242') * log_x < -1000)
    assert truncated.log_upper(32) + 22 + truncated.log_upper(50) / 8 - Q('0.198') * log_x < -880
    print('Local large common-factor off-diagonal bound < exp(-95)', flush=True)


def verify_medium_diagonal(second_size):
    """Bound the equal-short-variable variance on one fixed factor block."""
    log_two = truncated.log_upper(2)
    log_five = truncated.log_upper(5)
    log_x = LOWER_LOG - log_five
    assert truncated.log_upper(10) < LOWER_LOG / 10
    assert Q('0.10') * log_x - log_two > truncated.log_upper(16)
    assert (1 - second_size) * log_x > truncated.log_upper(8)
    assert (1 + log_two)**2 < 3
    # The binomial bound gives sum_{S <= p < 2S} 1/p < 2/log S for S >= 16.
    assert 2 * (1 + Q(1, 16)) * log_two + truncated.log_upper(16) / 16 < 2
    ratio = Q('5.1')
    # (1 + log(2B))/log S <= (1 + log 2 + log(x)/2)/(0.10 log(x) - log 2).
    assert 1 + log_two + log_x / 2 < ratio * (Q('0.10') * log_x - log_two)
    coefficient = 2 * 3 * 10 * 3 * 6 * 2 * ratio
    bound = coefficient * truncated.exp_neg_upper(MEDIUM_RESERVE * log_x)
    assert bound < Q('0.00000115')
    print(f'Local equal-short-variable variance bound: {float(bound):.8g}', flush=True)
    return coefficient


def verify_medium_gcd_reduction(diagonal_coefficient):
    """Check the reduced modulus-gcd cutoff and discarded short-column pairs."""
    log_five = truncated.log_upper(5)
    log_x = LOWER_LOG - log_five
    log_factor = 1 + log_x
    divisors = 2**RESIDUAL_RANK_LIMIT
    k, t = MODULUS_GCD_EXPONENT, PROJECTED_CONDUCTOR_EXPONENT
    margin = Q('0.001')
    assert margin * log_x > max(k, t) * log_five
    assert k + margin < LARGEST_PRIME_SPLIT

    def decay(saving, power=0):
        assert saving * log_x > power
        return log_factor**power * truncated.exp_neg_upper(saving * log_x)

    def check_exp_bound(value, exponent):
        pieces = (exponent + 19) // 20
        lower = Q(common.exp_bounds(Q(-exponent, pieces))[0], common.LOG_SCALE)**pieces
        assert value < lower

    correction = 16 * (2 * decay(t, 1) + 3 * decay((t - k) / 2, 2)
                       + 2 * decay(Q('0.16') - k - margin, 1))
    projected_square = 128 * divisors**4 * 8**2 * (
        3 * decay(Q('0.32') - k - t - 2 * margin, 2)
        + decay(Q('0.66') - 2 * (t + margin), 2)
    )
    projected_cross = 512 * divisors**2 * 8 * decay(Q('0.108') - t - margin, 1)
    large_modulus_gcd = (4 * diagonal_coefficient + 256) * decay(k)
    large_modulus_gcd += 256 * 8 * 3**RESIDUAL_RANK_LIMIT * decay(k, 1)
    short_pairs = 12 * diagonal_coefficient * decay(SHORT_PAIR_EXPONENT)
    check_exp_bound(correction, 82)
    check_exp_bound(projected_square + projected_cross, 106)
    check_exp_bound(large_modulus_gcd, 61)
    check_exp_bound(short_pairs, 80)
    print('Reduced gcd split: projection correction < exp(-82), quadrature < exp(-106), '
          'large modulus gcd < exp(-61), discarded short pairs < exp(-80)', flush=True)


def verify_zero_difference_aggregation(second_size, diagonal_coefficient):
    """Convert the two zero-difference bounds to the original first moment."""
    L = LOWER_LOG
    log_two = truncated.log_upper(2)
    log_x = L - truncated.log_upper(5)
    log_s = LARGEST_PRIME_SPLIT * log_x - log_two
    assert log_s > 32 and 64 * 4 * (1 + 2 / log_s) < 17**2
    # Two copies of the outer tuple count, if the congruence is retained.
    log_factor = 1 + log_two + log_x
    cap_saving = (1 - second_size) / 2
    retained_saving = cap_saving + REFINED_RESERVE / 2
    assert min(cap_saving, retained_saving, REFINED_RESERVE) * log_x > 6
    phase = 4 * 136 * 73_000
    complete_square = (5 * phase * log_factor * truncated.upper_sqrt((1 + log_x) / log_s)
                       * truncated.exp_neg_upper(cap_saving * log_x))
    retained_square = (6 * phase * log_factor**2 * truncated.upper_sqrt(1 / log_s)
                       * truncated.exp_neg_upper(retained_saving * log_x))
    # An entire d block costs <2/D when the summand has a factor d^(-2).
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    # For the completed square, summing d^(-3/2) instead leaves sqrt(D)
    # in the variance, hence D^(1/4) after the outer Cauchy inequality.
    complete_charge = 4 * L**2 * truncated.upper_sqrt(complete_square) / normalization
    assert Q('16.52') < complete_charge < Q('16.53')
    zero_charge_squared = retained_square * (4 * L**2 / normalization)**2
    diagonal = diagonal_coefficient * truncated.exp_neg_upper(REFINED_RESERVE * log_x)
    diagonal_charge_squared = 8 * diagonal * (L**2 / normalization)**2
    inverse_square_root = truncated.upper_sqrt(Q(1, 2))
    inverse_fourth_root = truncated.upper_sqrt(inverse_square_root)
    dyadic_factor = 1 / ((1 - inverse_square_root) * (1 - inverse_fourth_root))
    assert dyadic_factor < 22
    assert zero_charge_squared < Q('0.000001')**2
    assert (1 + COMPLETION_PADDING + Q('0.001')) * zero_charge_squared < Q('0.000001')**2
    assert diagonal_charge_squared < Q('0.0000011')**2
    print(f'Refined zero-difference factors (completed square, retained congruence): '
          f'{float(complete_square):.8g} / sqrt(d), {float(retained_square):.8g} / d', flush=True)
    print(f'Completed zero-difference charge per unit coefficient block: '
          f'{float(complete_charge):.8g} * D^(1/4)', flush=True)
    print(f'Refined first-moment charges for unit coefficient bounds '
          f'(retained zero difference, equal short columns): '
          f'{sqrt(float(zero_charge_squared)):.8g}, {sqrt(float(diagonal_charge_squared)):.8g}',
          flush=True)


def verify_retained_completion():
    """Check the progression completion phase and its Ramanujan term."""
    cases = shared_cases = 0
    for n in range(2, 8):
        for w in range(2, 19):
            if any(w % (p * p) == 0 for p in (2, 3, 5)):
                continue
            c = n * w
            if gcd(c, 7) != 1:
                continue
            for d in range(1, 5):
                if gcd(d, c) != 1:
                    continue
                for f in (*range(-6, 0), *range(1, 7)):
                    progression = d * abs(f)
                    if gcd(n, progression) != 1:
                        continue
                    shared = gcd(c, abs(f))
                    reduced = c // shared
                    assert gcd(reduced, progression) == 1 and w % shared == 0
                    step_inverse = pow(progression, -1, reduced)
                    shift = pow(w // shared, -1, progression)
                    for index in range(reduced):
                        value = n + progression * index
                        if gcd(value, c) != 1:
                            continue
                        variable = value * step_inverse % reduced
                        old_inverse = (f // shared) * 5 * pow(7 * value, -1, reduced)
                        new_inverse = (1 if f > 0 else -1) * 5 * pow(d * shared * 7 * variable, -1, reduced)
                        for frequency in (-2, 1, 3):
                            old = (old_inverse + frequency * index) * progression + frequency * n
                            new = ((frequency * variable + new_inverse) * progression
                                   + frequency * shift * reduced)
                            assert (old - new) % (progression * reduced) == 0
                            cases += 1
                            shared_cases += shared > 1
    assert cases > 10_000 and shared_cases > 1_000
    print(f'Progression completion phase: {cases:,} exact checks, including {shared_cases:,} '
          'with a shared modulus factor', flush=True)

    L = LOWER_LOG
    log_two = truncated.log_upper(2)
    log_five = truncated.log_upper(5)
    log_x = L - log_five
    log_s = LARGEST_PRIME_SPLIT * log_x - log_two
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    # Removing an original large prime column incident on a prime factor of N.
    discard = (truncated.log_upper(128 / normalization) + 11 + truncated.log_upper(3) / 8
               + 2 * truncated.log_upper(L) + 3 * truncated.log_upper(1 + L))
    assert discard - Q('0.345') * L < -1525
    assert truncated.log_upper(4 / normalization) + 2 * truncated.log_upper(L) - Q('0.45') * L < -2000
    assert Q('0.345') * L > 5 and log_two < 5

    # For the retained Poisson shells, H/S can depend on the short-column gcd.
    assert SHORT_PAIR_EXPONENT * log_five < truncated.log_lower(2)
    h_exponent = 2 * Q('0.552') - Q('0.66') + FIRST_POISSON_CUTOFF_EXPONENT
    assert truncated.log_upper(1024) + (h_exponent + Q('0.184')) * log_x < 10 * log_s
    saving = (1 - Q('0.552') - Q('0.184') - FIRST_POISSON_CUTOFF_EXPONENT
              - SHORT_PAIR_EXPONENT)
    assert saving * log_x > 5
    log_ratio = (truncated.log_upper(Q(2**14 * 10 * 2048, 17**2))
                 + 5 * truncated.log_upper(1 + log_two + log_x) - truncated.log_lower(log_s)
                 - saving * log_x)
    assert log_ratio < -1025
    print(f'Retained-kernel Ramanujan term relative to its zero-difference bound: '
          f'log ratio < {float(log_ratio):.6f}', flush=True)

    # Smooth n_2 completion uses 79 short uniform kernels and one smooth kernel.
    derivatives = 80
    cutoff_exponent = SECOND_POISSON_CUTOFF_EXPONENT
    assert cutoff_exponent * log_x > truncated.log_upper(256)
    assert Q(derivatives - 1, 255) < truncated.log_lower(2)
    assert truncated.log_upper(8) + Q('0.892') * log_x < Q('0.90') * log_x
    assert truncated.log_upper(1024) + h_exponent * log_x < Q('0.46') * log_x
    assert truncated.log_upper(2) + Q(1, 6) + Q('0.184') * log_x < Q('0.20') * log_x
    log_tail_constant = (-truncated.log_lower(Q(17**2 * (derivatives - 1), 512 * 8))
                         + (derivatives - 1) * truncated.log_upper(2 * derivatives / COMPLETION_PADDING)
                         - derivatives * truncated.log_lower(6))
    log_tail = log_tail_constant - ((derivatives - 1) * cutoff_exponent - Q('1.56')) * log_x
    assert log_tail < -550
    # Two wider kernels replace two of the narrow factors in the derivative bound.
    old_factor = 2 * derivatives / COMPLETION_PADDING
    wide_log_tail = (log_tail
                     - 2 * truncated.log_lower(old_factor / WIDE_COMPLETION_DERIVATIVE)
                     + 77 * truncated.log_upper(NARROW_COMPLETION_DERIVATIVE / old_factor))
    assert wide_log_tail < -393
    print(f'Retained-kernel completion tail relative to its zero-difference bound: '
          f'log ratio < {float(log_tail):.6f}; wider kernels < {float(wide_log_tail):.6f}', flush=True)


def verify_tight_poisson_cutoff(second_size):
    """Check the first Poisson tail and exclusion of distinct-prime collisions."""
    log_x = LOWER_LOG - truncated.log_upper(5)
    cut = FIRST_POISSON_CUTOFF_EXPONENT
    derivatives = 80
    # Keep the original three uniform kernels, and refine the remaining kernel.
    log_tail_constant = (truncated.log_upper(512) + 3 * truncated.log_upper(16)
                         + (derivatives - 4) * truncated.log_upper(16 * (derivatives - 3))
                         - derivatives * truncated.log_lower(6))
    tail_saving = (derivatives - 1) * cut + Q('0.66') - 2 * Q('0.552')
    log_tail = log_tail_constant - tail_saving * log_x
    assert log_tail < -1150

    saving = 1 - second_size - cut
    log_ratio = truncated.log_upper(128) - saving * log_x
    assert log_ratio < -73
    # Relative weight of the p=q' term after the Euler products are included.
    assert saving * log_x > 2
    diagonal_log = log_ratio + 2 * truncated.log_upper(1 + log_x) + 36
    assert diagonal_log < -20
    assert 32 * truncated.exp_neg_upper(-diagonal_log) < 1
    log_s = LARGEST_PRIME_SPLIT * log_x - truncated.log_upper(2)
    assert (1 + log_x) < 11 * log_s
    repeated_prime_log = log_ratio + truncated.log_upper(Q(512 * 11, 17**2) * (1 + COMPLETION_PADDING))
    assert repeated_prime_log < -70
    print(f'Tight first Poisson cutoff: tail log ratio < {float(log_tail):.6f}, '
          f'log(2FH/S) < {float(log_ratio):.6f}, repeated-prime log ratio '
          f'< {float(repeated_prime_log):.6f}', flush=True)


def verify_prime_factor_correlation():
    """Verify the fractional-linear change in the completed mixed moment."""
    cases = 0
    for prime in (3, 5, 7, 11, 13, 17, 19, 23):
        for shift in range(1, prime):
            shift_inverse = pow(shift, -1, prime)
            images = set()
            for first in range(1, prime):
                second = (first - shift) % prime
                if second == 0:
                    continue
                variable = first * pow(second, -1, prime) % prime
                images.add(variable)
                # These two identities check the coefficients of A and B separately.
                assert (pow(first, -1, prime)
                        - shift_inverse * (1 - pow(variable, -1, prime))) % prime == 0
                assert (pow(second, -1, prime) - shift_inverse * (variable - 1)) % prime == 0
                cases += 1
            assert images == set(range(2, prime))
    print(f'Prime-factor mixed moment: {cases:,} exact changes of variable', flush=True)


def verify_joint_prime_phase():
    """Check the reciprocity shift and the spacing numerators in (V12)."""
    phases = 0
    for p in (7, 11, 19):
        for u in (2, 3, 5, 6):
            for n in range(2, 7):
                C = n * u
                w = p * u
                for v in range(2, 15):
                    if gcd(v, C * p) != 1:
                        continue
                    for residue in (0, 1, C - 1):
                        for m in (residue - C, residue, residue + C):
                            y = m * pow(C, -1, p) % p
                            original = Q(m * pow(w, -1, v), v)
                            scale = Q(m * n, v * p * C)
                            prime = Q(y * n * pow(v, -1, p), p)
                            rest = Q(residue * pow(p * v, -1, u), u)
                            assert (original - scale + prime + rest).denominator == 1
                            step, small_residue = divmod(m, u)
                            prime_on_u = Q(small_residue * pow(u * v, -1, p)
                                           + step * pow(v, -1, p), p)
                            assert (prime_on_u - prime).denominator == 1
                            phases += 1

    pairs = 0
    for p in (41, 101, 251):
        for U in range(2, 10):
            for T in range(2, 9):
                for n in range(U, 2 * U):
                    for d in range(1, 5):
                        frequencies = {f: n * pow(d * f, -1, p) % p
                                       for f in range(T, 2 * T) if gcd(f, n) == 1}
                        for f, first in frequencies.items():
                            for g, second in frequencies.items():
                                if f >= g:
                                    continue
                                h = (first - second + p // 2) % p - p // 2
                                difference = h * d * f * g - n * (g - f)
                                assert difference != 0 and difference % p == 0
                                assert 4 * d * T**2 * abs(h) >= p - 2 * U * T
                                pairs += 1

    delta = COMPLETION_PADDING
    log_two = truncated.log_upper(2)
    central = Q('3.145')
    assert 1 + 2 * delta + 3 * (1 + 2 * delta) * log_two < central
    assert 3 * Q('6.29')**2 < Q('10.90')**2
    derivative_factor = WIDE_COMPLETION_DERIVATIVE
    # Two integrations by parts bound both the transform and its dilation derivative.
    tail = 2 * derivative_factor + log_two * (
        6 * derivative_factor + (1 + delta) * 2 * derivative_factor**2
    )
    assert tail / Q('6.28')**2 < 7_100
    assert 2 * derivative_factor / Q('6.28')**2 < 23
    transform_integral = (1 + 2 * delta) / 4 + 8 * log_two / Q('3.14') + Q(23, 64)
    assert 4 * transform_integral < Q('9.6')
    assert (2 + Q(1, 4)) * (4 + Q(1, 4)) < Q('3.1')**2
    shell_mass = 4 * (central * 2**6 + Q(7_100, 2**5))
    assert shell_mass < 1_700 and Q('3.1') * shell_mass < 5_300
    assert 5_300 < Q('10.62') * 500
    # On a residue class modulo u, the packet length in m is at least p
    # in units of u. Check the losses from the Weil and period bounds.
    assert Q(40, 3) * shell_mass**2 < 6_200**2
    assert Q(50, 3) * shell_mass**2 < 7_000**2
    # Summing n, r_2 and the shared divisor costs 8 sqrt(2) sum j^(-2).
    assert sum(Q(1, j**2) for j in range(1, 6)) + Q(1, 5) < Q(5, 3)
    assert 2 * (6_200 * 8 * Q(5, 3))**2 < 117_000**2
    # Sum the dyadic f ranges and both signs.
    dyadic_allowance = Q(800_000, 2 * 117_000) - 2
    assert dyadic_allowance > 0 and dyadic_allowance**2 > 2
    assert Q('9.6') * 16 * Q(5, 3) == 256
    degenerate_ratio = Q(256, 800_000) * (UPPER_LOG + 2)**2
    assert truncated.log_upper(degenerate_ratio) - Q(73, 2) < -25
    log_x = LOWER_LOG - truncated.log_upper(5)
    assert Q('0.003') * log_x > truncated.log_upper(4)
    print(f'Joint prime factor: {phases:,} phase checks and {pairs:,} spacing checks', flush=True)


def verify_joint_difference_packets():
    """Check residue injection and the constants for joint f,k summation."""
    cases = 0
    for p in (3, 5, 7, 11):
        for C in range(2, 19):
            if gcd(p, C) != 1:
                continue
            width = (p * C - 1) // 2
            for unit in range(1, C):
                if gcd(unit, C) != 1:
                    continue
                residues = {(k % p, unit * k % C) for k in range(-width, width + 1)}
                assert len(residues) == 2 * width + 1
                cases += len(residues)

    log_x = LOWER_LOG - truncated.log_upper(5)
    assert Q('0.2175') * log_x - truncated.log_upper(16_384) > 980
    assert Q('0.003') * log_x - truncated.log_upper(32_768) > 3
    assert Q(50, 3) * 1_700**2 < 7_000**2
    assert Q(20, 3) * (8 * 1_700 * Q(5, 3))**2 < 59_000**2

    quotient_cases = 0
    for E in range(1, 13):
        for K in range(1, 21):
            multiplicities = {}
            for denominator in range(E, 2 * E):
                for numerator in range(1, K + 1):
                    quotient = Q(numerator, denominator)
                    multiplicities[quotient] = multiplicities.get(quotient, 0) + 1
            energy = 2 * sum(count**2 for count in multiplicities.values())
            assert energy <= 8 * E * K * (1 + truncated.log_upper(2 * E))
            quotient_cases += 1
    print(f'Joint difference packets: {cases:,} exact residue placements, '
          f'{quotient_cases} quotient-energy checks', flush=True)


def verify_distinct_prime_correlation():
    """Check the common-modulus phase and shifted completion bounds."""
    phase_cases = 0
    for p in (3, 5, 7, 11):
        for C in range(2, 18):
            if gcd(p, C) != 1:
                continue
            for z in range(1, C):
                if gcd(z, C) == 1:
                    new = z * pow(p, -1, C) % C
                    old_second = pow(p * z, -1, C)
                    assert (old_second - pow(p * p * new, -1, C)) % C == 0
                    phase_cases += 1
            for shift in range(p):
                frequencies = {(z * pow(C, -1, p) - shift) % p for z in range(1, p)}
                assert frequencies == set(range(p)) - {(-shift) % p}
                phase_cases += 1
    completion_cases = 0
    for R in (30, 63, 105, 154):
        for e in range(1, R + 1):
            if R % e:
                continue
            size = R // e
            for residue in range(e):
                for length in (1, R // 3, R + 1):
                    upper = sum(length if h == 0 else min(length, Q(R, 2 * min(h, R - h)))
                                for h in range(residue, R, e))
                    assert upper <= 2 * length + size * (1 + truncated.log_upper(size))
                    completion_cases += 1

    log_x = LOWER_LOG - truncated.log_upper(5)
    # In the stated sample, C is squarefree, the gcd factors are 1 and omega(C) <= 8.
    assert Q('0.005') * log_x > 1
    sample = 3**8 * (
        8 * (1 + truncated.log_upper(16) + Q('0.73') * log_x)
        * truncated.exp_neg_upper(Q('0.005') * log_x)
        + 2 * truncated.exp_neg_upper(Q('0.17') * log_x)
    )
    assert sample < Q('0.02')
    print(f'Distinct prime correlation: {phase_cases:,} phase checks, '
          f'{completion_cases:,} completion checks; sample ratio < {float(sample):.6f}',
          flush=True)


def verify_restricted_support(level_limit=RESTRICTED_LEVEL, *, largest_prime_split=LARGEST_PRIME_SPLIT):
    """Check the size and compulsory prime factor of the high conductors."""
    cutoff = level_limit / 3
    assert largest_prime_split < cutoff < LEVEL_SCALE * Q(25, 128)
    # Up to the restricted cutoff, 2 cap(t) = LEVEL_SCALE + t.
    # On each branch of restricted_cap, check 3t <= restricted_cap(t)
    # at the right endpoint. This pays for the first residual prime.
    for endpoint, ceiling in ((largest_prime_split, SMALL_CONDUCTOR_LEVEL),
                              (cutoff, level_limit),
                              (SMALL_CONDUCTOR_LEVEL / 3, SMALL_CONDUCTOR_LEVEL)):
        assert 5 * endpoint <= LEVEL_SCALE
        assert 3 * endpoint <= ceiling
    # If f > N^0.49 and d = f*s stays below the chosen ceiling, the largest sieve prime
    # exceeds s, so it has to occur in the primitive conductor f.
    assert level_limit - SMALL_CONDUCTOR_LEVEL < largest_prime_split
    assert SMALL_CONDUCTOR_LEVEL > cutoff
    # A supported conductor inherits the even-index Rosser tests after
    # deleting its induction cofactor. Rank four uses the second test.
    cubic_slack = SMALL_PRIME_DEFICIT / LOWER_LOG
    rank_four_cap = 2 * (level_limit + cutoff + cubic_slack) / 3
    assert rank_four_cap < SMALL_CONDUCTOR_LEVEL
    assert level_limit - CORE_PROJECTED_CONDUCTOR + cubic_slack < Q('0.057')


def gamma_factors():
    """Enclose 2 exp(gamma) and 2 exp(-gamma) by Euler–Maclaurin."""
    n = 100
    harmonic = sum(Q(1, j) for j in range(1, n + 1))
    gamma_lo = harmonic - truncated.log_upper(n) - Q(1, 2*n) + Q(1, 12*n*n) - Q(1, 120*n**4)
    gamma_hi = harmonic - truncated.log_lower(n) - Q(1, 2*n) + Q(1, 12*n*n)
    assert gamma_hi < Q('0.578')
    scale = common.LOG_SCALE
    return (Q(2 * common.exp_bounds(gamma_lo)[0], scale),
            Q(2 * common.exp_bounds(gamma_hi)[1], scale),
            Q(2 * common.exp_bounds(-gamma_lo)[1], scale))


def verify_density(level=cap, bound=DENSITY_BOUND, active_cutoff=FIRST_CUTOFF, *,
                   largest_prime_split=LARGEST_PRIME_SPLIT):
    """Return an explicit coefficient K with sum rho_N(d)/phi(d) < K C(N)/log N."""
    k = 1 - st.LABEL_LOSS
    labels = truncated.label_lower_bounds()
    deficits = [max(0, truncated.log_upper(p) - labels[p] / k) for p in truncated.SMALL_PRIMES]
    assert sum(deficits) + max(deficits) < SMALL_PRIME_DEFICIT
    assert cap(FIRST_CUTOFF) == 3 * FIRST_CUTOFF
    assert cap(LEVEL_SCALE * Q(25, 128)) == LEVEL_SCALE * Q(153, 256)
    # Both affine branches of cap(t)-t decrease. After division by t the
    # insertion of the endpoint and label allowance preserves monotonicity.
    assert SMALL_PRIME_DEFICIT / LOWER_LOG < LEVEL_SCALE / 2

    p_log = SMALL_EXPONENT * LOWER_LOG
    inv_root_p = truncated.exp_neg_upper(p_log / 2)
    inv_p = truncated.exp_neg_upper(p_log)
    # The lower/upper Mertens product uses the harmonic prime sum and the
    # elementary tail of log((p-1)/(p-2)) - 1/p.
    mertens_log_error = Q(3, 25) * p_log * inv_root_p + 8 * inv_p
    mertens_ratio = Q(common.exp_bounds(2 * mertens_log_error)[1], common.LOG_SCALE)
    assert mertens_ratio < 1 + RATIO_ERROR
    harmonic_error = Q(6, 25) * p_log * inv_root_p + 8 * inv_p

    gamma_lo, gamma_hi, inv_gamma_hi = gamma_factors()
    lower, upper = common.sieve_tables(st.SIEVE_GRID)
    difference_at_seven = gamma_hi * Q(upper[-1] - lower[-1], 7 * common.LOG_SCALE)

    def sieve_deficit(s):
        if s <= 2:
            return Q(1)
        if s >= 7:
            return difference_at_seven * (7 / s)**2
        index = s * st.SIEVE_GRID // 1
        return 1 - gamma_lo * Q(lower[index], common.LOG_SCALE) / s

    def sieve_argument(t):
        if t > active_cutoff:
            return Q(0)
        return k * (level(t) - t - SMALL_PRIME_DEFICIT / LOWER_LOG) / ((1 + RATIO_ERROR) * t)

    small = Q(UPPER_LOG) / common.SINGULAR_SERIES_FLOOR * sieve_deficit(sieve_argument(SMALL_EXPONENT))
    step = Q(1, 20_000)
    count = (FIRST_CUTOFF - SMALL_EXPONENT) / step
    assert count.denominator == 1
    assert ((largest_prime_split - SMALL_EXPONENT) / step).denominator == 1
    # At the step discontinuity the endpoint belongs to the lower cap;
    # every cell has a decreasing sieve argument throughout its interior.
    base = inv_gamma_hi * (1 + RATIO_ERROR) / FIRST_CUTOFF
    exits = Q(0)
    for j in range(int(count)):
        lo = SMALL_EXPONENT + j * step
        hi = lo + step
        prime_mass = truncated.log_upper(hi / lo) + harmonic_error
        exits += inv_gamma_hi * (1 + RATIO_ERROR) / lo * sieve_deficit(sieve_argument(hi)) * prime_mass
    # The extra first exits have 34 residual primes and the largest prime.
    # B_1 <= gamma in the harmonic prime sum. Removing 2 compensates for
    # replacing 1/p by 1/(p-1) over the odd primes.
    harmonic_cap = Q('8.22')
    assert truncated.log_upper(FIRST_CUTOFF * UPPER_LOG) + Q('0.578') + mertens_log_error < harmonic_cap
    assert RESIDUAL_RANK_LIMIT % 2 == 0
    first_exit_rank = RESIDUAL_RANK_LIMIT + 1
    rank_tail = (Q(UPPER_LOG) / common.SINGULAR_SERIES_FLOOR * harmonic_cap**first_exit_rank
                 / factorial(first_exit_rank))
    total = base + exits + small + rank_tail
    print('Finite upper density (base, large-prime exits, small-prime exits, rank tail, total):',
          *(f'{float(x):.10f}' for x in (base, exits, small, rank_tail, total)), flush=True)
    assert total < bound
    return bound


def bad_pair_main_bound(density, width=SWITCH_WIDTH, *, sieving_exponent=FIRST_CUTOFF):
    """Convert the sieve density into a bad-semiprime main-term upper bound."""
    assert (width / st.BOX).denominator == 1
    omega = width + 13 * st.BOX
    radial = sum(mass * LOWER_LOG / (LOWER_LOG - truncated.log_upper(1 / lo))
                 for lo, _, mass in weighted_radial_intervals(omega, pieces=32))
    angle = truncated.bad_pair_angle(LOWER_LOG, width, omega, smaller_first=True)
    singular_normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    excluded_primes = (LOWER_LOG**2 * truncated.exp_neg_upper((1 - sieving_exponent) * LOWER_LOG)
                       / singular_normalization)
    assert (1 - sieving_exponent) * LOWER_LOG > 2
    main = (1 + common.RELATIVE_ALLOWANCE) * density * radial * angle + excluded_primes
    print(f'Upper bad-pair main term: {float(main):.10f}. '
          f'Available progression budget: {float(PAIR_BUDGET - main):.10f}', flush=True)
    return main


def verify_small_conductors(h=SWITCH_WIDTH):
    """Bound the arithmetic error of the rectangular majorant at conductors <= N^0.49."""
    L = LOWER_LOG
    a = Q('0.47')
    split = Q('0.04')
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    log_four = truncated.log_upper(4)
    assert common.BAD_PAIR_CUTOFF * (L - log_four) - h > a * L
    assert (Q(1, 2) - common.BAD_PAIR_CUTOFF) + common.BAD_PAIR_CUTOFF * log_four / L < Q('0.027')
    assert split * UPPER_LOG < 500 < a * L
    assert 10**15 * L**4 * truncated.exp_neg_upper(a * L / 2) < h
    growth = Q(common.exp_bounds(h)[1], common.LOG_SCALE)
    beta_max = (growth - (1 - truncated.PRIME_FRACTION)) / truncated.PRIME_FRACTION
    assert (1 + common.RELATIVE_ALLOWANCE) * beta_max * truncated.upper_sqrt(growth) < 3
    assert 2 * truncated.upper_sqrt(growth) < 3

    def total_at_endpoint(power, saving):
        # The block count is affine in L. Requiring one extra unit in the
        # monotonicity test bounds the whole sum uniformly at L=4600.
        assert saving * L > power + 1
        return (Q('0.027') * L / h + 2) * L**power * truncated.exp_neg_upper(saving * L)

    large_sieve = 24 * truncated.upper_sqrt(h) / a * (
        2 * total_at_endpoint(2, split)
        + 3 * total_at_endpoint(3, a / 2)
        + 2 * total_at_endpoint(2, Q(1, 2) - SMALL_CONDUCTOR_LEVEL)
    )
    small_grh = 128 * total_at_endpoint(4, a / 2 - split)
    error = (large_sieve + small_grh) / normalization
    print(f'Upper error from conductors <= N^0.49: {float(error):.11g}', flush=True)
    assert error < Q('0.00000330')
    return error


def plain_rosser_modulus_bands():
    upper = PLAIN_WEIL_LEVEL
    while upper > SMALL_CONDUCTOR_LEVEL:
        width = PLAIN_WEIL_LEVEL - upper + Q('0.0001')
        lower = max(SMALL_CONDUCTOR_LEVEL, upper - width)
        yield lower, upper, PLAIN_WEIL_LEVEL - lower + Q('0.000028')
        upper = lower


def verify_plain_rosser_type_i_ii():
    """Check the small labels and shell parameters for Polymath Type I and II."""
    small_primes = truncated.SMALL_PRIMES
    lower_labels = truncated.label_lower_bounds()
    labels = {p: lower_labels[p] / (1 - st.LABEL_LOSS) for p in small_primes}
    logs = {p: truncated.log_upper(p) for p in small_primes}
    deficits = {p: max(Q(0), logs[p] - labels[p]) for p in small_primes}
    label_slack = Q('0.126')
    for i, p in enumerate(small_primes):
        earlier_deficits = sum(deficits[q] for q in small_primes[i + 1:])
        # At a checked position retain the third label, not just a square test.
        assert earlier_deficits + 2 * logs[p] - 3 * labels[p] < label_slack
        if i:
            # At the next position the prime is at most the previous odd prime.
            assert earlier_deficits + logs[p] + 2 * logs[small_primes[i - 1]] - 3 * labels[p] < 0

    logarithmic_slack = Q('0.000028')
    assert label_slack < logarithmic_slack * LOWER_LOG
    shortest_column = Q('0.4735')
    assert ((common.BAD_PAIR_CUTOFF - shortest_column) * LOWER_LOG
            > common.BAD_PAIR_CUTOFF * truncated.log_upper(4) + SWITCH_WIDTH)
    sigma = Q(1, 2) - shortest_column
    epsilon = Q('0.0003')
    print('Rosser shells for Polymath Type I/II (lower, upper, delta, Type I, Type II):', flush=True)
    count = 0
    max_type_i = max_type_ii = Q(0)
    for lower, upper, delta in plain_rosser_modulus_bands():
        varpi = (upper - Q(1, 2)) / 2
        assert 0 < varpi < Q(1, 4) and 0 < delta < Q(1, 4) + varpi
        type_i = 54 * varpi + 15 * delta + 5 * sigma
        type_ii = 68 * varpi + 14 * delta
        max_type_i, max_type_ii = max(max_type_i, type_i), max(max_type_ii, type_ii)

        # Displayed powers in (5.36), prior to accounting for implicit factors.
        short_type_ii = max(shortest_column, 1 - upper - 3 * epsilon)
        first_power = 1 + 12 * varpi + Q(7, 2) * delta + Q(25, 2) * epsilon - Q(5, 2) * short_type_ii
        second_power = 8 * varpi + 3 * delta + 11 * epsilon - short_type_ii
        assert first_power <= Q('-0.000652') and second_power < Q('-0.33')
        assert max(first_power, second_power, -2 * epsilon) <= Q('-0.0006')

        print(' ', *(f'{float(value):.6f}' for value in (lower, upper, delta, type_i, type_ii)),
              flush=True)
        count += 1
    assert count == 9 and lower == SMALL_CONDUCTOR_LEVEL
    assert max_type_i == Q('0.96362') and max_type_ii == Q('0.997992')

    # Nine applications per original rectangle. A uniform C_6 <= 140 in
    # N log(N)^(-6) would suffice after the already charged small conductors.
    L = LOWER_LOG
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    normalized_target = count * (Q('0.027') * L / SWITCH_WIDTH + 2) * 140 / (normalization * L**4)
    assert normalized_target < Q('0.00012')
    print(f'Normalized charge if the uniform Type I/II constant C_6 is at most 140: '
          f'{float(normalized_target):.10g}', flush=True)


def verify_smoothed_rosser_type_i_ii():
    """Check the Fourier mass, low conductors and tails for the smoothed angle."""
    L = LOWER_LOG
    eta = SWITCH_WIDTH / 2
    radius = 4 / eta
    pi_lower = Q('3.14')
    c = truncated.PRIME_FRACTION
    b = 1 - c
    a = Q('0.47')
    shortest = Q('0.4735')
    normalization = c * common.SINGULAR_SERIES_FLOOR / 2
    log_four = truncated.log_upper(4)

    # Unit-width log blocks, including the slightly extended top block.
    lower_allowance = common.BAD_PAIR_CUTOFF * (log_four + eta) + eta
    assert lower_allowance < (common.BAD_PAIR_CUTOFF - shortest) * L
    assert Q(1, 2) - common.BAD_PAIR_CUTOFF + (lower_allowance + 2 * eta) / L < Q('0.027')
    assert log_four + 3 * eta < (Q(1, 2) - a) * L
    assert 1 + 4 * eta < truncated.log_lower(3)
    assert 2 * eta < truncated.log_lower(2)
    assert 2 * truncated.upper_sqrt(3) < 8 * a

    # G(s) is bounded by the truncated radial primitive followed by four
    # uniform kernels. Differentiate the primitive after removing e^u.
    growth = Q(common.exp_bounds(eta)[1], common.LOG_SCALE)
    primitive_integral = (growth - b - b * (eta + truncated.log_lower(4))) / c
    jump = (growth - b) / c
    assert primitive_integral < Q('0.55') and jump < Q('1.00001')
    knee = Q(5, 2)
    quarter = Q(1, 4)
    radial_mass = (knee * primitive_integral + jump * (truncated.log_upper(radius / knee) + quarter)
                   + 2 * b / (c * knee)) / pi_lower
    assert radial_mass < Q('4.6')

    # The low angular frequencies use B(u) = (1 + (u + 38 eta)/L) G(u).
    assert log_four * primitive_integral < Q('0.8')
    assert primitive_integral + (log_four + eta) * jump < 2
    multiplied_primitive = (Q('0.8') + 2 * (truncated.log_upper(radius) + quarter)) / pi_lower
    multiplied_kernel = eta * radius * Q(5, 3) / pi_lower
    low_radial_mass = (1 + 38 * eta / L) * radial_mass + (
        multiplied_primitive + primitive_integral * multiplied_kernel
    ) / L
    assert low_radial_mass < Q('4.61')

    high_angle_mass = 2 * (truncated.log_upper(radius * UPPER_LOG / 19) + quarter) / pi_lower
    fourier_mass = low_radial_mass / pi_lower + high_angle_mass * radial_mass
    assert fourier_mass < Q('59.7')

    # Fourier variables larger than N^0.025 have fourth-power tail bounds.
    frequency_exponent = Q('0.025')
    assert frequency_exponent * L > truncated.log_upper(radius)
    radial_tail_factor = jump + 2 * b / c
    assert ((1 + 38 * eta / L) * radial_tail_factor
            + (2 + 2 * eta * radial_tail_factor) / L) < 4 * pi_lower
    assert high_angle_mass + 1 / pi_lower + radial_mass / (2 * pi_lower) < 16
    blocks = Q('0.027') * L + 2

    def at_endpoint(power, saving):
        assert saving * L > power + 1
        return blocks * L**power * truncated.exp_neg_upper(saving * L)

    tail = 16 * radius**4 / normalization * (
        30 * at_endpoint(3, 4 * frequency_exponent)
        + 2 * at_endpoint(2, 4 * frequency_exponent + Q(1, 2) - PLAIN_WEIL_LEVEL)
    )
    assert tail < Q('1e-100')

    conductor_split = Q('0.04')
    assert conductor_split * UPPER_LOG < 500 < a * L
    large_sieve = 64 * fourier_mass / normalization * (
        2 * at_endpoint(2, conductor_split)
        + 3 * at_endpoint(3, a / 2)
        + 2 * at_endpoint(2, Q(1, 2) - SMALL_CONDUCTOR_LEVEL)
    )
    grh = 480 * fourier_mass / normalization * at_endpoint(
        4, Q('0.235') - conductor_split - frequency_exponent,
    )
    low_error = tail + large_sieve + grh
    assert low_error < Q('0.000001')

    # The absolute Type I/II estimate is the only remaining input. Sum its
    # bound over nine modulus shells and integrate both Fourier variables.
    assumed_constant = 190_000
    high_error = 9 * blocks * fourier_mass * assumed_constant / (normalization * L**4)
    assert high_error < Q('0.000116258')
    print(f'Smoothed angle Fourier mass: {float(fourier_mass):.8f}; '
          f'low-conductor and truncation charge: {float(low_error):.10g}', flush=True)
    print(f'Smoothed angle charge if the uniform Type I/II constant C_6 is at most 190000: '
          f'{float(high_error):.10g}', flush=True)
    return low_error, high_error


def verify_centered_type_ii_period():
    """Check the period mean, including composite long-column arguments."""
    moduli = (1, 3, 5, 7, 15, 21, 35)
    totients = {q: sum(gcd(m, q) == 1 for m in range(q)) for q in moduli}
    checks = 0
    for r in moduli:
        for q1 in moduli:
            for q2 in moduli:
                if gcd(r, q1 * q2) != 1:
                    continue
                g = gcd(q1, q2)
                period = lcm(q1, q2) * r
                for n1 in (11, 13, 17, 19):
                    for n2 in (11, 13, 17, 19):
                        actual = sum(
                            (totients[q1] * (m * n1 % q1 == 1 % q1) - (gcd(m, q1) == 1))
                            * (totients[q2] * (m * n2 % q2 == 1 % q2) - (gcd(m, q2) == 1))
                            for m in range(period)
                            if m * n1 % r == m * n2 % r == 1 % r
                        )
                        expected = (
                            (n1 % r == n2 % r) * (totients[g] * (n1 % g == n2 % g) - 1)
                        )
                        assert actual * totients[g] == expected * totients[q1] * totients[q2]
                        checks += 1
    print(f'Centered Type II zero frequency: {checks:,} exact period checks', flush=True)


def verify_centered_type_ii_zero_frequency():
    """Bound the zero-frequency contribution with the smaller common factor."""
    L0, L1 = Q(LOWER_LOG), Q(UPPER_LOG)
    split = Q('0.019')
    shortest = Q('0.4735')
    phase = Q('0.025')
    norm = Q('2.2')
    smoothing_mass = Q('1.01')
    odd_euler = Q('1.36')
    exp_neg = truncated.exp_neg_upper
    fixed_cutoff = exp_neg(249)
    assert 498 < 500 < shortest * L0
    assert Q('1.000001') < norm * Q('0.47')
    assert Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE) / 2 < odd_euler
    assert 4 * odd_euler * (1 + truncated.log_upper(2)) < 10
    assert 4 * odd_euler < 6
    assert split * L0 > 14
    assert (shortest - 2 * phase) * L0 > 18

    shell_squares = []
    for lower, upper, dense_gap in plain_rosser_modulus_bands():
        width = upper - lower
        q_exponent = upper - shortest + split + dense_gap
        assert 0 < q_exponent < Q('0.115') < shortest
        assert 0 < split + dense_gap < shortest

        def weights(L):
            return 1 + width * L / 2, 1 + dense_gap * L / 2, 1 + q_exponent * L / 2

        shell, r_mass, g_mass = weights(L0)
        leading_square = (
            9 * norm**2 * smoothing_mass * L0**10 * shell**2 * r_mass
            * g_mass * 11 * exp_neg(split * L0)
        )
        small_conductor_square = (
            9 * norm * smoothing_mass * L0**13 * shell**2 * r_mass
            * g_mass * odd_euler * (1 + L0 / 4) * 400
            * exp_neg((shortest - 2 * phase) * L0 - 249)
        )
        shell, r_mass, g_mass = weights(L1)
        reciprocal_tail_square = (
            9 * norm**2 * smoothing_mass * L1**10 * shell**2 * r_mass
            * (6 * (1 + L1 / 4) * g_mass + 2 * r_mass) * fixed_cutoff
        )
        shell_squares.append(leading_square + small_conductor_square + reciprocal_tail_square)

    shell_constants = [truncated.upper_sqrt(square) for square in shell_squares]
    assert len(shell_constants) == 9 and sum(shell_constants) < 46_641
    blocks = Q('0.027') * L0 + 2
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    fourier_factor = Q('59.7') * blocks / normalization
    zero_charge = fourier_factor * sum(shell_constants) / L0**4
    assert zero_charge < Q('0.00000318')

    # The original projection is supported on r <= N^0.481. Its additional
    # induction cofactor costs 8L after the usual direct-conductor estimate.
    def projection_term(power, saving):
        assert saving * L0 > power + 1
        return L0**power * exp_neg(saving * L0)

    projection = 8 * fourier_factor * (
        64 * (
            2 * projection_term(3, Q('0.04')) + 3 * projection_term(4, Q('0.235'))
            + 2 * projection_term(3, split)
        ) + 480 * projection_term(5, Q('0.17'))
    )
    assert projection < Q('4e-20')

    _, top, dense_gap = next(plain_rosser_modulus_bands())
    threshold = (6 * top - 2 + Q(7, 2) * (split + dense_gap)) / Q(5, 2)
    assert threshold == Q('0.4970992')
    print(f'Centered Type II zero-frequency charge: {float(zero_charge):.10g}; '
          f'factor projection: {float(projection):.10g}', flush=True)
    print(f'Highest-shell Weil leading monomial threshold before frequency allowances: '
          f'{float(threshold):.7f}', flush=True)
    return zero_charge + projection, projection, shell_squares


def verify_common_modulus_switch():
    """Check the congruence count after reversing the quotient and modulus sums."""
    checks = 0
    for n in (5, 7, 11):
        for residue in (74, 90, 123):
            if residue % n == 0:
                continue
            for multiplier in (1, 3, 7, 21):
                if gcd(n, multiplier) != 1:
                    continue
                for low in (n, n + 7):
                    for high in (low + 15, low + 39):
                        for end in (35, 50):
                            direct = sum(
                                (n * m - residue) % (h * multiplier) == 0
                                for h in range(low + 1, high + 1) for m in range(1, end + 1)
                            )
                            switched = 0
                            for sign, extent in ((1, n * end - residue), (-1, residue - n)):
                                for k in range(1, extent // (low * multiplier) + 1):
                                    if gcd(k, n) != 1:
                                        continue
                                    last = min(high, extent // (k * multiplier))
                                    target = -residue * pow(sign * k * multiplier, -1, n) % n
                                    switched += (last - target) // n - (low - target) // n
                            assert direct == switched
                            assert direct <= Q(end, multiplier) * (
                                1 + truncated.log_upper(Q(high, low))
                            )
                            checks += 1
    print(f'Common-modulus divisor switch: {checks:,} exact counting checks', flush=True)


def verify_centered_type_ii_large_common_modulus():
    """Charge the nonzero-frequency pairs with a large gcd or equal moduli."""
    L = Q(LOWER_LOG)
    shortest = Q('0.4735')
    split = Q('0.019')
    exp_neg = truncated.exp_neg_upper

    # A compact smooth convolution can equal one on the entire long prime column.
    assert truncated.log_lower(Q(1, 4) / Q(45, 1000)) > 1 + 3 * SWITCH_WIDTH
    exp_one = Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE)
    exp_width = Q(common.exp_bounds(SWITCH_WIDTH)[1], common.LOG_SCALE)
    assert exp_one * exp_width * Q('1.01') < Q('2.75')
    assert exp_width < Q('1.001')
    assert exp_neg(split * L) < Q('0.0001')
    assert Q('1.001') * (1 + exp_neg(split * L)) < Q('1.002')

    # Bound g/phi(g) for odd g <= N^0.115. Both Euler sums in the second
    # line of the proof are bounded by exp(pi^2/12) < 2.3.
    p_cut = 11_000
    small_product = prod(Q(p, p - 1) for p in primes_through(p_cut) if p > 2)
    exponent = Q('0.115') * UPPER_LOG / ((p_cut - 1) * truncated.log_lower(p_cut))
    growth = Q(common.exp_bounds(exponent)[1], common.LOG_SCALE)
    assert small_product * growth < 9
    assert Q(common.exp_bounds(Q(22, 7)**2 / 12)[1], common.LOG_SCALE) < Q('2.3')
    assert exp_one / 2 < Q('1.36')
    raw_and_mixed = (Q('2.75') + Q('1.01')) * (1 + 2 * Q('9.01') * Q('1.36'))
    both_centers = Q('2.021') * Q('4.6') * Q('1.001') * Q('1.36')**2
    assert 9 * (1 + exp_neg(split * L)) < Q('9.01')
    assert Q('2.02') + Q('1.001') * exp_neg(split * L) < Q('2.021')
    assert raw_and_mixed + both_centers < 115
    equal_constant = 2 * Q('1.001') + Q('1.002') * (2 * Q('1.36') + Q('2.3'))
    equal_slope = Q('1.001') / 2 + Q('1.002') * Q('1.36')
    assert equal_constant < Q('7.1') and equal_slope < Q('1.9')

    # The C_6 squares are polynomials of degree at most 14 times exp(-split L).
    assert split * L > 14
    base_square = (3 * Q('2.2'))**2 * L**10 * exp_neg(split * L)
    common_constant = equal_modulus_constant = Q(0)
    shell_squares = []
    for lower, upper, dense_gap in plain_rosser_modulus_bands():
        width = (upper - lower) * L
        r_mass = 1 + dense_gap * L / 2
        quotient_mass = 1 + (upper - shortest) * L / 2
        common_square = base_square * r_mass * 115 * quotient_mass * (1 + width)**2
        equal_square = base_square * r_mass * (Q('7.1') + Q('1.9') * width)
        common_constant += truncated.upper_sqrt(common_square)
        equal_modulus_constant += truncated.upper_sqrt(equal_square)
        shell_squares.append(common_square + equal_square)
    assert common_constant < 195_624 and equal_modulus_constant < 419
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    fourier_factor = Q('59.7') * (Q('0.027') * L + 2) / normalization
    common_charge = fourier_factor * common_constant / L**4
    equal_charge = fourier_factor * equal_modulus_constant / L**4
    assert common_charge < Q('0.00001330') and equal_charge < Q('0.000000029')

    # Deleting the at most two short primes dividing N, in the original error.
    assert (1 - PLAIN_WEIL_LEVEL) * L > 4 and shortest * L > 4
    deletion = 2 * fourier_factor * L**2 * (
        exp_neg((1 - PLAIN_WEIL_LEVEL) * L) + 2 * (1 + 9 * L) * exp_neg(shortest * L)
    )
    assert deletion < Q('1e-900')
    top_lower, _, top_gap = next(plain_rosser_modulus_bands())
    assert split + top_gap + (1 + SWITCH_WIDTH) / L < Q('0.01935')
    assert top_lower - Q(1, 2) - SWITCH_WIDTH / L > Q('0.02919')
    print(f'Centered Type II nonzero-frequency charges (large gcd, equal moduli below it): '
          f'{float(common_charge):.10g}, {float(equal_charge):.10g}', flush=True)
    return common_charge + equal_charge + deletion, deletion, shell_squares


def verify_centered_type_ii_equal_short_indices():
    """Charge the equal short indices in the remaining nonzero frequencies."""
    L = Q(LOWER_LOG)
    split = Q('0.019')
    shortest = Q('0.4735')
    exp_neg = truncated.exp_neg_upper
    step = Q(33, 32)
    log_step = truncated.log_lower(step)
    exp_one = Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE)
    exp_width = Q(common.exp_bounds(SWITCH_WIDTH)[1], common.LOG_SCALE)
    assert 1 / log_step < 33
    assert (1 + 33 * Q('0.0138') * L) < L
    assert Q('1.01') * (1 + exp_one * exp_width * (step - 1) / log_step) / 2 < Q('1.92')

    # The normalized nonzero Fourier mass of either integer interval is at
    # most 1+log(n); the terms with exactly one zero frequency have kernel -1.
    assert 1 + SWITCH_WIDTH + L / 2 < Q('0.501') * L
    assert 2 * Q('0.501')**2 + 6 * Q('0.501') / L * exp_neg(Q('0.18025') * L) < 1
    assert exp_width < Q('1.001') and Q('3.03') * exp_width < Q('3.04')
    assert Q('0.415') * L > 1 and Q('0.07') * L > 3
    count_tail = (Q('2.75') * L + Q('1.01')) * exp_neg(Q('0.415') * L)
    count_tail += 4 * L**3 * exp_neg(Q('0.07') * L)
    assert count_tail < Q('0.000001')
    assert Q('2.02') + Q('1.001') * exp_neg(split * L) < Q('2.021')
    assert exp_one / 2 < Q('1.36')

    assert split * L > 14
    base_square = (3 * Q('2.2'))**2 * L**10 * exp_neg(split * L)
    shell_squares = []
    for lower, upper, dense_gap in plain_rosser_modulus_bands():
        width = (upper - lower) * L
        q_exponent = upper - shortest + split + dense_gap
        assert upper - lower <= Q('0.0138') and lower >= Q('0.49')
        assert shortest - split - dense_gap >= Q('0.415')
        assert q_exponent < Q('0.09')
        r_mass = 1 + dense_gap * L / 2
        q_mass = 1 + q_exponent * L / 2
        reciprocal_totient_mass = Q('1.36') * (1 + width / 2)
        centered = (Q('1.92') * width + Q('0.000001')) * (
            q_mass * (1 + width) + 2 * reciprocal_totient_mass
        ) + Q('2.021') * reciprocal_totient_mass**2
        shell_squares.append(base_square * r_mass * centered)
    total_constant = sum(map(truncated.upper_sqrt, shell_squares))
    assert total_constant < 37_473
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    charge = Q('59.7') * (Q('0.027') * L + 2) * total_constant / (normalization * L**4)
    assert charge < Q('0.000002548')
    print(f'Centered Type II nonzero-frequency charge for the equal short indices: '
          f'{float(charge):.10g}', flush=True)
    return charge, shell_squares


def verify_distinct_short_index_switch():
    """Check the single quotient progression for the remaining raw congruences."""
    checks = 0
    for first in (17, 19, 23):
        for second in (29, 31, 37, 41):
            for common_modulus in (1, 2, 3, 4, 6):
                shift, remainder = divmod(second - first, common_modulus)
                if remainder:
                    continue
                for first_quotient, second_quotient in ((3, 5), (5, 7), (7, 9)):
                    if gcd(common_modulus, first_quotient * second_quotient) != 1:
                        continue
                    first_modulus = common_modulus * first_quotient
                    second_modulus = common_modulus * second_quotient
                    switched_modulus = first * second_quotient
                    for residue in (42, 66, 106):
                        if gcd(residue, lcm(first_modulus, second_modulus)) != 1:
                            continue
                        expected = -shift * residue * pow(
                            first_quotient * second, -1, switched_modulus
                        ) % switched_modulus
                        short_phase = -residue * pow(
                            common_modulus * first_quotient * second_quotient, -1, first
                        ) % first
                        quotient_phase = -shift * residue * pow(
                            first * first_quotient * second, -1, second_quotient
                        ) % second_quotient
                        assert expected == (
                            second_quotient * short_phase + first * quotient_phase
                        ) % switched_modulus
                        for k in range(-2 * switched_modulus, 2 * switched_modulus + 1):
                            m, remainder = divmod(residue + k * first_modulus, first)
                            actual = remainder == 0 and (second * m - residue) % second_modulus == 0
                            assert actual == (k % switched_modulus == expected)
                            checks += 1
    assert checks > 1000
    print(f'Distinct short indices after the quotient switch: {checks:,} exact checks', flush=True)


def verify_centered_quotient_projections():
    """Verify the exact integer averages over one or both coprime factors."""
    sizes = (1, 3, 5, 7)
    totients = {
        g * u: sum(gcd(m, g * u) == 1 for m in range(g * u))
        for g in sizes for u in sizes
    }

    def centered_numerator(m, residue, modulus):
        return (
            totients[modulus] * (m % modulus == residue % modulus)
            - (gcd(m, modulus) == 1)
        )

    checks = 0
    for g in sizes:
        for u1 in sizes:
            for u2 in sizes:
                if gcd(g, u1 * u2) != 1 or gcd(u1, u2) != 1:
                    continue
                q1, q2 = g * u1, g * u2
                period = g * u1 * u2
                unit_mask = [gcd(m, period) == 1 for m in range(period)]
                for b in range(q1):
                    assert sum(unit_mask[b::q1]) == totients[u2] * (gcd(b, q1) == 1)
                    checks += 1
                for b in range(g):
                    assert sum(unit_mask[b::g]) == (
                        totients[u1] * totients[u2] * (gcd(b, g) == 1)
                    )
                    checks += 1
                for a1 in (1, q1 - 1):
                    for a2 in (1, q2 - 1):
                        product = [
                            centered_numerator(m, a1, q1) * centered_numerator(m, a2, q2)
                            for m in range(period)
                        ]
                        for b in range(q1):
                            assert sum(product[b::q1]) == (
                                totients[u2] * centered_numerator(b, a1, q1)
                                * centered_numerator(b, a2, g)
                            )
                            checks += 1
                        for b in range(g):
                            assert sum(product[b::g]) == (
                                totients[u1] * totients[u2] * centered_numerator(b, a1, g)
                                * centered_numerator(b, a2, g)
                            )
                            checks += 1
                        mass_bound = (a1 % g == a2 % g) + Q(3, totients[g])
                        assert sum(map(abs, product)) <= mass_bound * totients[q1] * totients[q2]
    print(f'Centered quotient projections: {checks:,} exact finite averages', flush=True)


def verify_centered_type_ii_frequency_reduction():
    """Bound the modes trivial on both quotients and truncate the residual frequencies."""
    L = Q(LOWER_LOG)
    split = Q('0.019')
    shortest = Q('0.4735')
    exp_neg = truncated.exp_neg_upper
    nu = Q('0.003')
    wide_box = Q('0.006')
    smooth_part = Q('0.001')
    narrow_boxes = 256
    narrow_box = Q('0.003') / narrow_boxes
    assert wide_box + narrow_boxes * narrow_box + smooth_part == Q('0.01')
    assert Q('1.005') + Q('0.005') == Q('1.01')
    assert 4 / (12 * wide_box) < 56
    totient_mass = Q('1.36')
    assert Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE) / 2 < totient_mass
    projected_mass = Q('7.7')
    assert (1 + truncated.log_upper(56) / 2) * (1 + 3 * totient_mass) / 2 < projected_mass

    order = narrow_boxes + 2
    derivative_norm = 2 * (2 / wide_box) * (2 / narrow_box)**narrow_boxes
    tail_constant = 10**1140
    # Both signs cost at most 4 times the one-frequency derivative constant.
    assert 4 * derivative_norm / Q('6.28')**order < tail_constant
    tail_saving = (order - 1) * nu - Q('0.18')
    assert tail_saving == Q('0.591')
    assert Q(3, 4) * (1 + 3 * totient_mass) < 4

    assert split * L > 13
    base_square = (3 * Q('2.2'))**2 * L**10 * exp_neg(split * L)
    projected = tail = maximal_frequency = Q(0)
    projected_squares, tail_squares = [], []
    tail_scale = 10**30
    for lower, upper, dense_gap in plain_rosser_modulus_bands():
        width = upper - lower
        assert upper - shortest + split + dense_gap < Q('0.09')
        r_mass = 1 + dense_gap * L / 2
        projected_square = base_square * r_mass * (1 + width * L / 2)**2 * projected_mass
        tail_square = base_square * r_mass * 4 * tail_constant * exp_neg(tail_saving * L)
        projected_squares.append(projected_square)
        tail_squares.append(tail_square)
        projected += truncated.upper_sqrt(projected_square)
        tail += truncated.upper_sqrt(tail_scale**2 * tail_square) / tail_scale
        maximal_frequency = max(maximal_frequency, 2 * upper - 1 + split + dense_gap + nu)
    assert maximal_frequency == Q('0.080728')
    assert projected < 2749
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    conversion = Q('59.7') * (Q('0.027') * L + 2) / (normalization * L**4)
    projected_charge, tail_charge = conversion * projected, conversion * tail
    assert projected_charge < Q('0.000000187') and tail_charge < Q('1e-28')
    print(f'Centered Type II doubly trivial modes: {float(projected_charge):.10g}; '
          f'Poisson tail: {float(tail_charge):.10g}; '
          f'maximal frequency exponent: {float(maximal_frequency):.6f}', flush=True)
    return projected_charge + tail_charge, projected_squares, tail_squares


def verify_centered_type_ii_pure_centers():
    """Bound the product of the two unit-indicator centers after the frequency mask."""
    L = Q(LOWER_LOG)
    split = Q('0.019')
    shortest = Q('0.4735')
    odd_euler = Q('1.36')
    exp_neg = truncated.exp_neg_upper
    assert Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE) / 2 < odd_euler
    assert Q(common.exp_bounds(Q(22, 7)**2 / 12)[1], common.LOG_SCALE) < Q('2.3')
    # The squared constant is a polynomial of degree at most 15 times exp(-split L).
    assert split * L > 15
    base_square = (3 * Q('2.2'))**2 * L**10 * exp_neg(split * L)
    shell_squares = []
    for lower, upper, dense_gap in plain_rosser_modulus_bands():
        r_mass = 1 + dense_gap * L / 2
        moduli_mass = 1 + (upper - lower) * L / 2
        q_exponent = upper - shortest + split + dense_gap
        divisor_mass = odd_euler**2 * (1 + q_exponent * L / 2)
        # Full nonzero modes, both one-factor projections for g=1,
        # and the common-factor projection (including g=1).
        mass = moduli_mass**2 * (divisor_mass**2 + 2 * divisor_mass + Q('2.3')) / 2
        shell_squares.append(base_square * r_mass * mass)
    return shell_squares


def verify_mixed_center_divisor_projections():
    """Check the individual Möbius term under all three period projections."""
    checks = 0
    for g, u1, u2 in ((1, 3, 35), (3, 5, 7), (1, 7, 15), (5, 3, 7)):
        r = 11
        H = r * g
        d1, d2 = H * u1, H * u2
        period = H * u1 * u2
        for t in range(1, u2 + 1):
            if u2 % t:
                continue
            for residue in (1, d1 - 1):
                term = [m % d1 == residue and m % t == 0 for m in range(period)]
                for m in range(d1):
                    assert t * sum(term[m::d1]) == u2 * (m == residue)
                    checks += 1
                for m in range(d2):
                    assert sum(term[m::d2]) == (m % H == residue % H and m % t == 0)
                    checks += 1
                for m in range(H):
                    assert t * sum(term[m::H]) == u2 * (m == residue % H)
                    checks += 1
    print(f'Mixed Möbius term projections: {checks:,} exact finite averages', flush=True)


def verify_centered_type_ii_mixed_divisor_tail(cutoffs):
    """Bound the mixed terms above each shell's divisor cutoff."""
    L = Q(LOWER_LOG)
    split, shortest = map(Q, ('0.019', '0.4735'))
    odd_euler = Q('1.36')
    exp_neg = truncated.exp_neg_upper
    assert min(split, *cutoffs) * L > 14
    step = Q(33, 32)
    log_step = truncated.log_lower(step)
    exp_one = Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE)
    exp_width = Q(common.exp_bounds(SWITCH_WIDTH)[1], common.LOG_SCALE)
    assert exp_width < Q('1.001')
    assert 1 / log_step < 33
    assert Q('1.01') * (1 + exp_one * exp_width * (step - 1) / log_step) / 2 < Q('1.92')
    assert (1 + 33 * Q('0.0138') * L) < L
    assert 1 + SWITCH_WIDTH + Q('0.59') * L < Q('0.591') * L
    # The two incomplete Fourier sums, and then the term with one zero frequency.
    assert 3 * Q('0.591')**2 + 6 * Q('0.591') / L * exp_neg(Q('0.18025') * L) < 2
    # Reuse the explicit divisor bound in verify_spectral_packet_factor.
    exp_eleven = Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE)**11
    assert Q('0.10375') * L > 3
    count_tail = (Q('2.75') * L + Q('1.01')) * exp_neg(Q('0.49') * L)
    count_tail += 16 * exp_eleven * L**3 * exp_neg(Q('0.10375') * L)
    assert count_tail < Q('0.000001')

    base_square = (3 * Q('2.2'))**2 * L**10
    split_saving = exp_neg(split * L)
    shell_squares = []
    for (lower, upper, dense_gap), cutoff in zip(plain_rosser_modulus_bands(), cutoffs, strict=True):
        cutoff_saving = exp_neg(cutoff * L)
        width = (upper - lower) * L
        r_mass = 1 + dense_gap * L / 2
        moduli_mass = 1 + width / 2
        q_exponent = upper - shortest + split + dense_gap
        q_mass = 1 + q_exponent * L / 2
        assert lower >= Q('0.49') and upper - lower <= Q('0.0138')
        assert q_exponent < Q('0.09')
        congruence = (
            4 * odd_euler**2 * moduli_mass * (Q('1.92') * width + Q('0.000001')) * cutoff_saving
        )
        retained_divisor = odd_euler**2 * q_mass * moduli_mass**2 * split_saving
        common_projection = 2 * odd_euler**3 * q_mass * moduli_mass**2 * split_saving * cutoff_saving
        shell_squares.append(base_square * r_mass * (congruence + retained_divisor + common_projection))
    top_lower, _, _ = next(plain_rosser_modulus_bands())
    assert top_lower - Q(1, 2) - SWITCH_WIDTH / L - cutoffs[0] > Q('0.01169')
    return shell_squares


def verify_centered_type_ii_combined_budget(plain_main, low_charge, projection, deletion,
                                           zero_squares, modulus_squares, short_squares,
                                           projected_squares, tail_squares, center_squares,
                                           mixed_squares, top_tighter_mixed_squares):
    """Add the variance bounds before taking the one Cauchy square root."""
    L = Q(LOWER_LOG)
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2
    conversion = Q('59.7') * (Q('0.027') * L + 2) / (normalization * L**4)
    prior_squares = [
        # Adding the full Fourier tail and subtracting the masked PP tail
        # cost at most one copy of the known tail square each.
        zero + modulus + short + projected + 2 * tail + center
        for zero, modulus, short, projected, tail, center in zip(
            zero_squares, modulus_squares, short_squares,
            projected_squares, tail_squares, center_squares, strict=True
        )
    ]
    assert len(prior_squares) == 9
    print('Per-shell C_6 bounds including the product of the two centers: '
          + ', '.join(str(-(-v.numerator // v.denominator))
                      for v in map(truncated.upper_sqrt, prior_squares)), flush=True)
    for constant, floor in ((190_000, Q('0.00001368')), (210_000, Q('0.00000192'))):
        high_charge = conversion * sum(
            truncated.upper_sqrt(constant**2 + square) for square in prior_squares
        )
        margin = PAIR_BUDGET - plain_main - low_charge - projection - deletion - high_charge
        assert margin > floor
        print(f'Combined Type II margin at remaining C_6={constant}: {float(margin):.10g}',
              flush=True)
    cases = (
        ('uniform mixed-divisor cutoff', mixed_squares, 190_000, Q('0.000012')),
        ('uniform mixed-divisor cutoff', mixed_squares, 210_000, Q('0.00000069')),
        ('tighter cutoffs in the top two shells', top_tighter_mixed_squares, 210_000, Q('0.00000025')),
    )
    for label, mixed, constant, floor in cases:
        high_charge = conversion * sum(
            truncated.upper_sqrt(constant**2 + prior + mixed_square + 162 * tail)
            for prior, mixed_square, tail in zip(prior_squares, mixed, tail_squares, strict=True)
        )
        margin = PAIR_BUDGET - plain_main - low_charge - projection - deletion - high_charge
        assert margin > floor
        print(f'Type II margin with {label} at remaining C_6={constant}: '
              f'{float(margin):.10g}', flush=True)


def core_column_norm(core_upper_exponent, at_endpoint):
    """Bound the product of the two Mellin-shifted prime column norms."""
    L = LOWER_LOG
    eta = CORE_SMOOTHING
    a0 = common.BAD_PAIR_CUTOFF
    q_lo = 1 - core_upper_exponent - (truncated.log_upper(4) + eta) / L
    q_hi = 1 - a0 + 2 * eta / L
    assert Q('0.47') < min(a0, q_lo) and q_hi < 1
    harmonic_error = at_endpoint(1, Q('0.47') / 2) * 5
    prime_norm = truncated.upper_sqrt(
        (truncated.log_upper(core_upper_exponent / a0) + harmonic_error)
        * (truncated.log_upper(q_hi / q_lo) + harmonic_error)
    )
    norm_limit = Q('0.041') if core_upper_exponent <= Q('0.494') else Q('0.047')
    assert prime_norm < norm_limit
    return prime_norm


def projected_core_leading(prime_norm, at_endpoint):
    """Return the scale of the 2D term in the projected conductor bound."""
    cutoff = CORE_PROJECTED_CONDUCTOR
    cofactor_cutoff = CORE_PROJECTED_COFACTOR
    assert SMALL_CONDUCTOR_LEVEL < cutoff < Q(1, 2)
    assert 0 < cofactor_cutoff < RESTRICTED_LEVEL - cutoff
    # The odd Euler product for the cofactor bounds is at most exp(1)/2.
    assert Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE) / 2 < Q('1.36')
    cofactor_mass = Q('1.36') * (
        3 * at_endpoint(2, Q(1, 2) - cutoff)
        + (RESTRICTED_LEVEL - cutoff) / 2 * at_endpoint(3, Q(1, 2) - cutoff)
        + 2 * at_endpoint(2, Q(1, 2) - RESTRICTED_LEVEL + cofactor_cutoff)
    )
    return 2 * prime_norm * cofactor_mass


def raw_core_high_conductors(modulus_cutoff, prime_norm, at_endpoint):
    """Charge conductors above N^0.49 on raw moduli at most N^modulus_cutoff."""
    assert SMALL_CONDUCTOR_LEVEL < modulus_cutoff < Q(1, 2)
    # For f > N^0.49 every inducing modulus has its largest sieve prime p in f.
    # The restricted large sieve replaces T^2 by T^2/p within each p group.
    prime_mass = (truncated.log_upper(RESTRICTED_CUTOFF / LARGEST_PRIME_SPLIT)
                  + 5 * at_endpoint(1, LARGEST_PRIME_SPLIT / 2))
    assert prime_mass < Q('0.607')
    euler_bound = Q('1.36')
    assert Q(common.exp_bounds(Q(1))[1], common.LOG_SCALE) / 2 < euler_bound
    return (
        16 * at_endpoint(3, SMALL_CONDUCTOR_LEVEL - Q('0.027') / 2 - RESTRICTED_CUTOFF)
        + 24 * at_endpoint(4, Q('0.47') / 2 - RESTRICTED_CUTOFF)
        + 2 * euler_bound * prime_norm * prime_mass * at_endpoint(2, Q(1, 2) - modulus_cutoff)
    )


def raw_core_largest_prime_projection(fourier_mass, normalization, at_endpoint):
    """Charge the correction for centering additively at the largest sieve prime."""
    cofactor_level = RESTRICTED_LEVEL - LARGEST_PRIME_SPLIT
    assert cofactor_level == Q('0.45')
    assert (truncated.log_upper(RESTRICTED_CUTOFF / LARGEST_PRIME_SPLIT)
            + 5 * at_endpoint(1, LARGEST_PRIME_SPLIT / 2)) < 1
    # For each p, the remaining moduli have level 0.45 and weights at most 1.
    progression = fourier_mass * (
        16 * at_endpoint(3, Q('0.04') - Q('0.027') / 2)
        + 24 * at_endpoint(4, Q('0.47') / 2)
        + 16 * at_endpoint(3, Q(1, 2) - cofactor_level)
    ) + 10**9 * at_endpoint(5, Q('0.47') / 2 - Q('0.04'))
    # The difference between 1/p and 1/(p-1) has a telescoping prime tail.
    principal = 24 * fourier_mass * at_endpoint(3, LARGEST_PRIME_SPLIT - Q('0.027') / 2)
    correction = (progression + principal) / normalization
    assert correction < Q('1e-38')
    return correction


def raw_core_variance_reductions(core_upper_exponent, prime_norm, fourier_mass, normalization,
                                 at_endpoint):
    """Charge short-prime pairs with small differences or large common moduli."""
    L = LOWER_LOG
    long_exponent = Q('0.527')
    product_exponent = Q('1.022')
    assert Q(10, 19) < long_exponent
    assert core_upper_exponent + long_exponent <= product_exponent
    divisor_constant = 60_000
    assert 1 / Q(common.exp_bounds(Q(-11))[0], common.LOG_SCALE) < divisor_constant

    # Remove r | N so that the integer outer variable can never satisfy rv = N.
    assert 3 * common.BAD_PAIR_CUTOFF > 1
    deleted = (
        8 * divisor_constant * at_endpoint(2, 1 - long_exponent - Q(1, 8))
        + 64 * at_endpoint(3, 1 - long_exponent)
        + 4 * at_endpoint(2, 1 - RESTRICTED_LEVEL)
        + 32 * at_endpoint(3, Q(1))
    ) / normalization
    assert deleted < Q('1e-650')

    # Use tau(n)^2 <= 13 sum_{a|n, a<=sqrt(n)} tau_7(a) and count a by
    # residue classes. This estimates the mean before taking Cauchy roots.
    divisor_log_scale = Q('0.512')
    assert product_exponent * L / 2 + truncated.log_upper(3) / 2 < divisor_log_scale * L
    assert (1 + 7 / (divisor_log_scale * L))**7 < 2
    reciprocal_majorant = divisor_log_scale**7 / factorial(7)
    assert 256 < 2 * reciprocal_majorant * L**5

    def mean_at_endpoint(saving):
        assert saving * L > Q(11, 2)
        return truncated.upper_sqrt(L) * at_endpoint(5, saving)

    difference_exponent = Q('0.448')
    close = (truncated.upper_sqrt(630 * reciprocal_majorant) * prime_norm * fourier_mass
             * mean_at_endpoint((1 - long_exponent - difference_exponent) / 2) / normalization)
    assert close + deleted < Q('0.000001')
    projected_close = close * Q('1.607') * truncated.upper_sqrt(Q(104, 210))
    assert projected_close + deleted < Q('0.000001')

    # For g=(d_1,d_2)>N^0.10, average tau(|N-r_1*v|/g)^2 on the v progression.
    # The two resulting g tails are bounded by 2/G and 3/sqrt(G).
    gcd_exponent = Q('0.10')
    actual_exponent = core_upper_exponent + max(long_exponent - gcd_exponent,
                                               (product_exponent - gcd_exponent) / 2)
    assert 16 * Q('1.36') * 22 < 480
    centered_exponent = long_exponent + RESTRICTED_LEVEL - gcd_exponent
    large_gcd = prime_norm * fourier_mass / normalization * (
        truncated.upper_sqrt(520 * reciprocal_majorant) * mean_at_endpoint((1 - actual_exponent) / 2)
        + truncated.upper_sqrt(480) * at_endpoint(3, (1 - centered_exponent) / 2)
    )
    assert large_gcd < Q('1e-10')

    # The common-period mean is a prime character square modulo g.
    # Use the smoothed explicit formula and a difference of length x^(3/4).
    assert Q('0.582') * gcd_exponent * L + 18 + (3 * L + 100) * at_endpoint(0, Q('0.47') / 2) < L
    assert 2 * at_endpoint(1, Q('0.47') / 4) < 1
    assert 8 * 7 / Q('0.47') + 2 < 128
    assert 128**2 * 2 < 182**2 and 1 + RESTRICTED_LEVEL * L < L
    # When removing close pairs from the period mean, retain r_1=r_2 mod g.
    assert at_endpoint(1, difference_exponent) < 1 and 4 + 1 + 6 * Q('1.36') < 14
    period_mean = (182 * 10**7 * at_endpoint(4, Q('0.11'))
                   + truncated.upper_sqrt(28) * prime_norm * fourier_mass
                   * at_endpoint(3, (1 - long_exponent - difference_exponent) / 2)) / normalization
    assert period_mean < Q('1e-12')
    return close + deleted, large_gcd, period_mean


def centered_core_variance_reductions(core_upper_exponent, prime_norm, fourier_mass,
                                       normalization, at_endpoint):
    """Bound deletions and Poisson tails after additive centering at the largest prime."""
    L = LOWER_LOG
    slice_width = Q('0.006')
    assert core_upper_exponent - common.BAD_PAIR_CUTOFF < 4 * slice_width
    assert slice_width * L > truncated.log_upper(4) + 3 * CORE_SMOOTHING
    assert Q(10, 19) * L + 2 * CORE_SMOOTHING < Q('0.527') * L
    smoothing_upper = Q(common.exp_bounds(2 * CORE_SMOOTHING)[1], common.LOG_SCALE)
    assert smoothing_upper < 2

    long_exponent = Q('0.527')
    prime_exponent = LARGEST_PRIME_SPLIT
    difference_exponent = Q('0.448')
    root_product_exponent = (1 + slice_width) / 2
    root_quotient_exponent = root_product_exponent - prime_exponent / 2
    assert long_exponent - prime_exponent < root_quotient_exponent
    divisor_log_scale = Q('0.512')
    assert root_product_exponent * L + truncated.log_upper(2) < divisor_log_scale * L
    assert (1 + 7 / (divisor_log_scale * L))**7 < 2
    reciprocal_majorant = divisor_log_scale**7 / factorial(7)
    sieve_prime_mass = Q('0.607')
    assert (truncated.log_upper(RESTRICTED_CUTOFF / prime_exponent)
            + 5 * at_endpoint(1, prime_exponent / 2)) < sieve_prime_mass

    # At most two long windows overlap. The smoothed integer interval has
    # length at most 4N^0.527 and |N-rv| <= 4N^1.006 on each window.
    conversion = truncated.upper_sqrt(2) * fourier_mass * prime_norm / normalization

    def divisor_charge(coefficient, exponent):
        saving = (1 - exponent) / 2
        assert saving * L > Q(11, 2)
        return (conversion * truncated.upper_sqrt(coefficient * reciprocal_majorant * L)
                * at_endpoint(5, saving))

    close = divisor_charge(3 * 156 * (1 + sieve_prime_mass)**2,
                           long_exponent + difference_exponent)
    assert close < Q('0.00000089')

    assert 2 * 26 * (8 + 6) == 728
    assert 2 * 26 * 12 * (1 + sieve_prime_mass) * sieve_prime_mass < 612
    assert 2 * 156 == 312
    kept = divisor_charge(728 * (1 + sieve_prime_mass)**2,
                          core_upper_exponent + root_quotient_exponent)
    one_removed = divisor_charge(612, core_upper_exponent
                                 + (root_quotient_exponent + root_product_exponent) / 2)
    both_removed = divisor_charge(312, core_upper_exponent + long_exponent - prime_exponent)
    large_gcd = kept + one_removed + both_removed
    assert large_gcd < Q('6.4e-9')

    # The shared modulus of a surviving pair is larger than the long window.
    assert (2 * core_upper_exponent - prime_exponent - long_exponent) * L > truncated.log_upper(2)
    # For floor(L) uniform kernels, the Fourier bound beyond 4L/3 has ratio
    # at most 1/2. A denominator at most 3V/(2L) has ratio at most 3/pi.
    assert truncated.log_lower(2) > Q('0.69')
    assert truncated.log_lower(Q(157, 150)) > Q('0.045')
    frequency_tail = (conversion * truncated.upper_sqrt(8)
                      * at_endpoint(2, (1 - 2 * RESTRICTED_LEVEL - core_upper_exponent
                                        + Q('0.69')) / 2))
    assert frequency_tail < Q('1e-86')
    divisor_harmonic = Q('1.101')
    assert 1 + 2 * RESTRICTED_LEVEL * L < divisor_harmonic * L
    low_denominator = (4 * conversion * divisor_harmonic**3
                       * at_endpoint(5, (Q('0.045') - slice_width) / 2))
    assert low_denominator < Q('1e-19')
    return close, large_gcd, frequency_tail + low_denominator


def core_congruence_reduction(prime_norm, fourier_mass, normalization, at_endpoint):
    """Pay for the local principal term and discarded raw congruences."""
    euler_bound = Q('1.36')
    column_saving = Q('0.47') / 2
    product_loss = Q('0.027') / 2
    assert CORE_PROJECTED_CONDUCTOR - RESTRICTED_CUTOFF > Q('0.30')

    # With p principal, the conductor drops to m <= N^0.55/(ps).
    # The remaining weight 1/phi(p) makes the leading p-sum a tail.
    local_principal = fourier_mass / normalization * (
        8**2 * (2 * at_endpoint(4, Q('0.30') - product_loss)
                + 3 * at_endpoint(5, column_saving))
        + 4 * euler_bound * prime_norm
        * at_endpoint(2, Q(1, 2) - RESTRICTED_LEVEL + LARGEST_PRIME_SPLIT)
    )
    assert local_principal < Q('1e-85')

    # In the CRT expansion c=f/t, then the induced conductor is c/u.
    # Keep 1/(stu) in the leading term for t > N^0.0563 or c <= N^0.49.
    log_scale = (RESTRICTED_LEVEL - SMALL_CONDUCTOR_LEVEL) / 2
    low_raw = sum(
        coefficient * log_scale**degree * at_endpoint(2 + degree, Q(1, 2) - SMALL_CONDUCTOR_LEVEL)
        for degree, coefficient in enumerate((15, 11, 5, 1))
    )
    large_mobius_divisor = at_endpoint(2, Q(1, 2) - RESTRICTED_LEVEL + CORE_PROJECTED_COFACTOR)
    discarded = fourier_mass / normalization * (
        8**3 * (2 * at_endpoint(5, Q('0.04') - product_loss)
                + 3 * at_endpoint(6, column_saving))
        + 2 * euler_bound**3 * prime_norm * (2 * large_mobius_divisor + low_raw)
    )
    discarded += 64 * 10**9 / normalization * at_endpoint(7, column_saving - Q('0.04'))
    assert discarded < Q('0.000057')
    return local_principal + discarded


def verify_smooth_core(core_main, small_conductor_error, density, edge_density, *,
                       high_conductor_budget=CORE_HIGH_CONDUCTOR_BUDGET,
                       core_upper_exponent=None, project_core=False, raw_modulus_cutoff=None):
    """Bound the mixed sieve with a smooth core and a low-level complement."""
    L = LOWER_LOG
    a = Q('0.47')
    a0 = common.BAD_PAIR_CUTOFF
    eta = CORE_SMOOTHING
    assert 2 * eta < SWITCH_WIDTH
    omega = SWITCH_WIDTH + 13 * st.BOX
    log_four = truncated.log_upper(4)
    assert a0 * (L - log_four) - omega > a * L
    assert (Q(1, 2) - a0) * L > log_four / 2 + (2 * a0 + Q(1, 2)) * eta + 2 * CORE_TRANSITION
    left_length = a0 * (log_four + 2 * eta) + CORE_TRANSITION + 2 * (SWITCH_WIDTH + st.BOX)
    low_level_mass = left_length / (a**2 * L)
    if core_upper_exponent is None:
        right_length = (log_four + eta) / 2 + CORE_TRANSITION + 2 * (SWITCH_WIDTH + st.BOX)
        low_level_mass += right_length / (a**2 * L)
    else:
        assert (Q(1, 2) - core_upper_exponent) * L > (log_four + eta) / 2
        assert (core_upper_exponent - a0) * L > 2 * a0 * eta + 2 * CORE_TRANSITION
        total_log_min = L - log_four - omega
        angle_lo = (core_upper_exponent * L - CORE_TRANSITION - SWITCH_WIDTH - st.BOX) / (L + omega)
        angle_hi = (1 + (SWITCH_WIDTH + 2 * st.BOX) / total_log_min) / 2
        assert 0 < angle_lo < angle_hi < 1
        tail_angle = truncated.log_upper(angle_hi * (1 - angle_lo) / ((1 - angle_hi) * angle_lo))
        low_level_mass += L / total_log_min * tail_angle
        separation = 1 - 2 * core_upper_exponent - Q('0.0004')
        assert Q('0.0004') * L > log_four + eta
        print(f'High-conductor core r <= N^{float(core_upper_exponent):g}, q/r > N^{float(separation):g}',
              flush=True)
    radial = sum(mass for _, _, mass in weighted_radial_intervals(omega, pieces=32))
    assert edge_density > density
    edge_charge = (edge_density - density) * (1 + common.RELATIVE_ALLOWANCE) * radial * low_level_mass

    # The unweighted prime columns, after multiplication by p^(-1/2), each
    # have squared norm below 1. With X,Y their upper endpoints, XY <= 2N^(1+.027).
    assert Q(1, 2) - a0 < Q('0.027')
    assert (Q('0.54') - (1 - a)) * L > truncated.log_upper(2)
    assert truncated.log_upper(Q('0.54') / a) + 4 * L * truncated.exp_neg_upper(a * L / 2) < 1
    J = truncated.verify_product_fourier(eta, smooth_kernel=True)
    normalization = truncated.PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR / 2

    def at_endpoint(power, saving):
        assert saving * L > power
        return L**power * truncated.exp_neg_upper(saving * L)

    if project_core:
        assert core_upper_exponent is not None
        prime_norm = core_column_norm(core_upper_exponent, at_endpoint)
        leading = projected_core_leading(prime_norm, at_endpoint)
    else:
        leading = 16 * at_endpoint(3, Q(1, 2) - SMALL_CONDUCTOR_LEVEL)
    large_sieve = J * (16 * at_endpoint(3, Q('0.04') - Q('0.027') / 2)
                       + 24 * at_endpoint(4, a / 2) + leading)
    small_grh = 10**9 * at_endpoint(5, a / 2 - Q('0.04'))
    core_low = (large_sieve + small_grh) / normalization
    assert core_low < (Q('0.00023') if project_core else Q('0.00000040'))
    centered_core_low = None
    if raw_modulus_cutoff is not None:
        assert not project_core and core_upper_exponent is not None
        assert core_upper_exponent <= raw_modulus_cutoff
        prime_norm = core_column_norm(core_upper_exponent, at_endpoint)
        core_low += J * raw_core_high_conductors(raw_modulus_cutoff, prime_norm, at_endpoint) / normalization
        projection = raw_core_largest_prime_projection(J, normalization, at_endpoint)
        centered_close, centered_gcd, centered_tail = centered_core_variance_reductions(
            core_upper_exponent, prime_norm, J, normalization, at_endpoint
        )
        centered_core_low = core_low + Q('1e-650') + projection + centered_close + centered_gcd + centered_tail
        print('Largest-prime centered variance charges (projection, close pairs, large gcd, Poisson tails):',
              *(f'{float(value):.10g}' for value in (projection, centered_close, centered_gcd, centered_tail)),
              flush=True)
        print(f'The remaining raw moduli satisfy d > N^{float(raw_modulus_cutoff):g} >= r', flush=True)
        close, large_gcd, period_mean = raw_core_variance_reductions(
            core_upper_exponent, prime_norm, J, normalization, at_endpoint
        )
        core_low += close + large_gcd + period_mean
        print(f'Original-scale equal and close short pairs: {float(close):.10g}', flush=True)
        print(f'Original-scale pairs with shared modulus factor above N^0.10: {float(large_gcd):.10g}',
              flush=True)
        print(f'Original-scale common-period mean: {float(period_mean):.10g}', flush=True)
    total = core_main + edge_charge + small_conductor_error + core_low + high_conductor_budget
    assert total < PAIR_BUDGET
    print(f'Extra main term for the low-level complement: {float(edge_charge):.10f}', flush=True)
    print(f'Core proved progression error: {float(core_low):.10g}', flush=True)
    print(f'Margin if the smooth core high-conductor estimate holds: {float(PAIR_BUDGET - total):.10f}')
    if centered_core_low is not None:
        centered_margin = PAIR_BUDGET - total + core_low - centered_core_low
        assert centered_margin > Q('0.00005')
        print(f'Margin if the truncated centered Poisson sum satisfies the budget: {float(centered_margin):.10f}')
    if project_core:
        correction = core_congruence_reduction(prime_norm, J, normalization, at_endpoint)
        assert total + correction < PAIR_BUDGET
        print(f'Correction for the raw congruence sum: {float(correction):.10g}', flush=True)
        print(f'Margin if the raw congruence bound holds: {float(PAIR_BUDGET - total - correction):.10f}',
              flush=True)


if __name__ == '__main__':
    second_size = verify_medium_capacities()
    verify_reciprocity_phase(second_size)
    verify_spectral_packet_factor()
    verify_projected_dispersion()
    verify_common_factor_split()
    assert bad_pair_main_bound(verify_density()) + Q('0.023') < PAIR_BUDGET
    print('Restricted level and largest-prime split', flush=True)
    verify_restricted_support()
    restricted_second_size = verify_medium_capacities(restricted=True)
    diagonal_coefficient = verify_medium_diagonal(restricted_second_size)
    verify_medium_gcd_reduction(diagonal_coefficient)
    restricted_density = verify_density(restricted_cap, RESTRICTED_DENSITY_BOUND, RESTRICTED_CUTOFF)
    restricted_main = bad_pair_main_bound(restricted_density)
    restricted_low = verify_small_conductors()
    restricted_total = restricted_main + restricted_low + HIGH_CONDUCTOR_BUDGET
    assert restricted_total < PAIR_BUDGET
    print(f'Margin if the high-conductor estimate holds: {float(PAIR_BUDGET - restricted_total):.10f}')
    print('Coarse rectangular blocks', flush=True)
    assert COARSE_SWITCH_WIDTH == 100 * SWITCH_WIDTH
    coarse_main = bad_pair_main_bound(restricted_density, COARSE_SWITCH_WIDTH)
    coarse_low = verify_small_conductors(COARSE_SWITCH_WIDTH)
    assert coarse_low < Q('0.000000330')
    coarse_total = coarse_main + coarse_low + COARSE_HIGH_CONDUCTOR_BUDGET
    assert coarse_total < PAIR_BUDGET
    print(f'Margin if the coarse high-conductor estimate holds: {float(PAIR_BUDGET - coarse_total):.10f}')
    print('Smooth core and low-level end blocks', flush=True)
    edge_density = verify_density(edge_cap, EDGE_DENSITY_BOUND, SMALL_CONDUCTOR_LEVEL / 3)
    verify_smooth_core(restricted_main, restricted_low, restricted_density, edge_density)
    print('Exclude near-equal factors from the high-conductor core', flush=True)
    verify_smooth_core(restricted_main, restricted_low, restricted_density, edge_density,
                       high_conductor_budget=Q('0.0025'), core_upper_exponent=Q('0.494'))
    print('Project out medium conductors and large induction cofactors', flush=True)
    verify_smooth_core(restricted_main, restricted_low, restricted_density, edge_density,
                       high_conductor_budget=Q('0.0025'), core_upper_exponent=Q('0.494'),
                       project_core=True)

    print('Estimate small raw moduli by grouping conductors by their largest sieve prime', flush=True)
    verify_smooth_core(restricted_main, restricted_low, restricted_density, edge_density,
                       high_conductor_budget=Q('0.0032'), core_upper_exponent=Q('0.494'),
                       raw_modulus_cutoff=Q('0.4944'))
    verify_smooth_core(restricted_main, restricted_low, restricted_density, edge_density,
                       high_conductor_budget=Q('0.0036'), core_upper_exponent=Q('0.495'),
                       raw_modulus_cutoff=Q('0.495'))

    largest_prime_split = Q('0.125')
    verify_restricted_support(largest_prime_split=largest_prime_split)
    larger_prime_density = verify_density(
        lambda u: min(cap(u), SMALL_CONDUCTOR_LEVEL if u <= largest_prime_split else RESTRICTED_LEVEL),
        Q('7.448'), RESTRICTED_CUTOFF, largest_prime_split=largest_prime_split,
    )
    verify_smooth_core(bad_pair_main_bound(larger_prime_density), restricted_low,
                       larger_prime_density, edge_density, high_conductor_budget=Q('0.0015'),
                       core_upper_exponent=Q('0.497'), project_core=True)

    print('Lower modulus ceiling for the smooth core', flush=True)
    verify_restricted_support(NARROW_CORE_LEVEL)
    verify_medium_capacities(restricted=True, level_limit=NARROW_CORE_LEVEL)
    narrow_density = verify_density(lambda t: min(restricted_cap(t), NARROW_CORE_LEVEL),
                                    NARROW_CORE_DENSITY_BOUND, NARROW_CORE_LEVEL / 3)
    verify_smooth_core(bad_pair_main_bound(narrow_density), restricted_low, narrow_density, edge_density,
                       high_conductor_budget=NARROW_CORE_HIGH_CONDUCTOR_BUDGET)

    marked_limit = Q('0.533')
    verify_restricted_support(marked_limit)
    marked_density = verify_density(lambda t: min(restricted_cap(t), marked_limit),
                                    Q('7.532'), marked_limit / 3)
    verify_smooth_core(bad_pair_main_bound(marked_density), restricted_low, marked_density, edge_density,
                       high_conductor_budget=Q('0.0012'))

    # Standard upper Rosser sieve at s=2 for the entire rectangular majorant.
    # Its high-conductor sum includes the edge blocks with the same weights.
    for plain_limit, high_budget in ((Q('0.5298'), Q('0.00018')), (PLAIN_WEIL_LEVEL, Q('0.00012'))):
        plain_level = (1 - st.LABEL_LOSS) * plain_limit
        assert SMALL_EXPONENT < plain_level / 2 < Q('0.47')
        plain_main = bad_pair_main_bound(4 / plain_level, sieving_exponent=plain_level / 2)
        plain_residual = PAIR_BUDGET - plain_main - restricted_low - high_budget
        assert plain_residual > Q('0.000005')
        print(f'Uniform rectangular sieve at {float(plain_limit)}, '
              f'conditional margin {float(plain_residual):.10f}')
    verify_plain_rosser_type_i_ii()
    smooth_low, smooth_high = verify_smoothed_rosser_type_i_ii()
    assert PAIR_BUDGET - plain_main - smooth_low - smooth_high > Q('0.000015')
    verify_centered_type_ii_period()
    zero_charge, projection, zero_squares = verify_centered_type_ii_zero_frequency()
    assert PAIR_BUDGET - plain_main - smooth_low - zero_charge - smooth_high > Q('0.000016')
    verify_common_modulus_switch()
    removed_charge, deletion, modulus_squares = verify_centered_type_ii_large_common_modulus()
    equal_short_charge, short_squares = verify_centered_type_ii_equal_short_indices()
    verify_distinct_short_index_switch()
    verify_centered_quotient_projections()
    frequency_charge, projected_squares, tail_squares = verify_centered_type_ii_frequency_reduction()
    narrowed_margin = (
        PAIR_BUDGET - plain_main - smooth_low - zero_charge - removed_charge
        - equal_short_charge - frequency_charge - smooth_high
    )
    assert narrowed_margin > Q('0.00000041')
    print(f'Margin if the remaining nonzero-frequency bound holds: {float(narrowed_margin):.10g}',
          flush=True)
    center_squares = verify_centered_type_ii_pure_centers()
    verify_mixed_center_divisor_projections()
    cutoff = Q('0.0175')
    mixed_squares = verify_centered_type_ii_mixed_divisor_tail((cutoff,) * 9)
    top_tighter_mixed_squares = verify_centered_type_ii_mixed_divisor_tail(
        (Q('0.015'), Q('0.0155')) + (cutoff,) * 7
    )
    verify_centered_type_ii_combined_budget(
        plain_main, smooth_low, projection, deletion, zero_squares, modulus_squares,
        short_squares, projected_squares, tail_squares, center_squares,
        mixed_squares, top_tighter_mixed_squares,
    )

    print('Refined sieve cap for aggregating the variance terms', flush=True)
    assert 5 * RESTRICTED_CUTOFF < REFINED_SQUARE_CAP < LEVEL_SCALE
    refined_second_size = verify_medium_capacities(
        restricted=True, square_cap=REFINED_SQUARE_CAP, reserve=REFINED_RESERVE,
    )
    verify_zero_difference_aggregation(refined_second_size, diagonal_coefficient)
    verify_retained_completion()
    verify_tight_poisson_cutoff(refined_second_size)
    verify_prime_factor_correlation()
    verify_joint_prime_phase()
    verify_joint_difference_packets()
    verify_distinct_prime_correlation()
    refined_density = verify_density(refined_cap, REFINED_DENSITY_BOUND, RESTRICTED_CUTOFF)
    refined_main = bad_pair_main_bound(refined_density)
    verify_smooth_core(refined_main, restricted_low, refined_density, edge_density,
                       high_conductor_budget=REFINED_HIGH_CONDUCTOR_BUDGET)
    verify_smooth_core(refined_main, restricted_low, refined_density, edge_density,
                       high_conductor_budget=Q('0.0021'), core_upper_exponent=Q('0.4955'))
