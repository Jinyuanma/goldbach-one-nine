"""Verify the large-N certificate using primes p <= 3N/4 and Rosser prefix slack."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product
from math import isqrt, perm, prod
import json

import verify_chen_one_nine_half_level as common
import verify_chen_one_nine_stratified as st
from verify_chen_one_nine_stratified_headfree import (
    HEADFREE_COEFFICIENTS, exp_neg_upper, log_lower, log_upper,
)

PRIME_FRACTION = Q(3, 4)
LOWER_LOG = 34_150
ORDINARY_LEVEL = Q('0.4989575')
SWITCH_LEVEL = Q('0.4989775')
SWITCH_WIDTH = Q('0.00004')
RESIDUAL = Q('0.00004')
ORDINARY_MASS_CORRECTION = Q('1.27')
RADIAL_PIECES = 4
RELATIVE = Q('1.000001')
MERTENS_LOSS = Q(1, 10**10)

# Caps relative to N^(t/(1-epsilon)), by least sieve prime. The last cap
# covers every least prime at least 23.
SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 19)
SUPPORT_CAPS = tuple(map(Q, ('0.38', '0.162', '0.096', '0.074', '0.057',
                             '0.047', '0.039', '0.034')))
ORDINARY_MODULUS_MASS = Q('0.0334')
FOLDED_PRIMES = (3, 5, 7, 11)
FOLDED_MODULUS_MASS = Q('0.001062')
SWITCH_MODULUS_AVERAGE = Q('0.23')
PRODUCT_SLICE = Q(1, 2000)
EULER_PRIMES = (*SMALL_PRIMES, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
                71, 73, 79, 83, 89, 97)
SWITCH_HEAD = EULER_PRIMES[:EULER_PRIMES.index(53)]
ROUGH_PRIME_BLOCKS = tuple(p for p in range(53, 500, 2)
                           if all(p % d for d in range(3, isqrt(p) + 1, 2)))
FOLDED_SWITCH_MAIN = Q('0.199')
LOCAL_LARGE_SIEVE_CONSTANT = Q(329, 250)
LOG_WEIGHT_DEGREE = 32


def label_lower_bounds():
    # Lower bounds for the labels of the first odd primes, using the same K
    # and Mertens ratio as the head-free certificate.
    j = {}
    survival = Q(1)
    primes = (*SMALL_PRIMES, 23, 29)
    for p in primes:
        j[p] = (1 - MERTENS_LOSS) * Q(st.INITIAL_LABEL, st.LABEL_SCALE) / survival
        survival *= Q(p - 2, p - 1)
    return j


def verify_labels(level, lower_log, *, switch_level=None):
    st.verify_labels(level, lower_log, head_modulus=1)
    if switch_level is None:
        switch_level = SWITCH_LEVEL
    log_width = Q(1, 2) - max(level, switch_level) / (1 - st.LABEL_LOSS)
    assert 2 * log_width * lower_log > log_upper(1 / PRIME_FRACTION)

    j = label_lower_bounds()
    primes = tuple(j)
    scale = 1 - st.LABEL_LOSS
    deficits = {p: max(Q(0), log_upper(p) - j[p] / scale) for p in SMALL_PRIMES}
    for prime, following, factor in zip(primes[:-1], primes[1:], SUPPORT_CAPS, strict=True):
        loss = sum(excess for p, excess in deficits.items() if p >= prime)
        slack = min(2 * j[prime], j[following]) / scale
        assert slack - loss > log_upper(1 / factor)

    # When 3 is the least prime, retain its actual signed discrepancy and
    # the dependence of the last-prefix slack on its label. This envelope
    # dominates the deterministic cap 0.162 for all other least primes.
    other_small_deficits = sum(deficits[p] for p in SMALL_PRIMES if p > 3)
    assert log_lower(3 / SUPPORT_CAPS[1]) + other_small_deficits > 4 * j[3] / scale
    bound = label_average(3, j[3] / scale, least=True, exponent_offset=other_small_deficits)
    assert bound < SWITCH_MODULUS_AVERAGE


def label_cells(p):
    g = Q(1, p - 1)
    right = 1 / (1 - g)
    num_cells = 128
    step = (right - 1) / num_cells
    for i in range(num_cells):
        lo = 1 + i * step
        yield lo, (1 / lo - 1 / (lo + step)) / g


@cache
def label_average(p, label, *, least, exponent_offset=Q(0), next_ratio=None):
    """Upper bound for the average modulus factor contributed by prime p."""
    if next_ratio is None:
        next_ratio = Q(p - 1, p - 2)
    average = Q(0)
    for lo, probability in label_cells(p):
        effective = min(3 * lo, 2 * next_ratio) if least else lo
        average += probability * exp_neg_upper(label * effective - exponent_offset)
    return p * average


@cache
def last_checked_average(p, label, unchecked_cap=Q(0)):
    """Upper mean of p exp(-3 tau_p/k), with an optional unchecked endpoint."""
    return sum(probability * max(p * exp_neg_upper(3 * label * lo), unchecked_cap)
               for lo, probability in label_cells(p))


def least_prime_cap(p, q, primes, labels):
    if p >= 23:
        return max(Q(1, p**2), Q(p, q**2))
    right = Q(p - 1, p - 2)
    next_ratio = min(3 * right / 2, prod(Q(ell - 1, ell - 2) for ell in primes if p <= ell < q))
    cap = label_average(p, labels[p], least=True, next_ratio=next_ratio)
    if q >= 23:
        cap = min(cap, last_checked_average(p, labels[p], Q(p, q**2)))
    return cap


def verify_ordinary_modulus_mass(a, lower_log):
    j = label_lower_bounds()
    ordinary_label = {p: j[p] / (1 - st.LABEL_LOSS) for p in SMALL_PRIMES}
    factor = {p: label_average(p, ordinary_label[p], least=False) for p in SMALL_PRIMES}
    density = Q(1, 2)
    modulus_mass = Q(0)
    for p in SMALL_PRIMES:
        other_primes = prod(1 - Q(1, q) + Q(q - 1, q**2) * factor[q]
                            for q in SMALL_PRIMES if q > p)
        modulus_mass += (density * Q(p - 1, p**2) * other_primes
                         * label_average(p, ordinary_label[p], least=True))
        density *= 1 - Q(1, p)
    # Every residue pattern is periodic modulo twice the squared primorial.
    count_error = 2**len(SMALL_PRIMES) * 2 * prod(p**2 for p in SMALL_PRIMES) + 2
    modulus_mass += SUPPORT_CAPS[-1] * density
    assert modulus_mass + count_error * exp_neg_upper(a * lower_log) < ORDINARY_MODULUS_MASS
    print(f'Average ordinary modulus mass: {float(modulus_mass):.8f}', flush=True)


def parity_prefix_cap(p, q, labels):
    """Average the two endpoint bounds before counting moduli of each parity."""
    checked = last_checked_average(p, labels[p]) if p in SMALL_PRIMES else Q(1, p**2)
    unchecked = p * exp_neg_upper(2 * labels[q]) if q in SMALL_PRIMES else Q(p, q**2)
    return (checked + unchecked) / 2


def parity_count_allowance(primes, a, lower_log):
    """Relative allowance for each parity of squarefree rough quotients."""
    primes = (2, *primes)
    density = prod(1 - Q(1, p) for p in primes)
    smooth = prod(1 / (1 - 1 / (upper_sqrt(p) - Q(1, 10**13))) for p in primes)
    # Apply the Ramaré–Zuniga Alterman bound to M(x/d) for d <= sqrt(x).
    # The remaining smooth factors cost x^(-1/4) times the smooth product.
    assert a * lower_log / 4 > log_upper(1_798_118)
    allowance = Q('0.01')
    assert (Q('0.006688') / (a * lower_log / 4) / density**2
            + smooth * exp_neg_upper(a * lower_log / 8) / density < allowance)
    return 1 + allowance


@cache
def ordinary_prime_tails(first_prime):
    """Enclose the two inverse prime-power sums used beyond the counting cutoff."""
    limit = 100_000
    assert first_prime <= limit
    is_prime = bytearray(b'\x01') * (limit + 1)
    is_prime[:2] = b'\x00\x00'
    for p in range(2, isqrt(limit) + 1):
        if is_prime[p]:
            is_prime[p*p::p] = b'\x00' * ((limit - p*p) // p + 1)
    primes = [p for p in range(first_prime, limit + 1) if is_prime[p]]
    scale = 10**18
    return tuple(Q(sum(-(-scale // p**power) for p in primes), scale)
                 + Q(1, (power - 1) * limit**(power - 1)) for power in (2, 3))


def verify_folded_modulus_mass(a, lower_log):
    """Count folded ordinary moduli separately by prime-factor parity."""
    limit, next_prime = 499, 503
    primes = [p for p in range(3, next_prime + 1, 2)
              if all(p % d for d in range(3, isqrt(p) + 1, 2))]
    assert primes[-2:] == [limit, next_prime]
    primes.pop()
    parity_allowance = parity_count_allowance(primes, a, lower_log) - 1
    labels = {p: j / (1 - st.LABEL_LOSS) for p, j in label_lower_bounds().items()}
    weights = {p: Q(p - 3, p - 1) if p in FOLDED_PRIMES else Q(1) for p in primes}
    present = {p: Q(p - 1, p**2) * weights[p] for p in primes}
    present_labelled = {p: present[p] * label_average(p, labels[p], least=False) for p in SMALL_PRIMES}
    after_small = {p: prod(1 - Q(1, r) + present_labelled[r] for r in SMALL_PRIMES if r > p)
                   for p in SMALL_PRIMES}
    head_mass = sum(Q(1, p - 1) for p in FOLDED_PRIMES)
    assert 1 < head_mass < 2
    assert all(head_mass - Q(1, p - 1) <= 1 for p in FOLDED_PRIMES)
    assert 1 - head_mass + Q(1, 8) * (1 - head_mass / 3) > 0
    negative_charge = 2 * (head_mass - 1)
    deficits = {p: max(Q(0), log_upper(p) - labels[p]) for p in SMALL_PRIMES}
    # The rough cofactor is already coprime to every prime up to max(q, 19).
    # Exclude squares at the remaining tabulated primes in its total count.
    squarefree_density = {}
    squarefree_tail = Q(1)
    for q in reversed(primes):
        squarefree_density[q] = squarefree_tail
        squarefree_tail *= 1 - Q(1, q**2)
    density, mass, negative = Q(1, 2), Q(0), Q(0)
    for i, p in enumerate(primes):
        second_density, second_mass = Q(1), Q(0)
        for q in primes[i + 1:]:
            q_mass = present_labelled[q] * after_small[q] if q in SMALL_PRIMES else present[q]
            squarefree = squarefree_density[max(q, SMALL_PRIMES[-1])]
            second_mass += second_density * q_mass * parity_prefix_cap(p, q, labels) * (squarefree + parity_allowance)
            second_density *= 1 - Q(1, q)
        # For q >= 503 the unchecked case is counted below using its actual q.
        checked_cap = last_checked_average(p, labels[p]) if p in SMALL_PRIMES else Q(1, p**2)
        second_mass += second_density * checked_cap * (1 + parity_allowance) / 2
        mass += density * present[p] * second_mass
        if p > FOLDED_PRIMES[-1]:
            # A negative folded coefficient requires that the first small
            # prime position is untested, so the last d_0 prime was tested.
            penalty = 1
            if p in deficits:
                assert 2 * deficits[p] + sum(v for q, v in deficits.items() if q >= p) < log_lower(2)
                penalty = 2
            negative += density * Q(p - 1, p**2) * Q(penalty, p**2)
        density *= 1 - Q(1, p)
    # Count with the actual large prime fixed. For p <= 499 < q, the
    # unchecked bound d <= H*p/q^2 leaves a cofactor at most H/q^3.
    # For p >= 503, the corresponding cofactor bounds are H/p^3 and H/p^2.
    tail_two, tail_three = ordinary_prime_tails(next_prime)
    assert tail_two < Q('0.000283') and tail_three < Q('0.000000287')
    mass += density * (1 + parity_allowance) / 2 * (
        tail_two + (1 + sum(weights.values())) * tail_three
    )
    negative += density / next_prime**2
    mass += negative_charge * negative
    # Expand each absence or exact single-divisibility condition into two
    # indicators. Each resulting count of odd multiples misses its density
    # times the actual endpoint by at most one, even for a label-dependent endpoint.
    patterns = (len(primes) + 1)**2 * 2**len(SMALL_PRIMES) + len(primes) + 1
    # For a rough quotient below exp(aL/2), its cardinality suffices instead.
    relative_error = patterns * (2**(len(primes) + 1) * exp_neg_upper(a * lower_log)
                                 + 2 * exp_neg_upper(a * lower_log / 2))
    relative_error += (len(primes) + 4) * exp_neg_upper(a * lower_log)
    tail_split = Q('0.01')
    assert 3 * tail_split < a / 2 and tail_split * lower_log > log_upper(next_prime)
    # Up to N^0.01 use the same parity and congruence count. Beyond it use
    # the unweighted integer tail, even on the unchecked branch.
    relative_error += (len(primes) + 2) * (
        2**(len(primes) + 1) * exp_neg_upper((a - tail_split) * lower_log)
        + 2 * exp_neg_upper(tail_split * lower_log)
    )
    print(f'Parity-split folded modulus mass: {float(mass):.9f} '
          f'(negative-coefficient charge {float(negative_charge * negative):.9f})', flush=True)
    assert mass + relative_error < FOLDED_MODULUS_MASS


def upper_sqrt(value):
    scale = 10**13
    return Q(isqrt(value * scale**2 // 1) + 1, scale)


@cache
def triangular_character_constant(lower_log):
    # The zero kernel is the uniform theta-average of 1/(gamma^2 + a^2),
    # where a^2 = 1/4 + 2 sin(theta)^2 on [0, pi/2].
    size = 128
    log_coefficient = constant = Q(0)
    for j in range(size):
        theta = Q(333 * j, 212 * size)  # 333/106 < pi
        sine_lower = theta * (1 - theta**2 / 6 + theta**4 / 120 - theta**6 / 5040)
        assert 0 <= sine_lower <= 1
        a_squared = Q(1, 4) + 2 * sine_lower**2
        scale = 10**6
        c = max(Q('0.53'), Q(isqrt(a_squared * scale**2 // 1), scale))
        assert Q(1, 2) < c <= Q(3, 2)
        factor = max(1, c**2 / a_squared) / (size * c)
        log_coefficient += factor / 2
        constant += factor * (2 / (c - Q(1, 2)) + 3)
    assert log_coefficient < Q('0.543') and constant < Q('23.5')
    # log f <= L/2; the final allowance covers the nonzero-line and residue error.
    assert lower_log >= 4600 and log_upper(20_000_000) + log_upper(lower_log) < Q(lower_log, 2)
    return Q('0.543') / 2 + Q('23.5') / lower_log + Q('0.000001')


def smooth_quartet_masses(intervals, quartet_weights, harmonic, rough_mass):
    """Group second-column norms using their forced small-factor counts."""
    groups = defaultdict(list)
    for key, weight in quartet_weights.items():
        (i, j, k, ell), cutoff = common.quartet_parts(key)
        capacity = st.GRID - intervals[i][0] + 1
        counts = Counter((j, k, ell))
        minima = [intervals[b][0] for b in counts]
        # An extra factor already counted in a marked bin can itself be
        # residual. Reserve it separately only when exactly three were counted.
        options = [(count,) if b < cutoff else range(count, capacity // lo + 1)
                   for (b, count), lo in zip(counts.items(), minima, strict=True)]
        ways = 0
        for available in product(*options):
            required = sum(n * lo for n, lo in zip(available, minima, strict=True))
            if sum(available) == 3:
                required += intervals[cutoff][0]
            if required <= capacity:
                choices = prod(perm(n, count) for n, count in zip(available, counts.values(), strict=True))
                ways = max(ways, choices)
        mass = rough_mass * ways * harmonic[j] * harmonic[k] * harmonic[ell] * st.GRID / intervals[cutoff][0]
        groups[i].append((cutoff, counts, weight * upper_sqrt(mass), weight * ways))

    for i, families in groups.items():
        capacity = st.GRID - intervals[i][0] + 1
        mass = sum(norm**2 for _, _, norm, _ in families)
        for (cutoff, counts, norm, _), (other_cutoff, other_counts, other_norm, _) in combinations(families, 2):
            union = counts | other_counts
            if any((b < cutoff and n > counts[b]) or (b < other_cutoff and n > other_counts[b])
                   for b, n in union.items()):
                continue
            required = sum(n * intervals[b][0] for b, n in union.items())
            if counts == other_counts:
                required += intervals[max(cutoff, other_cutoff)][0]
            if required <= capacity:
                mass += 2 * norm * other_norm
        # Keep an unrestricted supremum for the lower-order conductor terms.
        yield i, mass, sum(maximum for _, _, _, maximum in families)


def verify_product_fourier(eta, *, smooth_kernel=False):
    rho = log_upper(1 / (1 - PRIME_FRACTION))
    pi_lower = Q('3.14')
    maximum_transform = Q('1.4')
    variation = Q('2.001')
    # The smooth variant replaces half the support of the two uniform
    # kernels by an even smooth probability density on [-eta/2, eta/2].
    switch = (4 if smooth_kernel else 2) / eta
    growth = Q(common.exp_bounds(eta)[1], common.LOG_SCALE)
    # The two tilted uniform kernels together cost at most exp(eta/2).
    tilt = Q(common.exp_bounds(eta / 2)[1], common.LOG_SCALE)
    max_value = tilt * (growth - (1 - PRIME_FRACTION)) / PRIME_FRACTION
    assert (rho + eta) * max_value < maximum_transform and 2 * max_value < variation
    assert tilt * (2 * maximum_transform + variation *
                   (log_upper(switch) + 2 * switch + Q(1, 2))) < 10**7 * pi_lower

    # Remove the exponential of rate 3/2 before taking the variation bound.
    # The remaining derivative is a single exponential plus the finite correction.
    c = PRIME_FRACTION
    b = 1 - c
    assert b == Q(1, 4)
    exponential = Q(common.exp_bounds(3 * eta / 2)[1], common.LOG_SCALE)
    integral = (Q(2, 3) * exponential - 2 * b + Q(1, 6)) / c
    jump = max_value
    correction_growth = Q(common.exp_bounds(LOG_WEIGHT_DEGREE * eta)[1], common.LOG_SCALE)
    harmonic = sum(Q(1, j) for j in range(1, LOG_WEIGHT_DEGREE + 1))
    correction_variation = 2 * correction_growth * (
        b / c * tilt * harmonic + LOG_WEIGHT_DEGREE * max_value
    ) / 4_600
    derivative_variation = Q('0.52')
    assert b / c * (tilt + Q(1, 2)) + correction_variation < derivative_variation
    split = Q(5, 2)
    assert switch > split
    mass_bound = (split * integral + jump * (log_upper(switch / split) + Q(1, 2))
                  + derivative_variation * (Q(1, split) - Q(2, 3) / switch))
    fourier_mass = tilt * mass_bound / pi_lower
    assert fourier_mass < (Q('5.2') if smooth_kernel else Q('4.91'))
    return fourier_mass


def verify_product_smoothing(a, lower_log, delta_switch, eta, product_slice):
    fourier_mass = verify_product_fourier(eta)
    log_l = log_upper(lower_log)

    # Bounds on the remainder terms from incomplete character sums,
    # partial summation in the conductor and removing the principal coprimality.
    assert a > product_slice and Q(2, st.GRID) < product_slice
    assert st.GRID * 2 * eta < lower_log
    assert Q(common.exp_bounds(2 * eta)[1], common.LOG_SCALE) < 2
    assert Q(common.exp_bounds(3 * eta)[1], common.LOG_SCALE) < 1 + PRIME_FRACTION
    assert (2 * eta + 14 * st.BOX) / lower_log < st.PAD
    for power_ten, exponent in ((6, a / 8 - product_slice / 2), (12, a / 4)):
        saving = exponent - delta_switch
        assert 5 < saving * lower_log
        assert power_ten * log_upper(10) + 5 * log_l < saving * lower_log
    return fourier_mass


def verify_folded_switch_mass(a, lower_log, width, actual_level):
    """Bound the leading large-sieve charge after folding small characters."""
    head = SWITCH_HEAD
    next_prime = EULER_PRIMES[len(head)]
    assert next_prime == 53
    assert sum(Q(1, p - 1) for p in head) <= 2
    assert log_upper(next_prime) < min(a, actual_level) * lower_log
    assert sum(map(log_upper, head)) < Q(3, 8) * a * lower_log
    k = 1 - st.LABEL_LOSS
    labels = {p: j / k for p, j in label_lower_bounds().items()}
    weights = {p: Q(p - 2, p * (p - 1)) for p in head}
    for p in SMALL_PRIMES:
        deficit = max(Q(0), log_upper(p) - labels[p])
        weights[p] *= Q(common.exp_bounds(deficit)[1], common.LOG_SCALE)

    # For empty head, split by the smallest prime of the conductor or cofactor.
    # A fixed p dividing the conductor improves Farey spacing by a factor p.
    modulus_mass = (Q(1, 503) + sum(Q(1, p**2) for p in ROUGH_PRIME_BLOCKS)
                    + Q(1, next_prime * (next_prime - 1)))
    assert modulus_mass < Q('0.005956')
    for i, p in enumerate(head):
        after_p = head[i + 1:]
        # Exact choices of the first two head primes, with arbitrary head primes after them.
        second_mass = sum(weights[q] * least_prime_cap(p, q, head, labels)
                          * prod(1 + weights[ell] for ell in after_p if ell > q)
                          for q in after_p)
        modulus_mass += Q(p - 2, p * (p - 1)) * (least_prime_cap(p, next_prime, head, labels) + second_mass)
    euler = prod(1 + Q(1, p * (p - 1)) for p in EULER_PRIMES[len(head):])
    tail = Q(common.exp_bounds(Q(1, 97) + width / 2)[1], common.LOG_SCALE)
    # Preissmann's weighted Hilbert bound, transferred to circular spacing,
    # gives a rational upper bound 329/250 for the spacing constant.
    assert LOCAL_LARGE_SIEVE_CONSTANT > 1
    assert (LOCAL_LARGE_SIEVE_CONSTANT**2 - 1)**2 > Q(8, 15)
    # On a fixed-divisor group the spacing is at least p/(r D).
    leading = LOCAL_LARGE_SIEVE_CONSTANT * euler * tail * modulus_mass
    assert leading < FOLDED_SWITCH_MAIN
    return leading, modulus_mass


def folded_abel_mass():
    # All additional conductor groups occur with the empty small-prime head.
    return prod(1 + Q(p - 2, p - 1) for p in SWITCH_HEAD) + len(ROUGH_PRIME_BLOCKS) + 1


def folded_switch_charges(a, lower_log, width, delta_switch, product_slice):
    leading, modulus_mass = verify_folded_switch_mass(a, lower_log, width, Q(1, 2) - delta_switch)
    head = SWITCH_HEAD
    # The coprimality removal also fits in the first term, even without folding it.
    abel_mass = folded_abel_mass()
    low_mass = prod(p - 1 for p in head)
    split = a / 7
    assert sum(map(log_upper, head)) < (a / 2 - split) * lower_log
    abel_saving = split - product_slice / 2 - delta_switch
    low_saving = a / 2 - 2 * split - delta_switch
    assert a - product_slice > a / 8 - product_slice / 2
    assert min(abel_saving, low_saving) * lower_log > 5
    auxiliary = lower_log**5 * (
        10**4 * abel_mass * exp_neg_upper(abel_saving * lower_log)
        + 10**10 * low_mass * exp_neg_upper(low_saving * lower_log)
    )
    print(f'Folded switched modulus mass: {float(modulus_mass):.10f}, '
          f'leading coefficient: {float(leading):.10f}, auxiliary charge: {float(auxiliary):.3g}', flush=True)
    return leading, auxiliary


SHORT_COLUMN_CUT = Q('0.46')


def short_column_leading(a, lower_log, actual_level, long_leading, cut=SHORT_COLUMN_CUT):
    """Two different second moments with the same absolute folded weights."""
    assert a < cut < actual_level and actual_level >= a
    head_mass = folded_abel_mass()
    # Below N^cut retain the previous Abel bound for the secondary terms and
    # bound the leading term by 2 N^cut for each head twist and cofactor.
    # Above it the local-spacing large sieve has secondary term X/N^cut.
    def normalized_tail(saving):
        assert saving * lower_log > 1
        return 16 * head_mass * lower_log * exp_neg_upper(saving * lower_log)

    medium = normalized_tail(actual_level - cut)
    long_tail = normalized_tail(actual_level + cut - (1 - a))
    leading = medium + upper_sqrt(FOLDED_MODULUS_MASS * (long_leading + long_tail))
    print(f'Short-column leading coefficient: {float(leading):.9f}', flush=True)
    return leading


def progression(a, level, lower_log, width, ordinary_weight, intervals,
                triple_weights, quartet_weights, *, switch_level=None, triangular=False,
                base_level=None, switch_levels=None, product_smoothing=None, fold_ordinary=False,
                fold_switch=False, smaller_first=False, marked_layers=None,
                product_slice=PRODUCT_SLICE):
    if switch_levels is None:
        switch_levels = (switch_level or SWITCH_LEVEL,) * 3
    assert all(0 < t < Q(1, 2) for t in switch_levels)
    switch_level = max(switch_levels)
    if base_level is None:
        base_level = level
    assert 0 < base_level <= level
    k = 1 - st.LABEL_LOSS
    delta_base = Q(1, 2) - base_level / k
    if marked_layers is None:
        marked_layers = ((level, ordinary_weight * 2 / Q('0.195') - 1),)
    assert 1 + sum(mass for _, mass in marked_layers) == ordinary_weight * 2 / Q('0.195')
    marked_deltas = tuple((Q(1, 2) - t / k, mass) for t, mass in marked_layers if mass)
    delta_ordinary = min(delta_base, min((delta for delta, _ in marked_deltas), default=delta_base))
    switched_deltas = tuple(Q(1, 2) - t / (1 - st.LABEL_LOSS) for t in switch_levels)
    delta_switch = max(switched_deltas)
    log_l = log_upper(lower_log)
    log_ten = log_upper(10)
    rho = log_upper(1 / (1 - PRIME_FRACTION))
    omega = width + 13 * st.BOX
    ordinary_power = 2 if triangular else 3
    assert ordinary_power + 1 < delta_ordinary * lower_log and 3 < min(switched_deltas) * lower_log
    assert 4600 < lower_log - log_upper(1 / PRIME_FRACTION)
    assert 3 < Q(lower_log, 2)
    assert log_upper(600) + 3 * log_l < Q(lower_log, 2)
    assert ORDINARY_MASS_CORRECTION + Q('0.01') < 1 + log_lower(1 / PRIME_FRACTION)
    assert rho < st.TAIL * lower_log
    assert (omega + st.BOX) / lower_log < st.PAD
    assert (width / st.BOX).denominator == 1
    assert st.GRID * width < lower_log
    assert 100 * log_ten + 4 * log_l < a * lower_log / 2
    assert (1 + MERTENS_LOSS)**14 < 1 + common.RELATIVE_ALLOWANCE
    assert (1 - MERTENS_LOSS)**4 * (1 - 2 * st.BOX) > 1 - common.RELATIVE_ALLOWANCE
    assert 5 < (a / 8 - delta_switch) * lower_log
    assert 7 * log_ten + 5 * log_l < (a / 8 - delta_switch) * lower_log
    assert Q(1, 10) < SWITCH_MODULUS_AVERAGE
    assert 2 < a * lower_log / 2
    assert 12 * log_ten + 2 * log_l < a * lower_log / 2
    assert Q(1, 10**12) < (RELATIVE - 1) * width
    assert Q(1, 10**12) < (RELATIVE - 1) * PRIME_FRACTION
    if triangular:
        ordinary_scale = Q('0.271')
        mean_weight = Q(1, 2)
        envelope = 1 + 2 * width / PRIME_FRACTION
        second_length = PRIME_FRACTION / 3 + 3 * width
        rough_cut = Q(12, 25)
        rough_mass = Q('2.085')
        assert Q(common.exp_bounds(width)[1], common.LOG_SCALE) < 1 + 2 * width
        assert PRIME_FRACTION * envelope**3 / 3 + width / 1000 < second_length
        assert envelope**2 * Q('1e-12') < width / 1000
        assert Q('0.5375') * lower_log / 2 > Q('6.254')
        assert log_upper(20_000) + log_l < Q(lower_log, 2)
        assert log_upper(2) + log_l < Q(lower_log, 6)
    else:
        ordinary_scale = Q('0.196')
        mean_weight = Q(1)
        envelope = Q(1)
        second_length = PRIME_FRACTION + width
        rough_cut = Q(49, 100)
        rough_mass = Q('2.042')
    rough_decay = (1 - 2 * rough_cut) * a * lower_log
    assert 1 < rough_decay
    assert 6 * log_ten + log_l < rough_decay
    assert (1 / rough_cut + envelope**2 * Q('0.000001') / second_length) * RELATIVE**3 < rough_mass
    assert RELATIVE**3 < Q('1.002')
    conductor_factor = prod(1 + Q(1, p * (p - 1)) for p in EULER_PRIMES)
    assert 2 * conductor_factor * Q(common.exp_bounds(Q(1, 97) + width / 2)[1],
                                    common.LOG_SCALE) < Q('2.614')
    assert 1 < a * lower_log
    verify_ordinary_modulus_mass(a, lower_log)
    modulus_charge = ordinary_scale * ORDINARY_MODULUS_MASS
    if fold_ordinary:
        assert triangular
        verify_folded_modulus_mass(a, lower_log)
        modulus_charge = (triangular_character_constant(lower_log) * FOLDED_MODULUS_MASS
                          + Q('0.000001') * ORDINARY_MODULUS_MASS)
    base_charge = modulus_charge * upper_sqrt(PRIME_FRACTION)
    marked_charge = sum(mass for _, mass in marked_deltas) * base_charge

    interval_widths = [Q(hi - lo, st.GRID) for lo, hi in intervals]
    minima = [Q(lo, st.GRID) for lo, _ in intervals]
    harmonic = [log_upper(Q(hi, lo)) for lo, hi in intervals]

    switch_main_charge = Q('2.614') * SWITCH_MODULUS_AVERAGE
    switch_aux_charge = SWITCH_MODULUS_AVERAGE
    if fold_switch:
        assert product_smoothing is not None
        switch_main_charge, switch_aux_charge = folded_switch_charges(a, lower_log, width, delta_switch, product_slice)
    if fold_switch and fold_ordinary:
        # verify_folded_modulus_mass above also applies to the unmarked upper sieve.
        short_charge = short_column_leading(a, lower_log, Q(1, 2) - delta_switch, switch_main_charge)

    def block_charge(first_min, second_mass, maximum, exponent_width, *, rough=False, end_blocks=2,
                     leading=None):
        if leading is None:
            leading = switch_main_charge
        norm = upper_sqrt(RELATIVE * width * second_length * second_mass / first_min)
        return ((leading * norm + switch_aux_charge * envelope * maximum / lower_log)
                * (exponent_width / width + Q(end_blocks, lower_log)))

    def smooth_charge(first_min, second_mass, maximum, exponent_width, *, rough=False, leading=None):
        slices = -(-exponent_width // product_slice)
        slice_width = exponent_width / slices
        window = slice_width + (rho + 3 * product_smoothing + int(rough)) / lower_log
        norm = upper_sqrt(RELATIVE * slice_width * window * second_mass / first_min)
        if leading is None:
            short = fold_switch and fold_ordinary and first_min + exponent_width <= SHORT_COLUMN_CUT
            leading = short_charge if short else switch_main_charge
        return slices * (leading * fourier_mass * norm
                         + switch_aux_charge * maximum / lower_log**2)

    family_charge = block_charge
    if product_smoothing is not None:
        assert triangular
        fourier_mass = verify_product_smoothing(a, lower_log, delta_switch, product_smoothing, product_slice)
        family_charge = smooth_charge
    bad_min = common.BAD_PAIR_CUTOFF * (1 - st.TAIL)
    bad_width = Q('0.027') if smaller_first else Q('0.054')
    assert (Q(1, 2) - bad_min) * (1 if smaller_first else 2) < bad_width
    if smaller_first and product_smoothing is not None:
        assert 2 * product_smoothing <= width
        assert Q(lower_log, 38) > rho / 2 + Q(55, 38) * product_smoothing + 2 * st.BOX
        # The ratio condition is automatic throughout the smoothed interior.
        # Only the two fixed-length end windows need the narrow ratio blocks.
        edge_length = Q(37, 38) * rho + Q(55, 38) * product_smoothing + 2 * st.BOX
        bad_level = Q(1, 2) - switched_deltas[2]
        first_cut = Q('0.493')
        if fold_switch and fold_ordinary and first_cut < bad_level:
            lower_edge = Q(9, 19) * (rho + 2 * product_smoothing) + st.BOX
            upper_edge_charge = block_charge(bad_min, RELATIVE / bad_min, 1,
                                             (edge_length - lower_edge) / lower_log)

            def split_bad_charge(cut):
                assert (cut - Q(9, 19)) * lower_log > 2 * product_smoothing + st.BOX + width
                leading = min(switch_main_charge, short_column_leading(
                    a, lower_log, bad_level, switch_main_charge, cut=cut))
                edge_leading = leading * Q(common.exp_bounds(width / 2)[1], common.LOG_SCALE)
                return (smooth_charge(bad_min, RELATIVE / bad_min, 1, cut - bad_min, leading=leading)
                        + smooth_charge(cut, RELATIVE / bad_min, 1, Q(1, 2) - cut)
                        + block_charge(bad_min, RELATIVE / bad_min, 1, lower_edge / lower_log,
                                       leading=min(edge_leading, switch_main_charge))
                        + upper_edge_charge)

            later_cut = max(first_cut, bad_level - Q('0.0029'))
            bad_charge = min(map(split_bad_charge, {first_cut, later_cut}))
        else:
            bad_charge = smooth_charge(bad_min, RELATIVE / bad_min, 1, bad_width)
            bad_charge += block_charge(bad_min, RELATIVE / bad_min, 1, edge_length / lower_log, end_blocks=4)
    else:
        bad_charge = block_charge(bad_min, RELATIVE / bad_min, 1, bad_width)

    triple_mass = Counter()
    triple_maximum = Counter()
    for (i, j, k), weight in triple_weights.items():
        ways = 1 + (j == k)
        triple_mass[i] += ways * weight**2 * Q('1.002') * harmonic[j] / minima[k]
        triple_maximum[i] = max(triple_maximum[i], ways * weight)
    triple_charge = sum(family_charge(minima[i], mass, triple_maximum[i], interval_widths[i])
                        for i, mass in triple_mass.items())

    if product_smoothing is not None:
        quartet_charge = sum(family_charge(minima[i], mass, maximum, interval_widths[i], rough=True)
                             for i, mass, maximum in smooth_quartet_masses(
                                 intervals, quartet_weights, harmonic, rough_mass))
    else:
        quartet_charge = Q(0)
        for key, weight in quartet_weights.items():
            indices, cutoff = common.quartet_parts(key)
            i, j, k, ell = indices
            ways = common.quartet_multiplicity_bound(indices, intervals)
            mass = rough_mass * prod(harmonic[n] for n in (j, k, ell)) / minima[cutoff]
            quartet_charge += weight * family_charge(minima[i], mass * ways, ways, interval_widths[i], rough=True)

    normalization = mean_weight * PRIME_FRACTION * common.SINGULAR_SERIES_FLOOR
    base_charge /= normalization
    marked_charge /= normalization
    switch_charges = tuple(x / normalization for x in (triple_charge, quartet_charge, bad_charge))
    print(f'Ordinary coefficients (unmarked, marked): {float(base_charge):.8f}, '
          f'{float(marked_charge):.8f}', flush=True)
    print('Switched coefficients (triple, quartet, bad pair):',
          *(f'{float(x):.6f}' for x in switch_charges), flush=True)
    error = base_charge * lower_log**ordinary_power * exp_neg_upper(delta_base * lower_log)
    error += base_charge * lower_log**ordinary_power * sum(
        mass * exp_neg_upper(delta * lower_log) for delta, mass in marked_deltas
    )
    error += sum(charge * lower_log**2 * exp_neg_upper(delta * lower_log)
                 for charge, delta in zip(switch_charges, switched_deltas, strict=True))
    square_charge = 10**4 if triangular else 10**3
    diagonal_charge = 10**10 if triangular else 10**6
    extra = [(square_charge, 2, a), (10**8, 2, 1 - switch_level / 2), (diagonal_charge, 1, a)]
    if triangular:
        extra.append((10**5, 2, Q(1, 2)))
    for coefficient, power, exponent in extra:
        assert power + 1 < exponent * lower_log
        error += (coefficient * lower_log**power * exp_neg_upper(exponent * lower_log)
                  / (mean_weight * PRIME_FRACTION))
    return error


def radial_bounds(lower_log, omega):
    """Enclose the principal integral using subintervals of m/N."""
    bottom = 1 - PRIME_FRACTION
    step = PRIME_FRACTION / RADIAL_PIECES
    overshoot = Q(common.exp_bounds(omega)[1], common.LOG_SCALE) - 1
    undershoot = 1 - Q(common.exp_bounds(-omega)[0], common.LOG_SCALE)
    for j in range(RADIAL_PIECES):
        lower = bottom + j * step
        mass = step
        radial_upper = log_upper(1 / lower)
        if j == 0:
            mass += bottom * undershoot
            radial_upper += omega
        if j == RADIAL_PIECES - 1:
            mass += overshoot
        allowance = (radial_upper + st.BOX) / lower_log
        units = allowance * st.GRID // 1 + 1
        yield mass / PRIME_FRACTION, radial_upper, units


def bad_pair_angle(lower_log, width, omega, *, smaller_first):
    min_product = lower_log - log_upper(1 / (1 - PRIME_FRACTION)) - omega
    eta = Q(1, 19) + (20 * width + 40 * st.BOX) / (19 * min_product)
    angle = log_upper((1 + eta) / (1 - eta))
    if smaller_first:
        epsilon = (width + 2 * st.BOX) / min_product
        angle += log_upper((1 + epsilon) / (1 - epsilon))
    return angle


def switched_principal(intervals, triple_weights, quartets, denominator, level, lower_log, width, *,
                       switch_level=None, switch_levels=None, radial_mass=radial_bounds, angular_volume=None,
                       product_smoothing=None, smaller_first=False):
    if switch_levels is None:
        switch_levels = (switch_level or SWITCH_LEVEL,) * 3
    if angular_volume is None:
        angular_volume = lambda *box: common.triple_volume(*box, mesh=st.MESH)
    omega = width + 13 * st.BOX
    core_omega = omega if product_smoothing is None else 2 * product_smoothing + 13 * st.BOX
    padding = common.scaled(st.PAD)
    expanded = [common.extend_interval(bounds, padding) for bounds in intervals]
    triple = quartet = Q(0)
    for mass, _, units in radial_mass(lower_log, core_omega):
        for (i, j, k), weight in triple_weights.items():
            last = intervals[k]
            box = (expanded[i], expanded[j], (last[0] - padding, last[1] + units))
            triple += mass * weight * Q(last[0], last[0] - units) * angular_volume(*box)
        quartet += mass * sum(
            Q(value, denominator) * common.rough_volume(indices, intervals, units)
            for indices, value in quartets.items()
        )
    radial = sum(mass * lower_log / (lower_log - radial_upper)
                 for mass, radial_upper, _ in radial_mass(lower_log, omega))
    bad = radial * bad_pair_angle(lower_log, width, omega, smaller_first=smaller_first)
    result = tuple(4 * x / t for x, t in zip((triple, quartet, bad), switch_levels, strict=True))
    print('Switched principal terms:', *(f'{float(x):.9f}' for x in result), flush=True)
    return result


def main():
    data = json.loads(HEADFREE_COEFFICIENTS.read_text())
    data.update(level=str(ORDINARY_LEVEL), lower_log_n=LOWER_LOG, switch_log_width=str(SWITCH_WIDTH),
                residual_floor=str(RESIDUAL))
    st.verify(data, label_check=verify_labels, error_bound=progression, switch_main=switched_principal,
              mass_correction=ORDINARY_MASS_CORRECTION)


if __name__ == '__main__':
    main()
