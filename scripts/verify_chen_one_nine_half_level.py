"""Check the rational sieve weight and its upper and lower main-term bounds."""

from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, combinations_with_replacement, product
import json
from math import factorial, isqrt, perm, prod
from pathlib import Path
import re

UNITS = 330_000_000
MESH = 3300
SIEVE_GRID = 20_000
LOG_SCALE = 10**20
INTEGRAL_SCALE = 10**15
LEVEL = Q('0.499465')
TAIL = Q('0.001')
BAD_PAIR_CUTOFF = Q(9, 19)
BOX_ALLOWANCE = Q(1, UNITS)
RELATIVE_ALLOWANCE = Q('0.000001')
LOWER_LOG_N = 145_000
BOX_LOG_WIDTH = Q('0.0000001')
SWITCH_LOG_WIDTH = Q('0.0002')
LABEL_CUTOFF = 120_000_000
LABEL_LOSS = Q('0.00021')
ACTUAL_LEVEL = LEVEL / (1 - LABEL_LOSS)
HEAD_MODULUS = prod((3, 5, 7, 11, 13, 17, 19))
TWO_COLUMN_FACTOR = Q('0.000001274')
SINGULAR_SERIES_FLOOR = Q('0.66')
PROGRESSION_COEFFICIENT = 17
PROGRESSION_CAP = Q('0.000208')
RADIAL_BANDS = (
    (2, Q(4_553, UNITS)),
    (5, Q(11_380, UNITS)),
    (10, Q(22_760, UNITS)),
    (None, Q('0.0010001')),
)
WEIGHTS = Path(__file__).resolve().parents[1] / 'candidate_results/chen_one_nine_half_level.json'


def ceil_div(numerator, denominator):
    return -(-numerator // denominator)


@cache
def log_bounds(numerator, denominator):
    assert 0 < denominator <= numerator <= 2**40 * denominator
    with localcontext() as context:
        context.prec = 38
        context.rounding = ROUND_HALF_EVEN
        value = (Decimal(numerator) / Decimal(denominator)).ln()
        rounded = int(value * LOG_SCALE)
    # Division and ln are correctly rounded. The two combined errors, scaled,
    # are less than one unit for the asserted range of ratios.
    return max(0, rounded - 1), rounded + 2


def exp_bounds(value):
    assert -20 <= value <= 1
    with localcontext() as context:
        context.prec = 38
        context.rounding = ROUND_HALF_EVEN
        rounded = int((Decimal(value.numerator) / Decimal(value.denominator)).exp() * LOG_SCALE)
    # At this precision the input and exponential rounding cost less than one unit.
    return max(0, rounded - 1), rounded + 2


def mertens_constant_lower():
    """Return lower brackets for the Rosser label constant and twin product."""
    harmonic = sum(Q(1, n) for n in range(1, 101))
    gamma_upper = harmonic - Q(log_bounds(100, 1)[0], LOG_SCALE) - Q(1, 200) + Q(1, 120_000)
    inv_exp_gamma = Q('0.56145948')
    assert gamma_upper < Q(log_bounds(inv_exp_gamma.denominator, inv_exp_gamma.numerator)[0],
                           LOG_SCALE)

    small_limit = 1_000_000
    flags = bytearray(b'\1') * (small_limit // 2)
    flags[0] = 0
    for prime in range(3, isqrt(small_limit) + 1, 2):
        if flags[prime // 2]:
            start = prime**2 // 2
            flags[start::prime] = b'\0' * ((len(flags) - start - 1) // prime + 1)

    product_scale = 10**16
    finite_product = product_scale
    prime_flag = re.compile(b'\1')
    for match in prime_flag.finditer(flags):
        p = 2 * match.start() + 1
        square = (p - 1)**2
        finite_product = finite_product * (square - 1) // square
    twin_product = Q(finite_product, product_scale) * (1 - Q(1, small_limit - 2))
    return 2 * inv_exp_gamma * twin_product, twin_product


def verify_label_support():
    """Check the finite Mertens labels by monotonicity within prime bins."""
    lower_constant, twin_product = mertens_constant_lower()
    assert twin_product > SINGULAR_SERIES_FLOOR
    assert lower_constant > Q('0.74130')

    flags = bytearray(b'\1') * (LABEL_CUTOFF // 2)
    flags[0] = 0
    for prime in range(3, isqrt(LABEL_CUTOFF) + 1, 2):
        if flags[prime // 2]:
            start = prime**2 // 2
            flags[start::prime] = b'\0' * ((len(flags) - start - 1) // prime + 1)
    product_scale = 10**16
    prime_flag = re.compile(b'\1')
    finite_loss = Q('0.000209')
    label = product_scale * Q('0.74130') // 1
    bin_upper = 0
    bins = 0
    for match in prime_flag.finditer(flags):
        p = 2 * match.start() + 1
        if p >= 23 and p > bin_upper:
            width = max(1, (1 << (p.bit_length() - 1)) // 1024)
            bin_upper = min(LABEL_CUTOFF, (p // width + 1) * width - 1)
            log_upper = log_bounds(bin_upper, 1)[1]
            assert (
                label * LOG_SCALE * finite_loss.denominator
                >= (finite_loss.denominator - finite_loss.numerator) * log_upper * product_scale
            ), p
            bins += 1
        label = label * (p - 1) // (p - 2)

    mertens_loss = Q('0.0000000001')
    assert (1 - finite_loss) * (1 - mertens_loss) > 1 - LABEL_LOSS
    assert (
        Q(3, 25) * Q(log_bounds(LABEL_CUTOFF, 1)[1], LOG_SCALE) / isqrt(LABEL_CUTOFF)
        + Q(1, LABEL_CUTOFF - 2) + mertens_loss < LABEL_LOSS
    )
    head_log_upper = Q(log_bounds(HEAD_MODULUS, 1)[1], LOG_SCALE)
    assert ACTUAL_LEVEL + head_log_upper / LOWER_LOG_N < Q(1, 2)
    print(f'Finite label bins checked: {bins:,}', flush=True)


def verify_error_budgets(a):
    log_upper = Q(log_bounds(LOWER_LOG_N, 1)[1], LOG_SCALE)
    log_ten = Q(log_bounds(10, 1)[1], LOG_SCALE)
    # Each row gives a power of ten, a power of L, and the rate in exp(-rate L).
    errors = (
        (3, 2, TAIL, 7),
        (3, 2, a, 7),
        (3, 2, Q(1), 7),
        (8, 2, 1 - LEVEL / 2, 7),
        (6, 1, a, 7),
    )
    for coefficient, power, decay, accuracy in errors:
        assert power < decay * LOWER_LOG_N
        assert (coefficient + accuracy) * log_ten + power * log_upper < decay * LOWER_LOG_N
    progression_decay = Q(1, 2) - ACTUAL_LEVEL
    cost_log = Q(
        log_bounds(PROGRESSION_COEFFICIENT, 1)[1] + log_bounds(HEAD_MODULUS, 1)[1]
        + log_bounds(PROGRESSION_CAP.denominator, PROGRESSION_CAP.numerator)[1], LOG_SCALE,
    )
    assert 3 < progression_decay * LOWER_LOG_N
    assert cost_log + 3 * log_upper < progression_decay * LOWER_LOG_N
    assert (PROGRESSION_CAP + sum(Q(1, 10**accuracy) for _, _, _, accuracy in errors)
            < Q('0.000209'))
    assert (SWITCH_LOG_WIDTH + 14 * BOX_LOG_WIDTH) / LOWER_LOG_N < BOX_ALLOWANCE
    # Preserve the rational-grid interval masses, prime-count ratios, and survival factor.
    assert Q(100) * log_ten + 4 * log_upper < a * LOWER_LOG_N / 2
    assert (1 + Q('0.0000000001'))**14 < 1 + RELATIVE_ALLOWANCE
    assert (1 - Q('0.0000000001'))**4 * (1 - 2 * BOX_LOG_WIDTH) > 1 - RELATIVE_ALLOWANCE
    assert LOWER_LOG_N * SWITCH_LOG_WIDTH > a
    assert 5 < (a / 8 - progression_decay) * LOWER_LOG_N
    assert 6 * log_ten + 5 * log_upper < (a / 8 - progression_decay) * LOWER_LOG_N
    # For the prime first column, the RH theta endpoint error is below a
    # 10^-6 relative allowance on the absolute log width of one block.
    assert 2 < a * LOWER_LOG_N / 2
    assert 12 * log_ten + 2 * log_upper < a * LOWER_LOG_N / 2
    # The second column has no prime factors below N^a, and its length
    # parameter X is at least N^(2a) for every nonempty block.
    assert 2 * a < BAD_PAIR_CUTOFF * (1 - TAIL)
    assert 1 < a * LOWER_LOG_N / 50
    assert 6 * log_ten + log_upper < a * LOWER_LOG_N / 50
    assert Q(100, 99) + Q('0.000001') < Q('1.011')
    assert Q('1.000001') * SWITCH_LOG_WIDTH * Q('1.011') / (a * LOWER_LOG_N)**2 < TWO_COLUMN_FACTOR**2


def radial_weights(bands=RADIAL_BANDS, lower_log_n=LOWER_LOG_N, *, switch_width=SWITCH_LOG_WIDTH):
    lower = Q(0)
    overshoot = switch_width + 13 * BOX_LOG_WIDTH
    for upper, allowance in bands:
        if upper is None:
            assert TAIL + (overshoot + BOX_LOG_WIDTH) / lower_log_n < allowance
            upper_tail = 0
        else:
            assert (upper + overshoot + BOX_LOG_WIDTH) / lower_log_n < allowance
            upper_tail = exp_bounds(-Q(upper) - overshoot)[0]
        mass = Q(exp_bounds(-lower + overshoot)[1] - upper_tail, LOG_SCALE)
        yield mass, allowance
        if upper is not None:
            lower = Q(upper)


def sieve_tables(grid=SIEVE_GRID):
    """Bounds for sF(s)/(2 exp(gamma)) and sf(s)/(2 exp(gamma))."""
    up = [LOG_SCALE] * (3 * grid + 1)
    low = [0] * (2 * grid + 1)
    low_upper = low.copy()
    up_lower = up.copy()
    for k in range(2 * grid + 1, 7 * grid + 1):
        lo, hi = log_bounds(k - grid, k - grid - 1)
        low.append(low[-1] + up_lower[k - grid - 1] * lo // LOG_SCALE)
        if k > 3 * grid:
            up.append(up[-1] + ceil_div(low_upper[k - grid] * hi, LOG_SCALE))
        # Track both ends of each increasing function to propagate delay bounds.
        low_upper.append(low_upper[-1] + ceil_div(up[k - grid] * hi, LOG_SCALE))
        if k > 3 * grid:
            up_lower.append(up_lower[-1] + low[k - grid - 1] * lo // LOG_SCALE)
    return low, up


def scaled(value):
    x = value * UNITS
    assert x.denominator == 1
    return x.numerator


def sieve_at(numerator, denominator, upper, table, *, grid=SIEVE_GRID):
    assert numerator >= 0 and denominator > 0
    k = (ceil_div if upper else lambda n, d: n // d)(grid * numerator, denominator)
    return table[k]


def cells(lo, hi, mesh=MESH):
    for start in range(lo, hi, mesh):
        yield start, min(hi, start + mesh)


def extend_interval(interval, allowance):
    lo, hi = interval
    return lo - allowance, hi + allowance


def one_prime(interval, a, level, upper_sieve, *, mesh=MESH, sieve_grid=SIEVE_GRID):
    total = 0
    for lo, hi in cells(*interval, mesh):
        res_hi, res_lo = level - lo, level - hi
        assert res_lo >= a
        sieve_hi = sieve_at(res_hi, a, True, upper_sieve, grid=sieve_grid)
        sieve_lo = sieve_at(res_lo, a, True, upper_sieve, grid=sieve_grid)
        log_upper = log_bounds(hi, lo)[1]
        # The upper sieve kernel is increasing and convex in the marked
        # exponent. Its chord average under du/u is at most the midpoint value.
        total += ceil_div(
            2 * (sieve_hi * res_lo + sieve_lo * res_hi) * log_upper * UNITS * INTEGRAL_SCALE,
            LOG_SCALE**2 * res_hi * res_lo,
        )
    return Q(total, INTEGRAL_SCALE)


def two_primes(first, second, same_bin, a, level, lower_sieve, *, mesh=MESH, sieve_grid=SIEVE_GRID):
    start = first[0] + second[0]
    stop = min(first[1] + second[1], level - 2 * a)
    total = 0
    for lo, hi in cells(start, stop, mesh):
        left = max(first[0], hi - second[1])
        right = min(first[1], lo - second[0])
        if left < right:
            inner_log = log_bounds(right * (hi - left), left * (hi - right))[0]
            sieve = sieve_at(level - hi, a, False, lower_sieve, grid=sieve_grid)
            total += (
                4 * sieve * inner_log * (hi - lo) * UNITS * INTEGRAL_SCALE
                // (LOG_SCALE**2 * hi * (level - lo))
            )
    return Q(total, INTEGRAL_SCALE * (2 if same_bin else 1))


def chord_two_primes(first, second, same_bin, a, level, lower_sieve, *,
                     mesh=MESH, sieve_grid=SIEVE_GRID):
    """Lower pair integral using the affine box widths and concavity of f."""
    start = first[0] + second[0]
    stop = min(first[1] + second[1], level - 2 * a)
    if start >= stop:
        return Q(0)
    switches = (first[0] + second[1], first[1] + second[0])
    edges = [start, *(x for x in sorted(set(switches)) if start < x < stop), stop]

    def endpoints(fixed):
        return max(first[0], fixed - second[1]), min(first[1], fixed - second[0])

    total = 0
    for start, stop in zip(edges, edges[1:]):
        for lo, hi in cells(start, stop, mesh):
            left0, right0 = endpoints(lo)
            left1, right1 = endpoints(hi)
            w0, w1 = right0 - left0, right1 - left1
            if w1:
                mass = log_bounds(right1 * (hi - left1), left1 * (hi - right1))[0]
                denominator = hi * w1
            else:
                mass, denominator = LOG_SCALE, left1 * (hi - left1)
            residual0, residual1 = level - lo, level - hi
            f0 = sieve_at(residual0, a, False, lower_sieve, grid=sieve_grid)
            f1 = sieve_at(residual1, a, False, lower_sieve, grid=sieve_grid)
            numerator = 4 * (hi - lo) * UNITS * mass * INTEGRAL_SCALE
            denominator *= 6 * LOG_SCALE**2
            total += numerator * (2 * w0 + w1) * f0 // (denominator * residual0)
            total += numerator * (w0 + 2 * w1) * f1 // (denominator * residual1)
    return Q(total, INTEGRAL_SCALE * (2 if same_bin else 1))


def triple_volume(first, second, third, *, mesh=MESH):
    start = max(first[0], UNITS - second[1] - third[1])
    stop = min(first[1], UNITS - second[0] - third[0])
    total = 0
    for lo, hi in cells(start, stop, mesh):
        left = max(second[0], UNITS - hi - third[1])
        right = min(second[1], UNITS - lo - third[0])
        if left < right:
            rest = UNITS - hi
            inner_log = log_bounds(right * (rest - left), left * (rest - right))[1]
            outer_log = log_bounds(hi, lo)[1]
            total += ceil_div(
                inner_log * outer_log * UNITS * INTEGRAL_SCALE,
                LOG_SCALE**2 * rest,
            )
    return Q(total, INTEGRAL_SCALE)


def convex_triple_volume(first, second, third, *, mesh=33_000, exponent_sum=UNITS):
    """Enclose the three-prime angular integral with piecewise convex chords."""
    start = max(first[0], exponent_sum - second[1] - third[1])
    stop = min(first[1], exponent_sum - second[0] - third[0])
    if start >= stop:
        return Q(0)
    switches = (exponent_sum - second[0] - third[1], exponent_sum - second[1] - third[0])
    edges = [start, *(x for x in sorted(set(switches)) if start < x < stop), stop]

    def inner(fixed):
        remainder = exponent_sum - fixed
        lo = max(second[0], remainder - third[1])
        hi = min(second[1], remainder - third[0])
        assert lo <= hi
        if lo == hi:
            return 0, LOG_SCALE, fixed * lo * (remainder - lo)
        log_upper = log_bounds(hi * (remainder - lo), lo * (remainder - hi))[1]
        return hi - lo, log_upper, fixed * remainder * (hi - lo)

    total = 0
    for a, b in zip(edges, edges[1:]):
        for lo, hi in cells(a, b, mesh):
            w0, g0, denom0 = inner(lo)
            w1, g1, denom1 = inner(hi)
            base = UNITS * (hi - lo) * INTEGRAL_SCALE
            total += ceil_div(base * (2 * w0 + w1) * g0, 6 * LOG_SCALE * denom0)
            total += ceil_div(base * (w0 + 2 * w1) * g1, 6 * LOG_SCALE * denom1)
    return Q(total, INTEGRAL_SCALE)


def multiplicity(indices):
    return prod(factorial(count) for count in Counter(indices).values())


def quartet_parts(key):
    """Return the four marked bins and the cutoff bin of the unmarked part."""
    return key[:4], key[4] if len(key) == 5 else key[1]


def rough_volume(indices, intervals, allowance):
    indices, cutoff_bin = quartet_parts(indices)
    coordinate_padding = scaled(BOX_ALLOWANCE)
    bins = [extend_interval(intervals[i], coordinate_padding) for i in indices]
    cutoff = intervals[cutoff_bin][0] - coordinate_padding
    assert sum(intervals[i][1] for i in indices) <= scaled(Q('0.92'))
    min_ratio = Q(UNITS - allowance - sum(hi for _, hi in bins), cutoff)
    if min_ratio >= Q('3.5'):
        buchstab = Q('0.561522')
    elif min_ratio >= 3:
        buchstab = Q('0.5644')
    elif min_ratio >= 2:
        buchstab = Q('0.568')
    else:
        buchstab = max(Q('0.568'), 1 / max(Q(1), min_ratio))
    reciprocal_mass = prod(Q(log_bounds(hi, lo)[1], LOG_SCALE) for lo, hi in bins)
    return buchstab * reciprocal_mass * UNITS / (cutoff * multiplicity(indices))


def feasible_patterns(intervals, size, *, tail=TAIL):
    min_product = UNITS - scaled(tail)

    def extend(indices, low_sum, high_sum):
        if len(indices) == size:
            if high_sum >= min_product:
                yield indices
            return
        for i in range(indices[-1] if indices else 0, len(intervals)):
            lo, hi = intervals[i]
            if low_sum + (size - len(indices)) * lo >= UNITS:
                break
            yield from extend(indices + (i,), low_sum + lo, high_sum + hi)

    yield from extend((), 0, 0)


def quartet_multiplicity_bound(indices, intervals):
    """Bound the ordered ways to choose the three marked primes of the second column."""
    required = Counter(indices[1:])
    minima = [intervals[i][0] for i in required]
    counts = tuple(required.values())
    capacity = UNITS - intervals[indices[0]][0] + 1
    options = [range(count, capacity // minimum + 1)
               for count, minimum in zip(counts, minima, strict=True)]
    return max(
        prod(perm(n, count) for n, count in zip(available, counts, strict=True))
        for available in product(*options)
        if sum(n * lo for n, lo in zip(available, minima, strict=True)) <= capacity
    )


def verify_switch_budget(intervals, triple_weights, quartet_weights):
    assert UNITS * SWITCH_LOG_WIDTH < LOWER_LOG_N
    assert 7 * Q(intervals[0][0], UNITS) > Q(1, 2)
    assert Q('0.195') * (1 + 6 + 6 * 5 // 2) < Q('4.3')
    assert 2 * 36**2 < (52 - 1)**2
    bad_pair_width = Q('0.054')
    assert 1 - 2 * BAD_PAIR_CUTOFF * (1 - TAIL) < bad_pair_width
    weighted_width = bad_pair_width
    weighted_count = Q(1)
    for family, is_quartet in ((triple_weights, False), (quartet_weights, True)):
        for indices, weight in family.items():
            choices = quartet_multiplicity_bound(indices, intervals) if is_quartet else 2
            lo, hi = intervals[indices[0]]
            weighted_width += weight * choices * Q(hi - lo, UNITS)
            weighted_count += weight * choices
    blocks_per_log_unit = len(RADIAL_BANDS) * (
        weighted_width / SWITCH_LOG_WIDTH + 2 * weighted_count / LOWER_LOG_N
    )
    coefficient = (52 * TWO_COLUMN_FACTOR * blocks_per_log_unit + Q('4.3')) / SINGULAR_SERIES_FLOOR
    assert coefficient < PROGRESSION_COEFFICIENT
    print(f'Combined progression coefficient: {float(coefficient):.1f}', flush=True)


def verify():
    data = json.loads(WEIGHTS.read_text())
    denominator = data['denominator']
    points = [scaled(Q(x)) for x in data['points']]
    intervals = list(zip(points, points[1:]))
    a, beta, level = points[0], scaled(Q(data['second_cutoff'])), scaled(LEVEL)
    assert points[-1] == UNITS - a and beta in points and intervals
    assert all(0 < lo < hi for lo, hi in intervals)
    blend = data['second_cutoff_weight']
    charges = data['prime_penalties']
    pairs = {tuple(row[:2]): row[2] for row in data['pair_credits']}
    quartets = {tuple(row[:4]): row[4] for row in data['quartet_penalties']}
    assert 0 <= blend <= denominator
    assert len(charges) == len(intervals) and all(0 <= x <= denominator for x in charges)
    assert all(0 <= value <= denominator for value in (*pairs.values(), *quartets.values()))
    assert len(pairs) == len(data['pair_credits'])
    assert len(quartets) == len(data['quartet_penalties'])
    assert all(0 <= i <= j < len(intervals) for i, j in pairs)
    assert all(0 <= indices[0] <= indices[1] <= indices[2] <= indices[3] < len(intervals)
               for indices in quartets)
    verify_label_support()
    verify_error_budgets(Q(a, UNITS))

    def weight(indices):
        base = denominator if intervals[indices[0]][0] >= beta else denominator - blend
        return (base - sum(charges[i] for i in indices)
                + sum(pairs.get(ij, 0) for ij in combinations(indices, 2)))

    assert all(weight((i,)) <= denominator for i in range(len(intervals)))
    for i, j in combinations_with_replacement(range(len(intervals)), 2):
        if intervals[i][0] + intervals[j][0] < UNITS:
            assert weight((i, j)) <= denominator, (i, j)

    checked = 0
    for size in range(4, UNITS // a + 1):
        for indices in feasible_patterns(intervals, size):
            checked += 1
            value = weight(indices)
            if value <= 0:
                continue
            charge = 0
            for positions in combinations(range(size), 4):
                selected = tuple(indices[p] for p in positions)
                coefficient = quartets.get(selected, 0)
                if coefficient and all(i >= selected[1] or p in positions
                                       for p, i in enumerate(indices)):
                    charge += coefficient
            assert value <= charge, (indices, value, charge)
    print(f'Exact factor patterns checked: {checked:,}', flush=True)

    lower, upper = sieve_tables()
    base = 4 / LEVEL * (
        Q(denominator - blend, denominator) * sieve_at(level, a, False, lower)
        + Q(blend, denominator) * sieve_at(level, beta, False, lower)
    ) / LOG_SCALE
    allowance = scaled(BOX_ALLOWANCE)
    prime_charge = sum(
        Q(charge, denominator) * one_prime(interval, a, level, upper)
        for charge, interval in zip(charges, intervals) if charge
    )
    pair_credit = sum(
        Q(value, denominator) * two_primes(
            extend_interval(intervals[i], -allowance),
            extend_interval(intervals[j], -allowance),
            i == j, a, level - allowance, lower,
        )
        for (i, j), value in pairs.items()
    )
    triple_weights = {}
    for indices in feasible_patterns(intervals, 3):
        value = max(0, weight(indices))
        if value:
            triple_weights[indices] = Q(value, denominator * multiplicity(indices))
    quartet_weights = {
        indices: Q(value, denominator * multiplicity(indices)) for indices, value in quartets.items()
    }
    verify_switch_budget(intervals, triple_weights, quartet_weights)
    triple_charge = quartet_charge = bad_pair_charge = Q(0)
    for mass, band_allowance in radial_weights():
        units = scaled(band_allowance)
        expanded = [extend_interval(interval, allowance) for interval in intervals]
        triple_total = Q(0)
        for (i, j, k), weight in triple_weights.items():
            lo, hi = intervals[k]
            last = (lo - allowance, hi + units)
            triple_total += (weight * Q(lo, lo - units)
                             * triple_volume(expanded[i], expanded[j], last))
        triple_charge += 4 / LEVEL * mass * triple_total
        quartet_charge += 4 / LEVEL * mass * sum(
            Q(value, denominator) * rough_volume(indices, intervals, units)
            for indices, value in quartets.items()
        )
        cutoff = BAD_PAIR_CUTOFF * (1 - band_allowance) - BOX_ALLOWANCE
        denominator_loss = BAD_PAIR_CUTOFF / (BAD_PAIR_CUTOFF - band_allowance)
        ratio = (1 - cutoff) / cutoff
        bad_pair_charge += (4 / LEVEL * mass * denominator_loss
                            * Q(log_bounds(ratio.numerator, ratio.denominator)[1], LOG_SCALE))
    lower_main = (1 - RELATIVE_ALLOWANCE) * (base + pair_credit)
    upper_main = (1 + RELATIVE_ALLOWANCE) * (
        prime_charge + triple_charge + quartet_charge + bad_pair_charge
    )
    margin = lower_main - upper_main
    for label, value in (
        ('Lower base', base), ('Upper single-factor charge', prime_charge),
        ('Lower pair credit', pair_credit), ('Upper triple charge', triple_charge),
        ('Upper quartet charge', quartet_charge), ('Upper bad-pair charge', bad_pair_charge),
        ('Lower margin', margin),
    ):
        print(f'{label}: {float(value):.9f}')
    assert margin > Q('0.00033')
    assert margin - Q('0.000209') > Q('0.00012')


if __name__ == '__main__':
    verify()
