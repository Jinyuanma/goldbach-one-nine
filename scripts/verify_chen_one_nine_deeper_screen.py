"""Verify the deeper finite sieve for selected divisibility classes."""

from fractions import Fraction as Q
from functools import cache
from itertools import combinations
from math import isqrt, lcm, prod

from verify_chen_one_nine_low_range import (
    density,
    exp_interval,
    log_interval,
    long_column_bounds,
    sharp_triple_principal,
    short_column_bounds,
    sqrt_upper,
    sum_ordinary_charge,
    switched_conductors,
    switched_pair_upper,
    upper_integer,
)

LOG_Z = Q("4.5")
LOG_Y = Q("15.4375")
RAMP = Q("0.012")
LOWER = Q("42.83")
UPPER = Q(43)
CERTIFIED_MARGINS = {30: Q("0.006104"), 42: Q("0.004283"), 66: Q("0.000205"),
                     70: Q("0.003332"), 78: Q("0.00012"), 110: Q("0.000288"),
                     130: Q("0.00036"), 154: Q("0.0001")}
FULL_CELL_MARGINS = {
    1938: Q("0.01322"), 2346: Q("0.01007"), 2622: Q("0.00795"),
    2958: Q("0.00664"), 3094: Q("0.01765"), 3162: Q("0.00574"),
    3230: Q("0.01301"), 3306: Q("0.00451"), 3458: Q("0.01597"),
    3534: Q("0.00360"), 3774: Q("0.00352"), 3910: Q("0.00986"),
    4002: Q("0.00103"), 4186: Q("0.01297"), 4218: Q("0.00136"),
    4278: Q("0.00010"), 4370: Q("0.00774"), 4522: Q("0.01115"),
    4930: Q("0.00644"), 5474: Q("0.00806"), 5510: Q("0.00431"),
    6118: Q("0.00599"), 6670: Q("0.00083"),
}
CONDUCTOR_PERIODS = (78, 130, 154)
PUBLISHED_ENDPOINT = 4 * 10**18
DIRECT_ENDPOINT = 4_000_000_034_359_738_368


@cache
def prime_data():
    z0, z1 = exp_interval(LOG_Z)
    assert 89 < z0 and z1 < 97
    y0, y1 = exp_interval(LOG_Y)
    cap = y1 // 1
    assert y0 // 1 == cap
    flags = bytearray(b"\1") * (cap + 1)
    flags[:2] = b"\0\0"
    for p in range(2, isqrt(cap) + 1):
        if flags[p]:
            flags[p * p::p] = b"\0" * ((cap - p * p) // p + 1)
    full = tuple(p for p in range(3, 90, 2) if flags[p])
    outer = tuple(p for p in range(97, cap + 1, 2) if flags[p])
    assert exp_interval(UPPER - 2 * (LOG_Y - RAMP))[1] < 200_000
    return full, outer, tuple(p for p in outer if p <= 200_000)


@cache
def first_bins():
    bins = {}
    scale = 10**14
    for p in prime_data()[1]:
        width = max(1, (1 << (p.bit_length() - 1)) // 128)
        right = p + width - p % width
        count, reciprocal, prime_sum = bins.get(right, (0, 0, 0))
        bins[right] = (count + 1, reciprocal + (scale + p - 2) // (p - 1), prime_sum + p)
    return [
        (min(LOG_Y, log_interval(right)[1] + Q(prime_sum - right * count, right * count)),
         count, Q(reciprocal, scale))
        for right, (count, reciprocal, prime_sum) in bins.items()
    ]


@cache
def square_bins():
    small = []
    large = 0
    scale = 10**16
    for p in prime_data()[1]:
        if p <= 16_384:
            small.append((log_interval(p)[1], 1, Q(1, p * (p - 1))))
        else:
            large += (scale + p * p - 1) // (p * p)
    return small, Q(large, scale)


def elementary(values, degree):
    sums = [Q(1)] + [Q(0)] * degree
    for value in values:
        for k in range(degree, 0, -1):
            sums[k] += value * sums[k - 1]
    return sums


@cache
def sieve_moments(primes, head_size, used_size, degree):
    """Principal coefficient and absolute conductor moments divided by V_E."""
    head, tail = primes[:head_size], primes[head_size:used_size]
    g = [Q(1, p - 1) for p in tail]
    assert sum(g) < 1
    x = [1 - 2 * gp for gp in g]
    polynomial = elementary(x, degree)
    mass = sum(polynomial)
    moment = Q(0)
    for p, gp, xp in zip(tail, g, x, strict=True):
        # Divide the elementary-symmetric generating polynomial by (1+xp*t).
        last = Q(1)
        short_sum = last
        for k in range(1, degree):
            last = polynomial[k] - xp * last
            short_sum += last
        moment += (1 - gp) * log_interval(p)[1] * short_sum
    relative_density = Q(1) / prod(map(density, primes[head_size:]))
    head_multiplier = relative_density * 2**head_size
    head_average = sum((log_interval(p)[1] for p in head), Q(0)) / 2
    principal = sum(elementary([-gp for gp in g], degree)) * relative_density
    return principal, mass * head_multiplier, (moment + mass * head_average) * head_multiplier


def progression_scale(a):
    return Q(upper_integer(6 * exp_interval(-a / 2)[1], 10**17), 10**17)


@cache
def upper_rows(primes, a, power):
    scale = progression_scale(a)
    rows = []
    for head_size in range(min(10, len(primes)) + 1):
        for used_size in range(head_size, len(primes) + 1):
            if sum(Q(1, p - 1) for p in primes[head_size:used_size]) >= 1:
                break
            for degree in (2, 4):
                main, mass, log_moment = sieve_moments(primes, head_size, used_size, degree)
                rows.append((
                    main + Q("0.61") * scale * mass,
                    scale * max(0, Q(50, 193) * log_moment - Q("0.28999") * mass),
                    scale * Q(50 * power, 193) * mass,
                ))
    return tuple(rows)


def ordinary_lower(primes, survival, a, b):
    scale = progression_scale(a)
    prime_power_budget = 6 * b / survival * (
        Q(3, 4) * exp_interval(-a / 2)[1]
        + (1 + len(primes) * exp_interval(LOG_Y)[1]) / 4 * exp_interval(-a)[1]
    )
    assert prime_power_budget < Q("0.000002")
    lower = []
    for head_size in range(5):
        if sum(Q(1, p - 1) for p in primes[head_size:]) >= 1:
            continue
        for degree in (3, 5):
            main, mass, log_moment = sieve_moments(primes, head_size, len(primes), degree)
            lower.append(main - scale * (Q(50, 193) * log_moment + Q("0.00001") * mass
                                         + Q("0.61") * main))
    first = sum_ordinary_charge(upper_rows(primes, a, 1), first_bins())
    square_small, square_tail = square_bins()
    multiplier = b / (2 * survival)
    square = sum_ordinary_charge(
        [*upper_rows(primes, a, 2), (multiplier, Q(0), Q(0))], square_small
    )
    y_lower = exp_interval(LOG_Y)[0]
    square = (square + multiplier * square_tail) / 2 + multiplier / (y_lower - 1)
    return max(lower) - first / 2 - square - Q("0.000002")


@cache
def harmonic_to(log_cap):
    cap = exp_interval(log_cap)[1] // 1
    scale = 10**14
    return Q(sum((scale + p - 1) // p for p in prime_data()[2] if p <= cap), scale)


@cache
def triple_main(b):
    t = LOG_Y - RAMP
    boundary = Q("0.00032")
    remainder = Q("0.0000086")
    harmonic = harmonic_to(b - 2 * t)
    rho = 3 * t * exp_interval(-t / 2)[1] / 25
    long_mass = log_interval((b - LOG_Z - t) / t)[1] + 2 * rho
    prime_sum_error = (3 * b / 2) * harmonic * (
        boundary / (3 * t) + boundary**2 * Q(4, 27)
        + remainder * (2 * long_mass + boundary)
        + RAMP / (6 * t**2)
    )
    return sharp_triple_principal(b, LOG_Y, prime_data()[2]) + prime_sum_error


@cache
def conductor_moments(primes, head_size):
    weights = switched_conductors(primes, head_size)
    plain = [Q(0), Q(0), Q(0)]
    discounted = plain.copy()
    for factors, weight in weights.items():
        if not factors:
            continue
        log_f = Q(upper_integer(log_interval(prod(factors))[1], 10**10), 10**10)
        t_f = sqrt_upper(prod(Q(2 * p - 3, p * (p - 2)) for p in factors))
        for k in range(3):
            plain[k] += weight * log_f**k
            discounted[k] += weight * log_f**k * t_f
    return weights[()], plain, discounted


@cache
def residue_counts(left, right, primes, head_size):
    """Enclose reciprocal mass and off-diagonal terms on a common integer grid."""
    left_floor = exp_interval(left)[0] // 1
    right_floor = exp_interval(right)[1] // 1
    scale = 10**12
    short = [(p, (scale + p - 1) // p)
             for p in prime_data()[2] if left_floor < p <= right_floor]
    max_modulus = (short[-1][0] - short[0][0]) // 2 if len(short) > 1 else 0
    charges = {}
    for factors in switched_conductors(primes, head_size):
        modulus = prod(factors)
        if modulus > max_modulus:
            continue
        counts = [0] * modulus
        weights = [0] * modulus
        charge = 0
        for p, reciprocal in short:
            residue = p % modulus
            charge += counts[residue] * reciprocal + weights[residue]
            counts[residue] += 1
            weights[residue] += reciprocal
        charges[modulus] = charge
    return sum(reciprocal for _, reciprocal in short), charges, scale


@cache
def residue_spacing(left, right, primes, head_size):
    """Bound d times the short-column off-diagonal term for every supported d."""
    _, charges, scale = residue_counts(left, right, primes, head_size)
    return sqrt_upper(Q(max((d * charge for d, charge in charges.items()), default=0), scale))


@cache
def conductor_short_moments(left, right, primes, head_size):
    harmonic, charges, scale = residue_counts(left, right, primes, head_size)
    moments = [Q(0), Q(0), Q(0)]
    for factors, weight in switched_conductors(primes, head_size).items():
        if not factors:
            continue
        primitive_count = prod(p - 2 for p in factors)
        off_diagonal = sum(
            prod(p - 3 for p in group) * charges.get(prod(group), 0)
            for size in range(len(factors) + 1)
            for group in combinations(factors, size)
            if 3 not in group
        )
        mean_square = Q(harmonic * primitive_count + off_diagonal, scale * primitive_count)
        log_f = Q(upper_integer(log_interval(prod(factors))[1], 10**10), 10**10)
        norm = sqrt_upper(mean_square)
        for k in range(3):
            moments[k] += weight * norm * log_f**k
    return tuple(moments)


@cache
def triple_coefficients(left, right, b):
    h_q, b_q = short_column_bounds(left, right, prime_data()[2])
    end = b - left - LOG_Y + Q("0.1")
    rows = []
    for split in map(Q, ("0.15", "0.3", "0.5", "0.7", "1")):
        c, d = long_column_bounds(LOG_Y, end, RAMP, split)
        c, d = (Q(upper_integer(x, 10**7), 10**7) for x in (c, d))
        rows.append((Q("0.255") * c**2 + Q("1.022") * c * d + Q("1.15") * d**2,
                     Q("0.51") * c * d + Q("1.022") * d**2,
                     Q("0.255") * d**2))
    return h_q, b_q, rows


def triple_upper(primes, survival, a, b, *, count_residues=False, by_conductor=False):
    end = b - 2 * LOG_Y
    scale = Q(upper_integer(3 * a * exp_interval(-a / 2)[1] / 2, 10**16), 10**16)
    totals = []
    for head_size in (1, 2, 3):
        main, absolute, discounted = conductor_moments(primes, head_size)
        errors = []
        for inner in [(8,), (9,), (10,), (11,), (9, 11)]:
            cuts = [LOG_Z, *(Q(x) for x in inner if LOG_Z < x < end), end]
            error = Q(0)
            for left, right in zip(cuts, cuts[1:]):
                h_q, b_q, rows = triple_coefficients(left, right, b)
                if by_conductor:
                    moments = conductor_short_moments(left, right, primes, head_size)
                else:
                    if count_residues:
                        cap = UPPER - 2 * LOG_Y if right == end else right
                        b_q = min(b_q, residue_spacing(left, cap, primes, head_size))
                    moments = tuple(h_q * w + b_q * wt
                                    for w, wt in zip(absolute, discounted, strict=True))
                error += min(sum(coeff * weight
                                 for coeff, weight in zip(row, moments, strict=True))
                             for row in rows)
            errors.append(error)
        totals.append((triple_main(b) * main + scale * min(errors)) / survival)
    return min(totals) + 6 * b * 90**2 * exp_interval(-2 * a)[1] / survival


def verify_coverage():
    lo, hi = exp_interval(UPPER)
    stop = lo // 1
    assert stop == hi // 1 == 4_727_839_468_229_346_561
    assert exp_interval(LOWER)[1] < PUBLISHED_ENDPOINT < DIRECT_ENDPOINT <= stop

    def inclusion_coefficients(periods):
        coefficients = {}
        for new in periods:
            updated = coefficients.copy()
            updated[new] = updated.get(new, 0) + 1
            for modulus, coefficient in coefficients.items():
                intersection = lcm(new, modulus)
                updated[intersection] = updated.get(intersection, 0) - coefficient
            coefficients = {modulus: c for modulus, c in updated.items() if c}
        return coefficients

    def count_multiples(coefficients, start, end):
        return sum(c * (end // modulus - start // modulus) for modulus, c in coefficients.items())

    old = inclusion_coefficients(CERTIFIED_MARGINS)
    all_periods = inclusion_coefficients((*CERTIFIED_MARGINS, *FULL_CELL_MARGINS))
    analytic = count_multiples(all_periods, PUBLISHED_ENDPOINT, stop)
    overlap = count_multiples(all_periods, PUBLISHED_ENDPOINT, DIRECT_ENDPOINT)
    contiguous = (DIRECT_ENDPOINT - PUBLISHED_ENDPOINT) // 2
    total = analytic + contiguous - overlap
    prior = count_multiples(old, DIRECT_ENDPOINT, stop) + contiguous
    assert prior == 67_645_700_161_223_712
    assert analytic == 69_896_999_742_057_895
    assert overlap == 3_299_687_254
    assert total == 69_897_013_622_239_825
    print(f"Analytic class coverage above 4e18: {analytic:,}")
    print(f"Analytic classes overlapping the direct extension: {overlap:,}")
    print(f"With the direct Goldbach extension: {total:,}")
    print(f"Newly covered by the additional divisibility classes: {total - prior:,}")
    print(f"Fraction of this even interval: {100 * total / ((stop - PUBLISHED_ENDPOINT) // 2):.8f}%")


def verify_full_cell_periods():
    for period, margin_floor in FULL_CELL_MARGINS.items():
        primes = tuple(p for p in prime_data()[0] if period % p)
        survival = prod(map(density, primes))
        ordinary = ordinary_lower(primes, survival, LOWER, UPPER)
        triple = triple_upper(primes, survival, LOWER, UPPER)
        bad = min(
            switched_pair_upper(primes, survival, head, LOWER, UPPER, 90, ratio_ramp=Q("0.03"))
            for head in (1, 2, 3)
            if sum(Q(1, p - 1) for p in primes[head:]) < 1
        )
        margin = ordinary - triple - bad
        assert margin > margin_floor, period
        print(f"Full-cell margin for multiples of {period}: {float(margin):.8f}", flush=True)


def verify():
    assert 3 * LOG_Y > UPPER
    assert LOWER - Q(log_interval(1000)[1]) > 17 * Q(19, 9)
    assert 14 * LOG_Z + 2 * LOG_Y < 94
    assert 5000 * exp_interval(-LOWER / 2)[1] < Q("0.00001")
    for periodic, margin_floor in CERTIFIED_MARGINS.items():
        primes = tuple(p for p in prime_data()[0] if periodic % p)
        survival = prod(map(density, primes))
        count_residues = periodic in (66, 110)
        step = Q("0.0125") if periodic in (*CONDUCTOR_PERIODS, 110) else Q("0.025")
        ratio_ramp = Q("0.03") if periodic in (78, 130) else Q("0.01")
        margins = []
        a = LOWER
        while a < UPPER:
            b = min(UPPER, a + step)
            ordinary = ordinary_lower(primes, survival, a, b)
            triple = triple_upper(primes, survival, a, b, count_residues=count_residues,
                                  by_conductor=periodic in CONDUCTOR_PERIODS)
            bad = min(switched_pair_upper(primes, survival, h, a, b, 90, ratio_ramp=ratio_ramp)
                      for h in (1, 2, 3))
            margin = ordinary - triple - bad
            margins.append(margin)
            print(f'{periodic:2d}  [{float(a):6.3f},{float(b):6.3f}]'
                  f'   {float(ordinary):.8f}  {float(triple):.8f}  '
                  f'{float(bad):.8f}  {float(margin):.8f}', flush=True)
            a = b
        print(f'Minimum normalized margin for multiples of {periodic}: '
              f'{float(min(margins)):.8f}', flush=True)
        assert min(margins) > margin_floor, periodic
    verify_full_cell_periods()
    verify_coverage()


if __name__ == '__main__':
    verify()
