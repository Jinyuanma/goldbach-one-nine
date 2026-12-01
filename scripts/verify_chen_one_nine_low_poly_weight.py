"""Check the ordinary-sieve bound and continuous switch budgets for a polynomial weight."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from math import factorial, prod

from verify_chen_one_nine_deeper_screen import sieve_moments
from verify_chen_one_nine_low_range import (
    SCREENED_PRIMES,
    density,
    exp_interval,
    log_interval,
    long_column_bounds,
    outer_primes,
    ratio_fourier_moments,
    sharp_triple_principal,
    sum_ordinary_charge,
    switched_conductors,
    upper_integer,
)

LOWER = Q('42.83')
UPPER = Q(43)
LOG_Z = Q('4.1')
LOG_Y = Q('14.35')
SCREEN = (*SCREENED_PRIMES, 59)
TERMS = 24
WEIGHT_INTEGRAL = Q(1, 4) - Q(1, 2 * (TERMS + 1) * (TERMS + 2))


def kernel_scale():
    beta = Q(2, 3)
    integral_half = Q(0)
    for j in range(1, TERMS + 1):
        beta *= Q(j, 1) / (j + Q(3, 2))
        integral_half += beta / j
    tail = Q(4, 9) - integral_half
    majorant = 1 + Q(15, 4) * tail
    return Q(upper_integer(majorant * exp_interval(-LOWER / 2)[1]
                           / (Q(3, 2) * WEIGHT_INTEGRAL), 10**18), 10**18)


def bounds_for_outer(primes, scale, power):
    rows = []
    for head in range(min(10, len(primes)) + 1):
        for used in range(head, len(primes) + 1):
            if sum(Q(1, p - 1) for p in primes[head:used]) >= 1:
                break
            for degree in (2, 4):
                main, mass, log_moment = sieve_moments(primes, head, used, degree)
                rows.append((main + Q(3, 2) * scale * mass,
                             scale * max(0, log_moment / 2 - Q('0.69') * mass),
                             scale * Q(power, 2) * mass))
    return rows


def outer_bins(primes, log_cap=LOG_Y):
    buckets = {}
    unit = 10**14
    for p in primes:
        width = max(1, (1 << (p.bit_length() - 1)) // 128)
        hi = p + width - p % width
        count, reciprocal, prime_sum = buckets.get(hi, (0, 0, 0))
        buckets[hi] = (count + 1, reciprocal + (unit + p - 2) // (p - 1), prime_sum + p)
    return [(min(log_cap, log_interval(hi)[1] + Q(p_sum - hi * count, hi * count)),
             count, Q(reciprocal, unit))
            for hi, (count, reciprocal, p_sum) in buckets.items()]


def ordinary_bound(primes):
    survival = prod(map(density, SCREEN))
    y = exp_interval(LOG_Y)[0]
    scale = kernel_scale()
    archimedean = log_interval(Q(100, 314))[1] / 2 - Q(1, 8)
    outer_euler = (2 * log_interval(60)[1] + 2) / 59**2 + log_interval(59)[1] / (58 * (59**2 - 1))
    assert archimedean + outer_euler + Q('0.000015') < -Q('0.69')
    max_log_modulus = 14 * LOG_Z + 2 * LOG_Y
    assert max_log_modulus < 94
    residue_cost = 2 + Q(3, 8) * UPPER * ((94 + UPPER) / log_interval(2)[0] + len(SCREEN))
    assert residue_cost * exp_interval(-LOWER / 2)[1] < Q('0.00001')
    endpoints = UPPER / (WEIGHT_INTEGRAL * survival) * (
        Q(19, 8) * exp_interval(-LOWER / 2)[1]
        + Q(3, 8) * (1 + len(SCREEN) * exp_interval(LOG_Y)[1]) * exp_interval(-LOWER)[1]
    )
    lower = []
    for head in range(5):
        if sum(Q(1, p - 1) for p in SCREEN[head:]) >= 1:
            continue
        for degree in (3, 5):
            main, mass, moment = sieve_moments(SCREEN, head, len(SCREEN), degree)
            lower.append(main * (1 - Q(3, 2) * scale) - scale * (moment / 2 + Q('2.001') * mass))
    sieve_lower = max(lower)
    first = sum_ordinary_charge(bounds_for_outer(SCREEN, scale, 1), outer_bins(primes)) / 2
    squares = [(log_interval(p)[1], 1, Q(1, p * (p - 1))) for p in primes if p <= 16_384]
    multiplier = UPPER / (2 * survival)
    square = sum_ordinary_charge([*bounds_for_outer(SCREEN, scale, 2), (multiplier, Q(0), Q(0))], squares)
    unit = 10**17
    square += multiplier * Q(sum((unit + p * p - 1) // (p * p) for p in primes if p > 16_384), unit)
    square = square / 2 + multiplier / (y - 1)
    return sieve_lower - first - square - endpoints


def switch_coefficients():
    coeff = defaultdict(Q)
    for j in range(1, TERMS + 1):
        coeff[j] += Q(1, j)
        for k in range(1, 5):
            coeff[j + k] -= 1 / (j * k * UPPER)
    return coeff


def switch_polynomial():
    coeff = defaultdict(Q)
    for k, value in switch_coefficients().items():
        coeff[k] += value
        coeff[k + 1] -= value
    return {k: value for k, value in coeff.items() if value}


def radial_moments(coeff):
    return [sum(c * Q(factorial(j), (k + 1)**(j + 1)) for k, c in coeff.items()) for j in range(3)]


def continuous_bad_pairs(coeff):
    log_min = LOWER - log_interval(1000)[1]
    moments = radial_moments(coeff)
    return log_interval(Q(10, 9))[1] / WEIGHT_INTEGRAL * (
        moments[0] + moments[1] / LOWER + moments[2] / (LOWER * log_min)
    )


@cache
def switch_mellin_moments(order=2):
    """Moments of the positive envelope for the switched Mellin kernel."""
    coefficients = [(abs(v), (j + Q(1, 2)) * (j + Q(3, 2))) for j, v in switch_coefficients().items()]
    points = [Q(k, 64) for k in range(65)]
    for i in range(10):
        points.extend(2**i * (1 + Q(j, 64)) for j in range(1, 65))
    unit = 10**18
    moments = [Q(0)] * (order + 1)
    for low, high in zip(points, points[1:]):
        kernel = sum(value / (low**2 + radius) for value, radius in coefficients)
        log_high = Q(upper_integer(log_interval(4 + high)[1], unit), unit)
        for k in range(order + 1):
            moments[k] += Q(upper_integer(kernel * (high - low) * log_high**k, unit), unit)
    top = points[-1]
    tail = sum(c for c, _ in coefficients) / top
    log_top = log_interval(4 + top)[1]
    moment = Q(1)
    for k in range(order + 1):
        if k:
            moment = log_top**k + k * moment
        moments[k] = (moments[k] + tail * moment) / Q('3.14')
    return tuple(moments)


def polynomial_bad_pair_bound(primes, head_size, cap):
    """Bound the full bad-pair switch, normalized by X V_N of this screen."""
    a, b = LOWER, UPPER
    left, right = Q(17), Q('22.65')
    column_ramp, ratio_ramp, delta = Q('0.1'), Q('0.03'), Q(1, 1000)
    assert Q(9, 19) * (a - log_interval(1000)[1]) > left
    assert 10 * b / 19 < right
    A, B = left - column_ramp, 10 * b / 19 + ratio_ramp / 2
    T = 2 * A
    radial0, radial1, radial2 = radial_moments(switch_polynomial())
    main = log_interval(Q(10, 9))[1] * (radial0 + radial1 / a + radial2 / (a * T)) / WEIGHT_INTEGRAL
    main += (2 * ratio_ramp * (radial0 + 2 * radial1 / a + 3 * b**2 * radial2 / (T * a)**2)
             / (a * WEIGHT_INTEGRAL * (1 - (Q(1, 19) + ratio_ramp / T)**2)))
    maxima = sum(Q(j, j + 1)**j / (j * (j + 1)) for j in range(1, TERMS + 1))
    column = b * exp_interval(-a / 2)[1] * B**2 * maxima / (25 * WEIGHT_INTEGRAL * A**2)
    endpoint = B**2 / 25 * (2 + (B - A) / 2)
    main += column * (4 * exp_interval(B / 2)[1] + endpoint)
    c, d = Q('1.24'), Q('0.59')
    c_upper, d_upper = long_column_bounds(left, right, column_ramp, Q('0.4'))
    assert c_upper < c and d_upper < d
    k0, k1, k2 = switch_mellin_moments()
    radius = b / 19 + ratio_ramp / 2 + Q(16, 15 * 19)
    h0, h1, h2 = ratio_fourier_moments(radius, ratio_ramp)
    moments = switched_conductors(primes, head_size)
    error = Q(0)
    for factors, weight in moments.items():
        if not factors:
            continue
        f = prod(factors)
        c_f = c + d * Q(upper_integer(log_interval(f)[1], 10**10), 10**10)
        error += weight * (c_f**2 * k0 * h0 + 2 * c_f * d * (k1 * h0 + k0 * h1)
                           + d**2 * (k2 * h0 + 2 * k1 * h1 + k0 * h2))
    error *= a * exp_interval(-a / 2)[1] / (2 * WEIGHT_INTEGRAL)
    tail = b / (2 * WEIGHT_INTEGRAL) * (delta**2 + delta * exp_interval(-a)[1])
    endpoint = (b / WEIGHT_INTEGRAL * sum(Q(1, j) for j in range(1, TERMS + 1))
                * cap**2 * exp_interval(-2 * a)[1])
    return (main * moments[()] + error + tail + endpoint) / prod(map(density, primes))


def verify():
    lower_z, upper_z = exp_interval(LOG_Z)
    assert 59 < lower_z < upper_z < 61
    assert 3 * LOG_Y > UPPER
    lo, hi = exp_interval(LOG_Y)
    assert lo // 1 == hi // 1
    primes = tuple(p for p in outer_primes() if 59 < p <= hi // 1)
    ordinary = ordinary_bound(primes)
    assert ordinary > Q('0.26530')
    print(f'Ordinary lower bound, normalized by X V_E: {float(ordinary):.10f}', flush=True)
    coeff = switch_polynomial()
    triples = sharp_triple_principal(UPPER, LOG_Y, primes,
                                     weight_coefficients=tuple((k + 1, value) for k, value in coeff.items()),
                                     integral_weight=WEIGHT_INTEGRAL)
    bad_pairs = continuous_bad_pairs(coeff)
    target = ordinary * prod(map(density, SCREEN)) / (triples + bad_pairs)
    print(f'Sharp continuous triple principal, before p-sieving: {float(triples):.10f}')
    print(f'Continuous bad semiprime principal, before p-sieving: {float(bad_pairs):.10f}')
    print(f'Combined p-sieve density budget before switch errors: {float(target):.10f}')
    full_bad_pairs = polynomial_bad_pair_bound(SCREEN, 3, 59)
    assert full_bad_pairs < Q('0.120074')
    assert Q('0.14522') < ordinary - full_bad_pairs < Q('0.14524')
    print(f'Certified bad semiprime charge, normalized by X V_E: {float(full_bad_pairs):.10f}')
    print(f'Remaining normalized budget for the full triple switch: {float(ordinary - full_bad_pairs):.10f}')


if __name__ == '__main__':
    verify()
