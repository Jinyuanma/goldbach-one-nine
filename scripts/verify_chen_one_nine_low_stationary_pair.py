"""Directed bad-semiprime estimates with an oscillatory fixed ratio window."""

from fractions import Fraction as Q
from functools import cache
from math import comb, factorial, log, prod

from verify_chen_one_nine_low_poly_triples import round_up, screen_to
from verify_chen_one_nine_low_poly_weight import (
    LOG_Y, LOWER, SCREEN, TERMS, UPPER, WEIGHT_INTEGRAL, ordinary_bound,
    switch_mellin_moments, switch_polynomial,
)
from verify_chen_one_nine_low_range import (
    density, exp_interval, log_interval, long_column_bounds, outer_primes, switched_conductors,
)
from verify_chen_one_nine_low_stopping_switch import grouped_conductors, select_support

PI_LO = Q("3.141592653589793238462643383279")
PI_HI = PI_LO + Q(1, 10**30)
VOLUME = prod(map(density, SCREEN))


@cache
def sine_cells(parts):
    """Upper integrals of |sin(pi z)| on subintervals of one period."""
    cosine = []
    error = PI_HI**28 / factorial(28) + PI_HI - PI_LO
    for j in range(parts + 1):
        x = PI_LO * j / parts
        c = sum(Q((-1)**k, factorial(2 * k)) * x**(2 * k) for k in range(14))
        cosine.append(c)
    return tuple(round_up((lo - hi + 2 * error) / PI_LO)
                 for lo, hi in zip(cosine, cosine[1:]))


def sine_upper(lo, hi):
    """Bound |sin(pi x)| for x between two rational endpoints."""
    boundary = lo // 1 + Q(1, 2)
    if lo > boundary:
        boundary += 1
    if hi >= boundary:
        return Q(1)
    distances = [min(x % 1, 1 - x % 1) for x in (lo, hi)]
    distance = max(distances)
    argument = PI_LO * distance
    square = argument**2
    value = argument * (1 - square * (Q(1, 6) - square * (
        Q(1, 120) - square * (Q(1, 5040) - square / 362880)
    )))
    return min(Q(1), round_up(value + (PI_HI - PI_LO) * distance))


@cache
def stationary_moments(ramp):
    """Moments of |Ĥ(u)| with the phase of the sine retained."""
    width = UPPER / 19 + ramp / 2
    log_scale = round_up(PI_HI / (4 * width))
    argument = ramp / (2 * width)
    taper = PI_LO * argument
    top = 64
    parts = 16
    masses = [Q(0)] * 3
    for i in range(top * parts):
        lo, hi = Q(i, parts), Q(i + 1, parts)
        if lo:
            mass = sine_cells(parts)[i % parts] / lo * min(1, sine_upper(argument * lo, argument * hi) / (taper * lo))
        else:
            mass = PI_HI / parts
        logarithm = round_up(log_interval(1 + log_scale * hi)[1])
        for j in range(3):
            masses[j] += round_up(mass * logarithm**j)
    baseline = round_up(log_interval(1 + log_scale * top)[1])
    # The remaining weight log(1+c z)^j/z^2 decreases for j <= 2.
    # Sum its left endpoint bounds over complete periods of the sine.
    for j in range(3):
        integral = sum(comb(j, k) * factorial(k) * baseline**(j - k) for k in range(j + 1)) / top
        tail = 2 / (PI_LO * taper) * (baseline**j / top**2 + integral)
        masses[j] = 2 * (masses[j] + tail) / PI_LO
    return tuple(masses)


@cache
def principal(ramp):
    a, b = LOWER, UPPER
    left = Q("16.9")
    right = (b + b / 19 + ramp) / 2
    minimum = 2 * left
    integral = WEIGHT_INTEGRAL
    coeff = switch_polynomial()
    m0, m1, m2, m3 = (
        sum(c * Q(factorial(j), (k + 1)**(j + 1)) for k, c in coeff.items())
        for j in range(4)
    )
    main = log_interval(Q(10, 9))[1] * (m0 + m1 / a + m2 / (a * minimum)) / integral
    factor = 3 * b**2 / (minimum * a)**2
    main += 2 / (integral * a * (1 - ((b / 19 + ramp) / minimum)**2)) * (
        (ramp + (b - a) / 19) * (m0 + 2 * m1 / a + factor * m2)
        + (m1 + 2 * m2 / a + factor * m3) / 19
    )
    maxima = sum(Q(j, j + 1)**j / (j * (j + 1)) for j in range(1, TERMS + 1))
    column = b * exp_interval(-a / 2)[1] * right**2 * maxima / (25 * integral * left**2)
    endpoint = right**2 / 25 * (2 + (right - left) / 2)
    return round_up(main + column * (4 * exp_interval(right / 2)[1] + endpoint))


@cache
def nonprincipal_row(ramp):
    c, d = Q("1.24"), Q("0.59")
    computed = long_column_bounds(Q(17), Q("22.65"), Q("0.1"), Q("0.4"))
    assert computed[0] < c and computed[1] < d
    k0, k1, k2 = switch_mellin_moments()
    h0, h1, h2 = stationary_moments(ramp)
    first = k0 * h0
    second = k1 * h0 + k0 * h1
    third = k2 * h0 + 2 * k1 * h1 + k0 * h2
    return c**2 * first + 2 * c * d * second + d**2 * third, 2 * c * d * first + 2 * d**2 * second, d**2 * first


def stationary_support(cap, ramp, level, price):
    c, d, e = map(float, nonprincipal_row(ramp))
    scale = float(LOWER * exp_interval(-LOWER / 2)[1] / (2 * WEIGHT_INTEGRAL)) * float(price)

    def fee(modulus, _):
        value = log(modulus)
        return scale * (c + value * (d + e * value))

    return select_support(screen_to(cap), level, float(principal(ramp)), fee)


def stationary_bound(cap, head, ramp, *, support=None):
    a, b = LOWER, UPPER
    integral = WEIGHT_INTEGRAL
    primes = screen_to(cap)
    if support is None:
        conductors = switched_conductors(primes, head)
        principal_mass = conductors.pop(())
    else:
        principal_mass, conductors = grouped_conductors(support)
    main = principal(ramp) * principal_mass
    error = Q(0)
    c, d, e = nonprincipal_row(ramp)
    for factors, weight in conductors.items():
        log_f = sum(round_up(log_interval(p)[1]) for p in factors)
        error += round_up(weight * (c + log_f * (d + e * log_f)), 10**19)
    error *= round_up(a * exp_interval(-a / 2)[1] / (2 * integral))
    delta = Q(1, 1000)
    small = b * (delta**2 + delta * exp_interval(-a)[1]) / (2 * integral)
    endpoint = b * cap**2 * sum(Q(1, j) for j in range(1, TERMS + 1))
    endpoint *= exp_interval(-2 * a)[1] / integral
    return ((main + error + small + endpoint) / VOLUME,
            (main + error) / prod(map(density, primes)), main / VOLUME, error / VOLUME)


def verify():
    assert Q(9, 19) * (LOWER - log_interval(1000)[1]) > 17
    assert 10 * UPPER / 19 < Q("22.65")
    # The earlier triple certificate selects cutoffs at most 149.
    triple_deletion = Q("0.233181") * VOLUME / prod(map(density, screen_to(149)))
    ramps = tuple(map(Q, ("0.015", "0.02", "0.0275", "0.035")))
    candidates = [
        (stationary_bound(cap, head, ramp), cap, ramp, f"head {head}")
        for cap in (59, 67, 79, 89) for head in (2, 3) for ramp in ramps
    ]
    for cap, level, price in ((67, 600_000, Q(1, 5)), (79, 600_000, Q(1, 5)), (89, 120_000, Q(2, 5))):
        for ramp in ramps:
            support = stationary_support(cap, ramp, level, price)
            candidates.append((stationary_bound(cap, None, ramp, support=support), cap, ramp,
                               f"stopping support {len(support)}"))
    best, cap, ramp, rule = min(candidates)
    total, deletion, main, error = best
    assert triple_deletion + deletion < Q(1, 2)
    assert total < Q("0.117292")
    print(f"Fixed ratio window, cutoff {cap}, {rule}, ramp {ramp}")
    print(f"Principal {float(main):.10f}, remainder {float(error):.10f}, full upper {float(total):.10f}")
    upper_prime = exp_interval(LOG_Y)[0]
    ordinary = ordinary_bound(tuple(p for p in outer_primes() if 59 < p <= upper_prime))
    assert ordinary - total > Q("0.148012")
    print(f"Ordinary budget after bad pairs: {float(ordinary - total):.10f}")
    print(f"Margin using the earlier triple upper: {float(ordinary - total - Q('0.233181')):.10f}")


if __name__ == "__main__":
    verify()
