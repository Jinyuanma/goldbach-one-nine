"""Directed bounds for the segmented polynomial-weight triple switch."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, pairwise
from math import prod

from verify_chen_one_nine_low_poly_weight import (
    LOG_Y, LOG_Z, LOWER, SCREEN, TERMS, UPPER, WEIGHT_INTEGRAL,
    radial_moments, switch_mellin_moments, switch_polynomial,
)
from verify_chen_one_nine_low_range import (
    density, exp_interval, log_interval, long_column_bounds, outer_primes,
    sharp_triple_principal, sqrt_upper, switched_conductors, upper_integer,
)

UNIT = 10**14
WINDOWS = (LOG_Z, Q(7), Q(9), Q(11), Q("12.5"), UPPER - 2 * LOG_Y)
RAMPS = tuple(map(Q, ("0.025", "0.075", "0.15")))
SPLITS = tuple(map(Q, ("0.15", "0.3", "0.5", "0.8")))
CAPS = (59, 79, 109, 149, 199, 251)


def round_up(value, unit=UNIT):
    return Q(upper_integer(value, unit), unit)


@cache
def short_primes(left, right):
    floors = []
    for endpoint in (left, right):
        lower, upper = exp_interval(endpoint)
        assert lower // 1 == upper // 1
        floors.append(lower // 1)
    return tuple(p for p in outer_primes() if floors[0] < p <= floors[1])


@cache
def short_data(left, right):
    primes = short_primes(left, right)
    upper = primes[-1]
    harmonic = Q(sum((UNIT + p - 1) // p for p in primes), UNIT)
    spacing = 2 * sum((sqrt_upper(Q(upper, p)) - 1 for p in primes), Q(0))
    return harmonic, spacing


@cache
def residue_charge(left, right, modulus):
    primes = short_primes(left, right)
    if modulus == 1:
        return (len(primes) - 1) * short_data(left, right)[0]
    if 2 * modulus > primes[-1] - primes[0]:
        return Q(0)
    counts = defaultdict(int)
    weights = defaultdict(int)
    total = 0
    for prime in primes:
        if modulus % prime == 0:
            continue
        residue = prime % modulus
        reciprocal = (UNIT + prime - 1) // prime
        total += counts[residue] * reciprocal + weights[residue]
        counts[residue] += 1
        weights[residue] += reciprocal
    return Q(total, UNIT)


@cache
def short_norm(left, right, factors, exact):
    harmonic, spacing = short_data(left, right)
    possible = harmonic + spacing * prod(Q(2 * p - 3, p * (p - 2)) for p in factors)
    if not exact:
        return sqrt_upper(possible)
    # The absolute primitive orthogonality kernel has nonnegative divisor coefficients.
    eligible = tuple(p for p in factors if p != 3)
    off_diagonal = sum(
        prod(p - 3 for p in group) * residue_charge(left, right, prod(group))
        for degree in range(len(eligible) + 1)
        for group in combinations(eligible, degree)
    )
    exact_bound = harmonic + off_diagonal / prod(p - 2 for p in factors)
    return sqrt_upper(min(possible, exact_bound))


@cache
def sharp_main(left, right):
    return sharp_triple_principal(
        UPPER, LOG_Y, short_primes(left, right),
        weight_coefficients=tuple((k + 1, c) for k, c in switch_polynomial().items()),
        integral_weight=WEIGHT_INTEGRAL,
    )


@cache
def long_replacement(left, right, ramp):
    start = LOG_Y - ramp
    e = round_up(exp_interval(-start / 2)[1])
    epsilon = start * e / 25
    f_integral = radial_moments(switch_polynomial())[0]
    f_max = Q(3, 8)
    f_derivative = sum(Q(1, j) for j in range(1, TERMS + 1))
    kappa = Q("0.047") * e / start * (
        f_derivative + f_max / start + sum(
            abs(c) * (k - 1 + ((k - 1) * (k - 2) + (2 * k - 3) / start + 2 / start**2)
                      / (k - Q(1, 2)))
            for j, c in switch_polynomial().items() for k in (j + 1,)
        )
    )
    long_mass = log_interval((UPPER - left - start) / start)[1] + 6 * epsilon
    harmonic = short_data(left, right)[0]
    return round_up(UPPER * harmonic / (4 * WEIGHT_INTEGRAL) * (
        2 * epsilon * f_integral / start + epsilon**2 * f_max
        + kappa * (2 * long_mass + epsilon) + ramp * f_integral / start**2
    ))


@cache
def log_prime(prime):
    return round_up(log_interval(prime)[1])


@cache
def spectral_moments(left, right, primes, head, exact):
    conductors = switched_conductors(primes, head)
    short = tuple(p for p in short_primes(left, right) if p <= primes[-1] and p in primes)
    moments = [Q(0), Q(0), Q(0)]
    for factors, mass in conductors.items():
        if not factors:
            continue
        log_f = sum(map(log_prime, factors))
        cost = short_norm(left, right, factors, exact)
        for p in short:
            if p in factors and len(factors) > 1:
                cost += sqrt_upper(Q(1, p)) / (p - 2)
        for k in range(3):
            moments[k] += round_up(mass * cost * log_f**k, 10**19)
    principal = conductors[()] / min((density(p) for p in short), default=Q(1))
    return principal, tuple(moments)


@cache
def spectral_rows(left, ramp, moments=None):
    k0, k1, k2 = switch_mellin_moments() if moments is None else moments
    right = UPPER - left - LOG_Y + Q("0.1")
    rows = []
    for split in SPLITS:
        c, d = (round_up(x, 10**8) for x in long_column_bounds(LOG_Y, right, ramp, split))
        rows.append((c**2 * k0 + 2 * c * d * k1 + d**2 * k2,
                     2 * c * d * k0 + 2 * d**2 * k1, d**2 * k0))
    return rows


def window_bound(left, right, cap, head, ramp, exact):
    primes = screen_to(cap)
    principal_coeff, moments = spectral_moments(left, right, primes, head, exact)
    main = (sharp_main(left, right) + long_replacement(left, right, ramp)) * principal_coeff
    spectral = round_up(LOWER * exp_interval(-LOWER / 2)[1] / (4 * WEIGHT_INTEGRAL)) * min(
        sum(weight * value for weight, value in zip(row, moments, strict=True))
        for row in spectral_rows(left, ramp)
    )
    survival = prod(map(density, SCREEN))
    endpoint = UPPER * cap**2 * sum(Q(1, j) for j in range(1, TERMS + 1))
    endpoint *= round_up(exp_interval(-2 * LOWER)[1], 10**46) / WEIGHT_INTEGRAL
    return ((main + spectral + endpoint) / survival,
            (main + spectral) / prod(map(density, primes)), main / survival, spectral / survival)


@cache
def screen_to(cap):
    return (*SCREEN, *(p for p in outer_primes() if SCREEN[-1] < p <= cap))


def shallow_screen_main_floor():
    """Lower bound for the independent-model principal cost of a shallow switch."""
    left_log = Q("42.99")
    sharp_lower = sharp_triple_principal(
        left_log, LOG_Y, short_primes(LOG_Z, left_log - 2 * LOG_Y),
        weight_coefficients=tuple((k + 1, c) for k, c in switch_polynomial().items()),
        integral_weight=WEIGHT_INTEGRAL, lower_bound=True,
    )
    volume = prod(map(density, screen_to(593))) / prod(map(density, SCREEN))
    assert sharp_lower > Q("0.22296905")
    assert Q("0.22296905") * volume > Q("0.14540")
    return sharp_lower, sharp_lower * volume


def verify():
    total = Q(0)
    deletion_cost = Q(0)
    for left, right in pairwise(WINDOWS):
        estimate, cap, head, ramp = min(
            (window_bound(left, right, cap, head, ramp, False), cap, head, ramp)
            for cap in CAPS for head in (1, 2, 3) for ramp in RAMPS
            if sum(Q(1, p - 1) for p in screen_to(cap)[head:]) < 1
        )
        estimate = min(estimate, window_bound(left, right, cap, head, ramp, True))
        bound, cost, main, spectral = estimate
        total += bound
        deletion_cost += cost
        print(f"({float(left):.2f}, {float(right):.2f}]  cap={cap}, head={head}, ramp={ramp}  "
              f"main={float(main):.10f}  spectral={float(spectral):.10f}  total={float(bound):.10f}",
              flush=True)
    assert deletion_cost < Q(1, 2)
    assert total < Q("0.236807")
    print(f"Complete triple charge: {float(total):.10f}")
    print(f"Difference against the strict 0.14522 budget: {float(total - Q('0.14522')):.10f}")
    sharp, floor = shallow_screen_main_floor()
    print(f"Sharp surrogate principal lower bound at log N = 42.99: {float(sharp):.10f}")
    print(f"Minimum normalized surrogate principal with all cutoffs <= 593: {float(floor):.10f}")


if __name__ == "__main__":
    verify()
