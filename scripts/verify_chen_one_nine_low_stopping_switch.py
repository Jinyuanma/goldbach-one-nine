"""Verify the low polynomial switch with finite upper-sieve stopping rules."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import pairwise
from math import isqrt, log, prod, sqrt

from verify_chen_one_nine_low_poly_triples import (
    LOG_Y, LOWER, RAMPS, SCREEN, SPLITS, TERMS, UPPER, WEIGHT_INTEGRAL, WINDOWS,
    long_replacement, round_up, screen_to, sharp_main, short_data, short_norm,
    short_primes, spectral_rows, window_bound,
)
from verify_chen_one_nine_low_poly_weight import switch_mellin_moments, switch_polynomial
from verify_chen_one_nine_low_range import (
    density, exp_interval, log_interval, long_column_bounds, sharp_triple_principal,
    sqrt_upper, switched_conductors,
)


def pointwise_row(left, right, ramp):
    return min(
        (tuple(round_up(x, 10**8) for x in long_column_bounds(left, right, ramp, split))
         for split in SPLITS),
        key=lambda row: row[0] + 12 * row[1],
    )


def t_factor(prime):
    return Q(2 * prime - 3, prime * (prime - 2))


@cache
def middle_mass(left, ramp, log_y=LOG_Y):
    start = log_y - ramp
    end = (UPPER - left) / 2 + Q("0.3")
    upper = round_up(exp_interval(end)[1])
    harmonic = spacing = Q(0)
    while start < end:
        stop = min(end, start + Q(1, 8))
        rho = sum(round_up(3 * t * exp_interval(-t / 2)[1] / 25) for t in (start, stop))
        mass = round_up(log_interval(stop / start)[1] + rho)
        low = exp_interval(start)[0] // 1
        high = round_up(exp_interval(stop)[1])
        companion = min(upper / 2, 2 * (sqrt_upper(upper * high) - low))
        harmonic += mass
        spacing += mass * companion
        start = stop
    return harmonic, spacing


@cache
def middle_row(left, ramp, moments=None):
    """One long pointwise bound for the complementary column P + P_long."""
    end = UPPER - left - LOG_Y + Q("0.1")
    midpoint = (UPPER - left) / 2
    width = Q("0.3")
    assert LOG_Y <= midpoint < midpoint + width < end
    first = pointwise_row(LOG_Y, end, ramp)
    second = pointwise_row(midpoint + width, end, width)
    k0, k1, _ = switch_mellin_moments() if moments is None else moments
    c, d = (x + y for x, y in zip(first, second, strict=True))
    return k0 * c + k1 * d, k0 * d


@cache
def spectral_components(left, right, ramp, factors, moments=None):
    logarithm = round_up(log_interval(prod(factors))[1])
    square_cost = min(
        row[0] + logarithm * (row[1] + logarithm * row[2])
        for row in spectral_rows(left, ramp, moments)
    )
    tc = prod(map(t_factor, factors))
    h, spacing = middle_mass(left, ramp)
    linear = middle_row(left, ramp, moments)
    linear_cost = linear[0] + linear[1] * logarithm
    middle_cost = linear_cost * sqrt_upper(h + spacing * tc)
    correction = Q(0)
    if len(factors) > 1:
        short = short_primes(left, right)
        for prime in factors:
            if prime in short:
                correction_middle = linear_cost * sqrt_upper(h + spacing * tc / t_factor(prime))
                correction += sqrt_upper(Q(1, prime)) * min(square_cost, correction_middle) / (prime - 2)
    return min(square_cost, middle_cost), correction


@cache
def spectral_cost(left, right, ramp, factors, exact, moments=None):
    pointwise, correction = spectral_components(left, right, ramp, factors, moments)
    return round_up(short_norm(left, right, factors, exact) * pointwise + correction)


def stop_support(left, right, cap, ramp, level, price):
    """Select a legal support. This heuristic cannot change its directed numerical bounds."""
    primes = screen_to(cap)
    switch = float(sharp_main(left, right) + long_replacement(left, right, ramp))
    scale = float(round_up(LOWER * exp_interval(-LOWER / 2)[1] / (4 * WEIGHT_INTEGRAL)))
    h, spacing = map(float, short_data(left, right))
    middle_h, middle_spacing = map(float, middle_mass(left, ramp))
    square_rows = [tuple(map(float, row)) for row in spectral_rows(left, ramp)]
    linear = tuple(map(float, middle_row(left, ramp)))

    def fee(d, t):
        log_d = log(d)
        square = min(row[0] + log_d * (row[1] + log_d * row[2]) for row in square_rows)
        one_middle = sqrt(middle_h + middle_spacing * t) * (linear[0] + linear[1] * log_d)
        return float(price) * scale * sqrt(h + spacing * t) * min(square, one_middle)

    return select_support(primes, level, switch, fee)


def select_support(primes, level, principal, fee):
    prefix_volume = [1.0]
    for prime in primes[:-1]:
        prefix_volume.append(prefix_volume[-1] * float(density(prime)))
    t_values = tuple(float(t_factor(p)) for p in primes)

    def even(factors, d, last, g, t, limit):
        cost = 0.0
        support = []
        for i in range(last):
            prime = primes[i]
            amount = g / (prime - 1)
            reject = principal * prefix_volume[i] * amount
            branch, keep = odd((*factors, prime), d * prime, i, amount, t * t_values[i], reject)
            cost += branch
            if cost >= limit:
                break
            support.extend(keep)
        return cost, support

    def odd(factors, d, last, g, t, reject):
        if d > level or (last and d * primes[last - 1] > level):
            return reject, []
        cost = fee(d, t)
        kept = [factors]
        for i in range(last):
            if cost >= reject:
                return reject, []
            prime = primes[i]
            child = (*factors, prime)
            modulus = d * prime
            inherited, below = even(child, modulus, i, g / (prime - 1), t * t_values[i], reject - cost)
            cost += fee(modulus, t * t_values[i]) + inherited
            kept.append(child)
            kept.extend(below)
        if cost >= reject:
            return reject, []
        return cost, kept

    _, kept = even((), 1, len(primes), 1.0, 1.0, float("inf"))
    support = {(), *kept}
    assert len(support) == 1 + len(kept)
    for factors in kept:
        assert factors[:-1] in support and prod(factors) <= level
        assert tuple(sorted(set(factors), reverse=True)) == factors
        assert all(p in primes for p in factors)
        if len(factors) % 2:
            assert all((*factors, p) in support for p in primes if p < factors[-1])
    return ((), *kept)


def grouped_conductors(support):
    return grouped_weighted_conductors((factors, (-1)**len(factors)) for factors in support)


def grouped_weighted_conductors(terms):
    principal = Q(0)
    conductors = defaultdict(lambda: [0, 0])
    grid = 10**25
    for factors, coefficient in terms:
        term = Q(coefficient) / prod(p - 1 for p in factors)
        principal += term
        floor = term * grid // 1
        ceil = -((-term * grid) // 1)
        subsets = [()]
        for prime in reversed(factors):
            subsets.extend([(*previous, prime) for previous in subsets])
        for subset in subsets[1:]:
            moment = conductors[subset]
            moment[0] += floor
            moment[1] += ceil
    return principal, {
        f: Q(max(abs(lo), abs(hi)), grid) * prod(p - 2 for p in f)
        for f, (lo, hi) in conductors.items()
    }


def directed_bound(left, right, cap, ramp, conductors, exact, *,
                   main_bound=None, integral=WEIGHT_INTEGRAL, moments=None, spectral_bounds=None):
    principal, masses = conductors
    primes = screen_to(cap)
    short_density = min((density(p) for p in short_primes(left, right) if p <= cap), default=Q(1))
    if main_bound is None:
        main_bound = sharp_main(left, right) + long_replacement(left, right, ramp)
    main = main_bound * principal / short_density
    scale = round_up(LOWER * exp_interval(-LOWER / 2)[1] / (4 * integral))
    spectral = scale * sum(
        round_up(mass * (spectral_cost(left, right, ramp, factors, exact, moments)
                         if spectral_bounds is None else spectral_bounds[factors]), 10**19)
        for factors, mass in masses.items() if factors
    )
    endpoint = UPPER * cap**2 * sum(Q(1, j) for j in range(1, TERMS + 1))
    endpoint *= round_up(exp_interval(-2 * LOWER)[1], 10**46) / integral
    survival = prod(map(density, SCREEN))
    return ((main + spectral + endpoint) / survival,
            (main + spectral) / prod(map(density, primes)), main / survival, spectral / survival)


def sqrt_lower(value):
    unit = 10**12
    return Q(isqrt(value * unit**2 // 1), unit)


@cache
def sharp_floor(left, right):
    return sharp_triple_principal(
        Q("42.99"), LOG_Y, short_primes(left, right),
        weight_coefficients=tuple((j + 1, c) for j, c in switch_polynomial().items()),
        integral_weight=WEIGHT_INTEGRAL, lower_bound=True,
    )


def stopping_floor(left, right, ramp):
    """Minimize a directed relaxation over all stopping trees, without a modulus cap."""
    grid = 10**17
    prime_cut = 6000
    primes = screen_to(prime_cut)
    principal = sharp_floor(left, right)
    scale = round_up(LOWER * exp_interval(-LOWER / 2)[1] / (4 * WEIGHT_INTEGRAL))
    short = sqrt_lower(short_data(left, right)[0])
    middle = sqrt_lower(middle_mass(left, ramp)[0])
    square_rows = spectral_rows(left, ramp)
    c, d = middle_row(left, ramp)
    log_two = log_interval(2)[0]
    fee_by_size = []
    for i in range(129):
        log_lower = i * log_two
        square = min(a + log_lower * (b + e * log_lower) for a, b, e in square_rows)
        fee_by_size.append(scale * short * min(square, middle * (c + d * log_lower)) * grid // 1)
    volume = Q(1)
    rejection = []
    for prime in primes:
        rejection.append(principal * volume * grid // 1)
        volume *= density(prime)

    # A newly appended root must pay for every even child. The roots beyond
    # prime_cut cannot repay this cost even with every subsequent odd child discarded.
    far_root_fee = (len(primes) - 1) * (fee_by_size[4] // 4)
    assert far_root_fee >= principal * volume * grid / (prime_cut - 1)

    def fee(modulus, numerator, denominator):
        index = min(128, modulus.bit_length() - 1)
        return fee_by_size[index] * numerator // denominator

    def odd(modulus, last, numerator, denominator):
        dropped = rejection[last] // denominator
        retained = fee(modulus, numerator, denominator)
        for j in range(last):
            if retained >= dropped:
                return dropped
            p = primes[j]
            child = modulus * p
            child_num = numerator * (p - 3)
            child_den = denominator * (p - 1)
            retained += fee(child, child_num, child_den)
            for k in range(j):
                if retained >= dropped:
                    return dropped
                q = primes[k]
                retained += odd(child * q, k, child_num * (q - 3), child_den * (q - 1))
        return min(retained, dropped)

    bound = principal * volume * grid // 1
    for i, prime in enumerate(primes):
        bound += odd(prime, i, prime - 3, prime - 1)
    return Q(bound, grid) / prod(map(density, SCREEN))


def verify():
    configurations = (
        (109, 3, Q("0.025"), ((109, 600_000, Q("0.2")), (149, 1_200_000, Q("0.2")),
                             (599, 1_200_000, Q("0.2")))),
        (79, 3, Q("0.025"), ((109, 600_000, Q("0.2")),)),
        (59, 3, Q("0.025"), ()),
        (59, 2, Q("0.075"), ((79, 600_000, Q("0.2")),)),
        (59, 1, Q("0.075"), ((59, 120_000, Q("0.2")), (79, 600_000, Q("0.2")))),
    )
    total = deletion = Q(0)
    for (left, right), (cap, head, ramp, trials) in zip(pairwise(WINDOWS), configurations, strict=True):
        weights = switched_conductors(screen_to(cap), head)
        principal = weights.pop(())
        best = min(window_bound(left, right, cap, head, ramp, True),
                   directed_bound(left, right, cap, ramp, (principal, weights), True))
        chosen = f"Bonferroni through {cap}"
        for limit, level, price in trials:
            support = stop_support(left, right, limit, ramp, level, price)
            candidate = directed_bound(left, right, limit, ramp, grouped_conductors(support), True)
            print(f"({float(left):g}, {float(right):g}] stopped cutoff={limit}, "
                  f"support={len(support)}, upper={float(candidate[0]):.10f}", flush=True)
            if candidate < best:
                best = candidate
                chosen = f"stopped at {level} through {limit}"
        bound, cost, main, spectral = best
        total += bound
        deletion += cost
        print(f"({float(left):g}, {float(right):g}] {chosen}, main={float(main):.10f}, "
              f"remainder={float(spectral):.10f}, upper={float(bound):.10f}", flush=True)
    assert deletion < Q(1, 2)
    assert total < Q("0.233181")
    print(f"Complete triple charge: {float(total):.10f}")
    floor = Q(0)
    for left, right in pairwise(WINDOWS):
        lower = min(stopping_floor(left, right, ramp) for ramp in RAMPS)
        floor += lower
        print(f"({float(left):g}, {float(right):g}] relaxed stopping floor={float(lower):.10f}", flush=True)
    assert floor > Q("0.18426")
    print(f"Relaxed stopping floor: {float(floor):.10f}")


if __name__ == "__main__":
    verify()
