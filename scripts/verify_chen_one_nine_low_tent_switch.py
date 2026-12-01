"""Full switch bounds for the width-two tent and polynomial mixture."""

from fractions import Fraction as Q
from functools import cache
from itertools import pairwise
from math import comb, factorial, prod

from verify_chen_one_nine_low_poly_triples import (
    LOG_Y, LOWER, SCREEN, UPPER, WEIGHT_INTEGRAL, WINDOWS, long_replacement,
    round_up, screen_to, sharp_main, short_data, short_primes,
)
from verify_chen_one_nine_low_poly_weight import polynomial_bad_pair_bound, switch_mellin_moments
from verify_chen_one_nine_low_range import (
    density, exp_interval, log_interval, long_column_bounds, ratio_fourier_moments,
    sqrt_upper, switched_conductors,
)
from verify_chen_one_nine_low_stopping_switch import directed_bound, grouped_conductors, stop_support
from verify_chen_one_nine_low_tent_weight import (
    continuous_principals, exp_hi, exp_lo, mixed_tent_constants, ordinary_weight,
    radial_cells, tent_constants,
)

WIDTH = Q(2)
AMOUNT = Q(1, 5)
VOLUME = prod(map(density, SCREEN))


def add(*intervals):
    return sum(lo for lo, _ in intervals), sum(hi for _, hi in intervals)


def mul(first, second):
    products = [x * y for x in first for y in second]
    return min(products), max(products)


def scale(interval, constant):
    return tuple(sorted(constant * value for value in interval))


def abs_upper(interval):
    return max(map(abs, interval))


@cache
def geometry():
    """Bound Sobolev energies and the variation needed for prime replacement."""
    energy = [Q(0)] * 4
    maximum = derivative = variation = second_variation = Q(0)
    step = Q(1, 64)
    for j in range(int(2 * WIDTH / step)):
        lo = j * step
        hi = lo + step
        exponential = exp_lo(lo), exp_hi(hi)
        z = add(exponential, (-1, -1))
        plus = exp_lo(lo / 2), exp_hi(hi / 2)
        minus = exp_lo(-hi / 2), exp_hi(-lo / 2)
        a = exp_lo(lo / 2) - exp_hi(-lo / 2), exp_hi(hi / 2) - exp_lo(-hi / 2)
        da = scale(add(plus, minus), Q(1, 2))
        discount = 1 - hi / UPPER, 1 - lo / UPPER
        left_branch = hi <= WIDTH
        tent = (lo / WIDTH, hi / WIDTH) if left_branch else (2 - hi / WIDTH, 2 - lo / WIDTH)
        slope = (1 if left_branch else -1) / WIDTH
        p = mul(discount, tent)
        dp = add(scale(discount, slope), scale(tent, -1 / UPPER))
        ddp = (-2 * slope / UPPER,) * 2
        d = add(scale(mul(exponential, p), Q(1, 2)), mul(z, dp))
        if lo:
            v = -log_interval(1 - exp_hi(-lo))[0]
            v2_integral = step * v**2
        else:
            v = log_interval((1 + step) / step)[1]
            v2_integral = step * (v**2 + 2 * v + 2)
        for k, magnitude in enumerate((abs_upper(p), abs_upper(d))):
            energy[k] += round_up(step * magnitude**2)
            energy[k + 2] += round_up(v2_integral * magnitude**2)
        first = add(mul(da, p), mul(a, dp))
        second = add(scale(mul(a, p), Q(1, 4)), scale(mul(da, dp), 2), mul(a, ddp))
        maximum = max(maximum, round_up(mul(a, p)[1]))
        derivative = max(derivative, round_up(abs_upper(mul(z, first))))
        variation += round_up(step * abs_upper(first))
        second_variation += round_up(step * abs_upper(add(mul(exponential, first), mul(z, second))))
    for u, change in ((WIDTH, 2 / WIDTH), (2 * WIDTH, 1 / WIDTH)):
        second_variation += round_up(
            (exp_hi(u) - 1) * (exp_hi(u / 2) - exp_lo(-u / 2)) * (1 - u / UPPER) * change
        )
    return tuple(energy), (maximum, derivative, variation, second_variation)


@cache
def logarithmic_integral(radius):
    """Integrate log(4+|t|)^{2j}/(t²+radius²) with measure dt/(2π)."""
    top = Q(2048)
    points = [Q(k, 64) for k in range(65)]
    for power in range(11):
        points.extend(2**power * (1 + Q(j, 64)) for j in range(1, 65))
    assert points[-1] == top
    moments = [Q(0), Q(0)]
    for left, right in pairwise(points):
        mass = (right - left) / (left**2 + radius**2)
        logarithm = round_up(log_interval(4 + right)[1])
        for j in (1, 2):
            moments[j - 1] += round_up(mass * logarithm**(2 * j))
    baseline = round_up(log_interval(4 + top)[1])
    for j in (1, 2):
        tail = sum(comb(2 * j, k) * factorial(k) * baseline**(2 * j - k) for k in range(2 * j + 1))
        moments[j - 1] = (moments[j - 1] + tail / top) / Q("3.14")
    return 1 / (2 * radius), *moments


@cache
def tent_moments():
    e0, e1, d0, d1 = geometry()[0]
    radii = tuple(map(Q, (2, 4, 8, 12, 16, 24, 36)))
    integrals = tuple((radius**2, logarithmic_integral(radius)) for radius in radii)
    return tuple(
        tuple(sqrt_upper(min((squared * l2 + slope) * mass[j] for squared, mass in integrals))
              for j in range(3))
        for l2, slope in ((e0, e1), (d0, d1))
    )


@cache
def tent_triple_main(left, right):
    return continuous_principals(LOG_Y, WIDTH, short_primes(left, right))[1]


@cache
def tent_long_replacement(left, right, ramp):
    start = LOG_Y - ramp
    midpoint_mass = tent_constants(WIDTH)[1]
    maximum, derivative, variation, second = geometry()[1]
    exponential = exp_hi(-start / 2)
    epsilon = start * exponential / 25
    kappa = Q("0.047") * exponential / start * (
        derivative + (1 + 1 / start) * maximum + second +
        (3 + 2 / start) * variation + (2 + 3 / start + 2 / start**2) * midpoint_mass
    )
    long_mass = log_interval((UPPER - left - start) / start)[1] + 6 * epsilon
    return round_up(UPPER * short_data(left, right)[0] / (4 * tent_constants(WIDTH)[0]) * (
        2 * epsilon * midpoint_mass / start + epsilon**2 * maximum
        + kappa * (2 * long_mass + epsilon) + ramp * midpoint_mass / start**2
    ))


@cache
def tent_pair_main(ramp):
    integral = tent_constants(WIDTH)[0]
    lower = Q("16.9")
    upper = 10 * UPPER / 19 + ramp / 2
    minimum_product = 2 * lower
    ratio = log_interval(Q(10, 9))[1]
    smoothing = 2 * ramp / (1 - (Q(1, 19) + ramp / minimum_product)**2)
    angular = Q(0)
    for _, weight, offset, _ in radial_cells(WIDTH):
        first = UPPER / minimum_product
        second = UPPER / minimum_product**2
        if offset is not None and LOWER + offset > 0:
            first = min(first, LOWER / (LOWER + offset))
            second = min(second, LOWER / (LOWER + offset)**2)
        angular += weight * (ratio * first + smoothing * second)
    column = UPPER * exp_hi(-LOWER / 2) * upper**2 * exp_hi(1) / (25 * lower**2)
    endpoint = upper**2 / 25 * (2 + (upper - lower) / 2)
    return round_up((angular + column * (4 * exp_hi(upper / 2) + endpoint)) / integral)


def tent_pair_upper(head, ramp):
    integral = tent_constants(WIDTH)[0]
    k, derivatives = tent_moments()
    radius = UPPER / 19 + ramp / 2 + max(d / m for d, m in zip(derivatives, k, strict=True)) / 19
    h0, h1, h2 = ratio_fourier_moments(radius, ramp)
    k0, k1, k2 = k
    c, d = Q("1.24"), Q("0.59")
    computed = long_column_bounds(Q(17), Q("22.65"), Q("0.1"), Q("0.4"))
    assert computed[0] < c and computed[1] < d
    conductors = switched_conductors(SCREEN, head)
    principal = tent_pair_main(ramp) * conductors[()]
    error = Q(0)
    for factors, mass in conductors.items():
        if not factors:
            continue
        a_f = c + d * round_up(log_interval(prod(factors))[1])
        cost = (a_f**2 * k0 * h0 + 2 * a_f * d * (k1 * h0 + k0 * h1) +
                d**2 * (k2 * h0 + 2 * k1 * h1 + k0 * h2))
        error += round_up(mass * cost)
    error *= round_up(LOWER * exp_interval(-LOWER / 2)[1] / (2 * integral))
    delta = Q(1, 1000)
    tail = UPPER * (delta**2 + delta * exp_interval(-LOWER)[1]) / (2 * integral * WIDTH * (1 - delta)**2)
    return (principal + error + tail) / VOLUME


def verify():
    assert exp_lo(LOWER - 2 * WIDTH) > 599
    constants = mixed_tent_constants(AMOUNT)
    integral = constants[0]
    tent_integral = tent_constants(WIDTH)[1]
    ordinary = ordinary_weight(LOG_Y, *constants)
    k, d = tent_moments()
    print("Tent Mellin and derivative moments:", *(f"{float(x):.7f}" for x in (*k, *d)), flush=True)
    mixed_moments = tuple(p + AMOUNT * t for p, t in zip(switch_mellin_moments(), k, strict=True))
    configurations = (
        (109, 3, Q("0.025"), (149, 1_200_000)),
        (79, 3, Q("0.025"), (109, 600_000)),
        (59, 3, Q("0.025"), None),
        (59, 2, Q("0.075"), (79, 600_000)),
        (59, 1, Q("0.075"), (59, 120_000)),
    )
    triple = deletion = Q(0)
    for (left, right), (cap, head, ramp, trial) in zip(pairwise(WINDOWS), configurations, strict=True):
        main = ((sharp_main(left, right) + long_replacement(left, right, ramp)) * WEIGHT_INTEGRAL
                + AMOUNT * tent_integral * (tent_triple_main(left, right) + tent_long_replacement(left, right, ramp))) / integral
        weights = switched_conductors(screen_to(cap), head)
        conductor_data = (weights.pop(()), weights)
        best = directed_bound(left, right, cap, ramp, conductor_data, True,
                              main_bound=main, integral=integral, moments=mixed_moments)
        if trial is not None:
            cap_trial, level = trial
            support = stop_support(left, right, cap_trial, ramp, level, Q("0.2"))
            bound = directed_bound(left, right, cap_trial, ramp, grouped_conductors(support), True,
                                   main_bound=main, integral=integral, moments=mixed_moments)
            best = min(best, bound)
        triple += best[0]
        deletion += best[1]
        print(f"({float(left):g}, {float(right):g}] main={float(best[2]):.8f}, "
              f"spectral={float(best[3]):.8f}, total={float(best[0]):.8f}", flush=True)
    assert deletion < Q(1, 2)
    best_bad = min(tent_pair_upper(head, ramp) for head in (1, 2, 3)
                   for ramp in map(Q, ("0.03", "0.08", "0.16", "0.25")))
    bad = (polynomial_bad_pair_bound(SCREEN, 3, 59) * WEIGHT_INTEGRAL
           + AMOUNT * tent_integral * best_bad) / integral
    print(f"Ordinary {float(ordinary):.10f}, mixed triple {float(triple):.10f}, "
          f"mixed bad pair {float(bad):.10f}, mixed margin {float(ordinary - triple - bad):.10f}",
          flush=True)


if __name__ == "__main__":
    verify()
