"""Check the numerical bounds in notes/chen_one_nine_full_range.md."""

from fractions import Fraction as Q
from functools import cache
from itertools import combinations
from math import isqrt, lcm, prod

from verify_chen_switching import log_bounds


LOWER_LOG_N = Q("42.83")
UPPER_LOG_N = Q(43)
SCREENED_PRIMES = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
CERTIFIED_PERIODS = (210, 330, 390, 462, 510, 546, 570, 714, 770, 858, 910, 1430)
BIN_PARTS = 16
WEIGHT_TERMS = 32
SWITCH_RAMP = Q(1, 100)
LOG_Z = Q(65, 16)
LOG_Y = Q(243, 16)
OUTER_PRIME_LIMIT = 3_943_200


@cache
def log_interval(value: int | Q) -> tuple[Q, Q]:
    value = Q(value)
    assert value > 0
    if value < 1:
        lower, upper = log_interval(1 / value)
        return -upper, -lower
    shift = value.numerator.bit_length() - value.denominator.bit_length()
    if value < 2**shift:
        shift -= 1
    lower_two, upper_two = log_bounds(Q(2))
    lower, upper = log_bounds(value / 2**shift)
    return lower + shift * lower_two, upper + shift * upper_two


@cache
def exp_interval(value: Q) -> tuple[Q, Q]:
    if value < 0:
        lower, upper = exp_interval(-value)
        return 1 / upper, 1 / lower
    argument = value / 128
    assert 0 <= argument < 1
    term = total = Q(1)
    for index in range(1, 34):
        term *= argument / index
        total += term
    return total**128, (total + 2 * term * argument / 34)**128


def sqrt_upper(value: Q) -> Q:
    scale = 10**7
    return Q(isqrt(value.numerator * scale**2 // value.denominator) + 1, scale)


def density(prime: int) -> Q:
    return 1 - Q(1, prime - 1)


def bonferroni_conductors(primes: tuple[int, ...]) -> dict[tuple[int, ...], Q]:
    densities = {prime: Q(1, prime - 1) for prime in primes}
    pairs = list(combinations(primes, 2))
    total = sum(densities.values())
    assert total < 1
    return {
        (): 1 - total + sum(densities[p] * densities[q] for p, q in pairs),
        **{(p,): density(p) * (1 - total + densities[p]) for p in primes},
        **{(p, q): density(p) * density(q) for p, q in pairs},
    }


@cache
def outer_primes() -> list[int]:
    z_lower, z_upper = exp_interval(LOG_Z)
    assert 53 < z_lower and z_upper < 59
    y_upper = OUTER_PRIME_LIMIT
    assert exp_interval(LOG_Y)[1] < y_upper
    is_prime = bytearray(b"\1") * (y_upper + 1)
    is_prime[:2] = b"\0\0"
    for prime in range(2, isqrt(y_upper) + 1):
        if is_prime[prime]:
            is_prime[prime**2::prime] = b"\0" * ((y_upper - prime**2) // prime + 1)
    return [prime for prime in range(59, y_upper + 1, 2) if is_prime[prime]]


@cache
def prime_bins() -> list[tuple[Q, int, Q]]:
    bins = {}
    scale = 10**12
    for prime in outer_primes():
        power_of_two = 2**(prime.bit_length() - 1)
        width = power_of_two // BIN_PARTS
        upper = prime + width - prime % width
        count, reciprocal, prime_sum = bins.get(upper, (0, 0, 0))
        bins[upper] = (count + 1, reciprocal + (scale + prime - 2) // (prime - 1),
                       prime_sum + prime)
    return [
        (min(log_interval(upper)[1] + Q(prime_sum - count * upper, count * upper), LOG_Y),
         count, Q(reciprocal, scale))
        for upper, (count, reciprocal, prime_sum) in bins.items()
    ]


def ordinary_upper_row(head: tuple[int, ...], tail: tuple[int, ...],
                       survival: Q, power: int) -> tuple[Q, Q, Q]:
    scale = Q("0.000000003005")
    assert 6 * exp_interval(-LOWER_LOG_N / 2)[1] < scale
    conductors = bonferroni_conductors(tail)
    mass = sum(conductors.values())
    log_moment = sum(weight * log_interval(prod(factors))[1]
                     for factors, weight in conductors.items())
    head_density = prod(map(density, head))
    head_average_log = sum(log_interval(p)[1] for p in head) / Q(2)
    multiplier = 2**len(head) * head_density / survival
    main = head_density / survival * conductors[()]
    pole = Q("0.61") * scale * multiplier * mass
    constant = scale * multiplier * max(
        0, Q(50, 193) * (log_moment + mass * head_average_log)
        - Q("0.28999") * mass,
    )
    slope = scale * multiplier * mass * Q(50 * power, 193)
    return main + pole, constant, slope


def ordinary_upper_rows(primes: tuple[int, ...], survival: Q,
                        power: int) -> list[tuple[Q, Q, Q]]:
    rows = []
    for head_size in range(len(primes) + 1):
        for used_size in range(head_size, len(primes) + 1):
            tail = primes[head_size:used_size]
            if sum(Q(1, p - 1) for p in tail) < 1:
                rows.append(ordinary_upper_row(primes[:head_size], tail, survival, power))
    return rows


def upper_integer(value: Q, scale: int) -> int:
    return (value.numerator * scale + value.denominator - 1) // value.denominator


def sum_ordinary_charge(rows: list[tuple[Q, Q, Q]], bins: list[tuple[Q, int, Q]]) -> Q:
    row_scale = 10**18
    bin_scale = 10**15
    integer_rows = [
        tuple(upper_integer(value, row_scale) for value in row) for row in rows
    ]
    total = 0
    for log_upper, count, reciprocal in bins:
        log_units = upper_integer(log_upper, bin_scale)
        reciprocal_units = upper_integer(reciprocal, bin_scale)
        total += min(
            main * reciprocal_units + (constant * bin_scale + slope * log_units) * count
            for main, constant, slope in integer_rows
        )
    return Q(total, row_scale * bin_scale)


def first_power_upper(primes: tuple[int, ...], survival: Q) -> Q:
    return sum_ordinary_charge(ordinary_upper_rows(primes, survival, 1), prime_bins())


@cache
def square_bins() -> tuple[list[tuple[Q, int, Q]], Q]:
    bins = []
    scale = 10**16
    tail = 0
    for prime in outer_primes():
        if prime <= 16_384:
            bins.append((log_interval(prime)[1], 1, Q(1, prime * (prime - 1))))
        else:
            tail += (scale + prime**2 - 1) // prime**2
    return bins, Q(tail, scale)


def lower_base(primes: tuple[int, ...]) -> Q:
    log_sum = sum(log_interval(p)[1] for p in primes)
    return 1 - Q("0.000000003005") * (
        2**len(primes) * (Q("0.00001") + Q(25, 193) * log_sum) + Q("0.61")
    )


def square_charge(primes: tuple[int, ...], survival: Q) -> Q:
    # q^2 terms for q <= y have coefficient 1/2. The others have coefficient 1.
    multiplier = UPPER_LOG_N / (2 * survival)
    bins, tail = square_bins()
    rows = ordinary_upper_rows(primes, survival, 2)
    rows.append((multiplier, Q(0), Q(0)))
    small = sum_ordinary_charge(rows, bins)
    y_lower = exp_interval(LOG_Y)[0]
    return (small + multiplier * tail) / 2 + multiplier / (y_lower - 1)


@cache
def long_column_bounds(left: Q, right: Q, ramp: Q, split: Q) -> tuple[Q, Q]:
    start = left - ramp
    mass = log_interval(right / left)[1] + ramp / (2 * start) + 1 / (2 * right)
    variation = (1 / left, 1 / right, 1 / left - 1 / right)
    decay = (2 / (ramp * start), 2 * (right + 1) / right**2, 2 / left**2)
    integral = mass * split
    logarithmic_tail = Q(0)
    for vi, di in zip(variation, decay, strict=True):
        if di <= vi * split:
            integral += di / split
            logarithmic_tail += di / split
        else:
            si = log_interval(di / (vi * split))[1]
            integral += vi * (1 + si)
            logarithmic_tail += vi * (1 + si + si**2 / 2)
    log_integral = integral * log_interval(1 + (split + 2) / 4)[1] + logarithmic_tail
    slope = (2 * mass + integral) / 2
    trivial_zeros = mass * exp_interval(-start / 2)[1] / (1 - exp_interval(-2 * start)[1])
    start_rho = 3 * start / 50 * exp_interval(-start / 4)[1]
    end_rho = 3 * (right + 1) / 50 * exp_interval(-(right + 1) / 4)[1]
    squares = (log_interval((right + 1) / start)[1] + start_rho + end_rho) / 2
    constant = (
        Q("0.2") * slope + mass * log_interval(Q(3, 2))[1] + log_integral / 2
        + trivial_zeros + squares + Q("0.22")
    )
    return constant, slope


def switched_conductors(primes: tuple[int, ...], head_size: int) -> dict[tuple[int, ...], Q]:
    head = primes[:head_size]
    head_density = prod(map(density, head))
    tail = bonferroni_conductors(primes[head_size:])
    return {
        first + second: head_density * weight
        for size in range(head_size + 1)
        for first in combinations(head, size)
        for second, weight in tail.items()
    }


@cache
def sharp_triple_principal(upper_log: Q = UPPER_LOG_N, log_y: Q = LOG_Y,
                           short_primes: tuple[int, ...] | None = None, *,
                           weight_coefficients: tuple[tuple[int, Q], ...] | None = None,
                           integral_weight: Q = Q(1, 6), lower_bound: bool = False) -> Q:
    """Enclose the sharp continuous long columns from the selected direction."""
    points_per_unit = 256
    rounding = 10**24
    max_short_log = upper_log - 2 * log_y
    prime_limit = exp_interval(max_short_log)[0 if lower_bound else 1]
    reciprocal_by_edge = {}
    for prime in outer_primes() if short_primes is None else short_primes:
        if prime > prime_limit:
            break
        width = 2**(prime.bit_length() - 1) // 128 or 1
        lower = prime - prime % width
        edge = lower + width - 1 if lower_bound else lower
        reciprocal = rounding // prime if lower_bound else (rounding + prime - 1) // prime
        reciprocal_by_edge[edge] = reciprocal_by_edge.get(edge, 0) + reciprocal

    if weight_coefficients is None:
        default_weight = {2: Q(1), 3: Q(-1), 4: Q(0), 5: Q(0), 6: Q(0), 7: Q(0)}
        for j in range(1, 5):
            default_weight[j + 2] -= 1 / (UPPER_LOG_N * j)
            default_weight[j + 3] += 1 / (UPPER_LOG_N * j)
        weight_coefficients = tuple(default_weight.items())
    kernel_coefficients = [Q(0)]
    for n in range(1, 10):
        kernel_coefficients.append(Q((-1)**(n - 1), n) - kernel_coefficients[-1] / 2)

    exp_step_lower, exp_step_upper = exp_interval(Q(-1, points_per_unit))
    step_lower = exp_step_lower * rounding // 1
    step_upper = upper_integer(exp_step_upper, rounding)
    exp_values = [(rounding, rounding)]
    for _ in range(upper_integer(max_short_log, points_per_unit)):
        lower, upper = exp_values[-1]
        exp_values.append((lower * step_lower // rounding,
                           (upper * step_upper + rounding - 1) // rounding))

    @cache
    def long_integral(width_units: int) -> Q:
        if width_units <= 0:
            return Q(0)
        d = Q(width_units, points_per_unit)
        assert 0 < d / log_y < 1
        exp_lower, exp_upper = (Q(x, rounding) for x in exp_values[width_units])
        result = Q(0)
        for k, coefficient in weight_coefficients:
            lo = (1 - exp_upper**k) / k
            hi = (1 - exp_lower**k) / k
            for n in range(1, 9 if lower_bound else 10):
                lo, hi = (d**n - n * hi) / k, (d**n - n * lo) / k
                factor = coefficient * kernel_coefficients[n] / log_y**n
                result += factor * (hi if (factor > 0) != lower_bound else lo)
        return upper_log * max(Q(0), result) / (4 * log_y * integral_weight)

    total = Q(0)
    for edge, reciprocal in reciprocal_by_edge.items():
        log_lower, log_upper = log_interval(edge)
        if lower_bound:
            width_units = (max_short_log - log_upper) * points_per_unit // 1
        else:
            width_units = upper_integer(max_short_log - log_lower, points_per_unit)
        total += Q(reciprocal, rounding) * long_integral(width_units)
    return total


@cache
def short_column_bounds(left: Q, right: Q,
                        short_primes: tuple[int, ...] | None = None) -> tuple[Q, Q]:
    left_floor = exp_interval(left)[0] // 1
    right_floor = exp_interval(right)[1] // 1
    scale = 10**14
    reciprocal = 0
    spacing = Q(0)
    for prime in outer_primes() if short_primes is None else short_primes:
        if prime > right_floor:
            break
        if prime > left_floor:
            reciprocal += (scale + prime - 1) // prime
            spacing += 2 * (sqrt_upper(Q(right_floor, prime)) - 1)
    return sqrt_upper(Q(reciprocal, scale)), sqrt_upper(spacing)


def triple_upper(primes: tuple[int, ...], survival: Q, *, narrow: bool = False,
                 head_size: int = 0) -> Q:
    conductors = switched_conductors(primes, head_size)
    principal = Q("0.169081")
    windows = (
        (Q("1.60"), Q("0.80"), Q("0.94"), 60),
        (Q("1.21"), Q("0.55"), Q("0.60"), 229),
    )
    if narrow:
        principal = sharp_triple_principal() + Q("0.00109390") + Q("0.0536802") * SWITCH_RAMP
        right = UPPER_LOG_N - LOG_Y + Q("0.1")
        first_c, first_d = long_column_bounds(LOG_Y, right - LOG_Z, SWITCH_RAMP, Q("0.28"))
        second_c, second_d = long_column_bounds(LOG_Y, right - 9, SWITCH_RAMP, Q("0.54"))
        assert first_c < Q("2.105") and first_d < Q("0.867")
        assert second_c < Q("1.675") and second_d < Q("0.612")
        coefficient_scale = 10**7
        first_column = tuple(Q(upper_integer(x, coefficient_scale), coefficient_scale)
                             for x in (first_c, first_d))
        second_column = tuple(Q(upper_integer(x, coefficient_scale), coefficient_scale)
                              for x in (second_c, second_d))
        short_end = UPPER_LOG_N - 2 * LOG_Y
        windows = (
            (*first_column, *short_column_bounds(LOG_Z, Q(9))),
            (*second_column, *short_column_bounds(Q(9), short_end)),
        )
    main = principal * conductors[()] / survival
    scale = Q("0.00000003217")
    assert 6 * LOWER_LOG_N * exp_interval(-LOWER_LOG_N / 2)[1] / 4 < scale
    error = Q(0)
    for c, d, root_h, root_b in windows:
        for factors, weight in conductors.items():
            if not factors:
                continue
            log_conductor = log_interval(prod(factors))[1]
            t = prod(Q(2 * p - 3, p * (p - 2)) for p in factors)
            constant = c + d * log_conductor
            moment = Q("0.255") * constant**2 + Q("1.022") * d * constant + Q("1.15") * d**2
            error += weight / survival * (root_h + root_b * sqrt_upper(t)) * moment
    return main + scale * error


def bad_pair_upper(survival: Q, screen: tuple[int, ...]) -> Q:
    delta = Q(1, 1000)
    a, b = LOWER_LOG_N, UPPER_LOG_N
    log_m = a - log_interval(1000)[1]
    u, v = 9 * log_m / 19, log_m / 2
    assert u > 3 and v > 3
    largest_r_log = b / 2
    largest_q_log = 10 * b / 19
    split_log = 9 * a / 19
    low_moment_error = Q(48, 19) * largest_r_log**2 / 25
    high_moment_error = (2 + (largest_r_log - split_log) / 2) * largest_r_log**2 / 25
    weight_reduction = sum(
        (Q(6, (j + 2) * (j + 3)) - 6 * delta**(j + 2) / (j + 2)) / j
        for j in range(1, WEIGHT_TERMS + 1)
    ) / b
    main = log_bounds(Q(10, 9))[1] * (
        1 + 5 / (6 * a) + 19 / (18 * a * log_m) - weight_reduction
    )
    inner_scale = 6 * b * (
        Q(9, 14) * exp_interval(-5 * a / 19)[1] / u
        + 2 * (exp_interval(-a / 4)[1] - exp_interval(-5 * b / 19)[0]) / split_log
        + (low_moment_error / u + high_moment_error / split_log) * exp_interval(-a / 2)[1]
    )
    inner = inner_scale * largest_q_log**2 / (50 * v)
    outer = 6 * b * largest_r_log**2 / (50 * u) * (
        Q(2, 3) * exp_interval(-a / 4)[1] / v
        + (4 / a) * (exp_interval(5 * b / 19 - a / 2)[1] - exp_interval(-b / 4)[0])
    )
    tail = 3 * b * (delta**2 + delta * exp_interval(-a)[1])
    pi_lower = Q("3.14")
    progression_error = Q(0)
    for size in range(1, len(screen) + 1):
        for factors in combinations(screen, size):
            log_modulus = log_interval(prod(factors))[1]
            progression_error += max(
                (1 / (2 * pi_lower) + 3 / t) * log_modulus
                + t / (8 * pi_lower) + 1 / (4 * pi_lower) + 6 / t
                for t in (v, largest_q_log)
            )
    small_prime = 6 * b * sum(screen) * exp_interval(-2 * a)[1]
    return (
        (main + outer) * prod(map(density, screen))
        + inner + inner_scale * progression_error / 2 + tail + small_prime
    ) / survival


def ratio_fourier_moments(radius: Q, ramp: Q) -> tuple[Q, Q, Q]:
    """Moments for the shifted Mellin kernels after smoothing the ratio boundary."""
    inner = 1 / radius
    outer = 2 / ramp
    inner_log = log_interval(1 + 5 * inner / 19)[1]
    outer_log = log_interval(1 + 5 * outer / 19)[1]
    length = log_interval(outer / inner)[1]
    pi_lower = Q("3.14")
    return (
        (4 + 2 * length) / pi_lower,
        (2 * inner_log + 2 * inner_log * length + length**2 + 2 * (outer_log + 1))
        / pi_lower,
        (2 * inner_log**2 + 2 * inner_log**2 * length + 2 * inner_log * length**2
         + Q(2, 3) * length**3 + 2 * (outer_log**2 + 2 * outer_log + 2))
        / pi_lower,
    )


def switched_pair_upper(primes: tuple[int, ...], survival: Q, head_size: int,
                        a: Q = LOWER_LOG_N, b: Q = UPPER_LOG_N, screen_cap: int = 59,
                        *, ratio_ramp: Q = Q("0.01")) -> Q:
    left, right = Q(17), Q("22.65")
    ramp = Q("0.1")
    delta = Q(1, 1000)
    min_log = left - ramp
    assert Q(9, 19) * (a - log_interval(1000)[1]) > left
    assert b * Q(10, 19) < right
    assert ratio_ramp > 0
    max_log = 10 * b / 19 + ratio_ramp / 2
    min_product_log = 2 * min_log
    lost_weight_endpoint = exp_interval(min_product_log - a)[1]
    weight_reduction = sum(
        (Q(6, (j + 2) * (j + 3)) - 6 * lost_weight_endpoint**(j + 2) / (j + 2)) / j
        for j in range(1, 5)
    ) / b
    main = log_interval(Q(10, 9))[1] * (
        1 + 5 / (6 * a) + 19 / (18 * a * min_product_log) - weight_reduction
    )
    main += 2 * ratio_ramp / a / (1 - (Q(1, 19) + ratio_ramp / min_product_log)**2) * (
        1 + Q(5, 3) / a + 3 * b**2 / (min_product_log * a)**2 * Q(19, 18)
    )
    column_scale = 3 * b * exp_interval(-a / 2)[1] * max_log**2 / (50 * min_log**2)
    endpoint_error = max_log**2 / 25 * (2 + (max_log - min_log) / 2)
    main += column_scale * (4 * exp_interval(max_log / 2)[1] + endpoint_error)
    conductors = switched_conductors(primes, head_size)
    c, d = Q("1.24"), Q("0.59")
    column_c, column_d = long_column_bounds(left, right, ramp, Q("0.4"))
    assert column_c < c and column_d < d
    k0, k1, k2 = Q("0.255"), Q("0.511"), Q("1.15")
    derivative_ratio = Q(6, 5)
    kernel_correction = sum(1 / (b * j) for j in range(1, 5))
    assert Q(16, 15) * (1 + kernel_correction) / (1 - kernel_correction) < derivative_ratio
    radius = b / 19 + ratio_ramp / 2 + derivative_ratio / 19
    h0, h1, h2 = ratio_fourier_moments(radius, ratio_ramp)
    weighted_moment = Q(0)
    for factors, weight in conductors.items():
        if not factors:
            continue
        log_f = Q(upper_integer(log_interval(prod(factors))[1], 10**10), 10**10)
        a_f = c + d * log_f
        weighted_moment += weight * (
            a_f**2 * k0 * h0 + 2 * a_f * d * (k1 * h0 + k0 * h1)
            + d**2 * (k2 * h0 + 2 * k1 * h1 + k0 * h2)
        )
    cutoff_error = 3 * b * (delta**2 + delta * exp_interval(-a)[1])
    cutoff_error += 6 * b * screen_cap**2 * exp_interval(-2 * a)[1]
    return (
        main * conductors[()]
        + 2 * Q("0.00000003217") * weighted_moment
        + cutoff_error
    ) / survival


def finite_margin(primes: tuple[int, ...], head_size: int) -> tuple[Q, Q]:
    survival = prod(map(density, primes))
    before_pairs = (
        lower_base(primes) - first_power_upper(primes, survival) / 2
        - square_charge(primes, survival)
        - triple_upper(primes, survival, narrow=True, head_size=head_size)
        - Q("0.000000400000001")
    )
    return before_pairs, switched_pair_upper(primes, survival, head_size)


def main() -> None:
    sharp = sharp_triple_principal()
    assert sharp < Q("0.157306")
    print(f"Upper bound for the sharp triple main term: {float(sharp):.9f}")
    print("Divisor | 1+2 lower bound | Bad-pair upper bound | Margin")
    for period in CERTIFIED_PERIODS:
        primes = tuple(p for p in SCREENED_PRIMES if period % p)
        before_pairs, bad_pairs = finite_margin(primes, 2)
        margin = before_pairs - bad_pairs
        assert margin > Q("0.00019"), period
        print(f"{period:7} | {float(before_pairs):15.9f} | {float(bad_pairs):20.9f} | "
              f"{float(margin):.9f}")

    universal_base, universal_pair = finite_margin(SCREENED_PRIMES, 3)
    print(f"Bad-pair charge for arbitrary even N: {float(universal_pair):.9f}")
    print(f"Remaining margin for arbitrary even N: {float(universal_base - universal_pair):.9f}")

    assert exp_interval(LOWER_LOG_N)[1] < 4 * 10**18
    endpoint_lower, endpoint_upper = exp_interval(UPPER_LOG_N)
    endpoint = endpoint_lower // 1
    assert endpoint_upper // 1 == endpoint

    count = sum(
        (-1)**(size + 1) * (endpoint // modulus - (4 * 10**18) // modulus)
        for size in range(1, len(CERTIFIED_PERIODS) + 1)
        for periods in combinations(CERTIFIED_PERIODS, size)
        for modulus in (lcm(*periods),)
    )
    print(f"Covered even integers above 4e18 through exp(43): {count:,}")


if __name__ == "__main__":
    main()
