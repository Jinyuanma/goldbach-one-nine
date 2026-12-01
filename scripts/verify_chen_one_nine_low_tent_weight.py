"""Verify the ordinary sieve and continuous switch costs for a tent Mellin weight."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from math import isqrt, prod

from verify_chen_one_nine_deeper_screen import sieve_moments
from verify_chen_one_nine_low_poly_weight import (
    LOG_Y, LOWER, SCREEN, TERMS, UPPER, WEIGHT_INTEGRAL, outer_bins,
)
from verify_chen_one_nine_low_range import (
    density, exp_interval, log_interval, outer_primes, sum_ordinary_charge, upper_integer,
)

WIDTH = Q(11, 4)
NEW_CUTOFF = Q("15.1")
GRID = 10**14
SECONDARY = Q("0.00001")


def down(value):
    return Q(value * GRID // 1, GRID)


def up(value):
    return Q(upper_integer(value, GRID), GRID)


def exp_lo(value):
    return down(exp_interval(Q(value))[0])


def exp_hi(value):
    return up(exp_interval(Q(value))[1])


@cache
def tent_constants(width=WIDTH):
    integral_lo = down(4 * (1 - exp_hi(-width / 2))**2 / width)
    integral_hi = up(4 * (1 - exp_lo(-width / 2))**2 / width)
    gamma_lo = sum(Q(1, n) for n in range(1, 129)) - log_interval(128)[1] - Q(1, 256)
    assert gamma_lo > Q("0.5772")
    parity = []
    for kappa in (0, 1):
        c = Q(1 + 2 * kappa, 4)
        extra = Q(0)
        for n in range(128):
            rate = 2 * width * (c + n)
            numerator = 1 - exp_lo(-rate) if rate <= 45 else Q(1)
            extra += up(numerator / (2 * width * (c + n)**2))
        extra += 1 / (2 * width * (127 + c))
        pi = Q("3.1416") if kappa else Q("3.14159")
        parity.append(-gamma_lo - 3 * log_interval(2)[0] + Q(2 * kappa - 1, 2) * pi + extra)
    average = up(sum(parity) / 2 - log_interval(Q("3.14159"))[0] + SECONDARY)
    support = exp_hi(width)
    assert support < 61
    euler = Q(0)
    for n in range(2, support // 1 + 1):
        lo, hi = log_interval(n)
        inverse_sqrt = Q(isqrt(GRID**2 // n) + 1, GRID)
        euler += up(2 * inverse_sqrt * hi * (1 - lo / width))
    unmarked = up(max(parity) - log_interval(Q("3.14159"))[0] + euler + SECONDARY)
    pole = up(8 * (exp_hi(width / 2) + exp_hi(-width / 2) - 2) / width)
    peak = up(2 * exp_hi(width - 1) / width)
    assert width >= 2 and average + log_interval(61)[0] > 0 and unmarked > 0
    trivial = 4 * (exp_hi(width / 2) - 1)**2 / width
    remainder = 2 * trivial + (len(SCREEN) + 2) * UPPER * peak
    assert exp_hi(-2 * (LOWER - 2 * width)) < Q(1, 2)
    assert remainder * exp_interval(-LOWER / 2)[1] < SECONDARY
    return integral_lo, integral_hi, average, unmarked, pole, peak


def ordinary_weight(log_y, integral, marked_log, marked_constant, base_log, base_constant, pole, peak):
    scale = Q(upper_integer(exp_interval(-LOWER / 2)[1] / integral, 10**19), 10**19)
    assert marked_log > 0 and marked_log * log_interval(61)[0] + marked_constant > 0
    assert base_log > 0 and base_constant > 0 and scale * pole < 1
    volume = prod(map(density, SCREEN))
    cap_lo, cap_hi = exp_interval(log_y)
    assert cap_lo // 1 == cap_hi // 1 < 3_943_200
    primes = tuple(p for p in outer_primes() if 59 < p <= cap_lo)
    lower = []
    upper = []
    for head in range(min(10, len(SCREEN)) + 1):
        for used in range(head, len(SCREEN) + 1):
            if sum(Q(1, p - 1) for p in SCREEN[head:used]) >= 1:
                break
            for degree in (2, 4):
                p0, m0, m1 = sieve_moments(SCREEN, head, used, degree)
                upper.append((p0 * (1 + scale * pole), scale * (marked_log * m1 + marked_constant * m0),
                              scale * marked_log * m0))
            if used == len(SCREEN):
                for degree in (3, 5):
                    p0, m0, m1 = sieve_moments(SCREEN, head, used, degree)
                    lower.append(p0 * (1 - scale * pole) - scale * (base_log * m1 + base_constant * m0))
    first = sum_ordinary_charge(upper, outer_bins(primes, log_y)) / 2
    direct = UPPER / (2 * volume)
    small = [(log_interval(q)[1], 1, Q(1, q * (q - 1))) for q in primes if q <= 16_384]
    squares = sum_ordinary_charge(
        [(main, constant, 2 * slope) for main, constant, slope in upper] + [(direct, Q(0), Q(0))],
        small,
    )
    reciprocal_grid = 10**17
    squares += direct * Q(sum((reciprocal_grid + q * q - 1) // (q * q)
                              for q in primes if q > 16_384), reciprocal_grid)
    squares = squares / 2 + direct / (cap_lo - 1)
    assert UPPER * exp_hi(-LOWER / 6) < log_interval(2)[0]
    # The two square-root allowances are prime powers and direct square sampling.
    endpoints = (UPPER * peak / (integral * volume) *
                 (4 * exp_interval(-LOWER / 2)[1] +
                  (1 + UPPER / log_interval(2)[0]) * exp_interval(-LOWER)[1]))
    return max(lower) - first - squares - endpoints


def ordinary_tent(log_y):
    integral, _, average, unmarked, pole, peak = tent_constants()
    return ordinary_weight(log_y, integral, Q(1), average, Q(1), unmarked, pole, peak)


@cache
def mixed_tent_constants(amount, *, use_cancellation=True):
    width, alpha = Q(2), Q(3, 2)
    integral, _, average, unmarked, pole, peak = tent_constants(width)
    assert exp_hi(2 * width) < 61
    beta = Q(2, 3)
    tail = Q(4, 9)
    for j in range(1, TERMS + 1):
        beta *= Q(j) / (j + Q(3, 2))
        tail -= beta / j
    polynomial = (1 + Q(15, 4) * tail) / 3
    old_arch = log_interval(Q(100, 314))[1] / 2 - Q(1, 8)
    old_euler = (2 * log_interval(60)[1] + 2) / 59**2 + log_interval(59)[1] / (58 * (59**2 - 1))
    assert old_arch + old_euler + Q("0.000015") < -Q("0.69")

    exponential_tail = (1 - exp_lo(-alpha * width))**2 / (alpha * width)
    value_at_zero = 1 - 2 * exponential_tail
    assert value_at_zero > Q(1, 3)
    gamma_hi = sum(Q(1, n) for n in range(1, 129)) - log_interval(128)[0]
    arch_loss = gamma_hi + 3 * log_interval(2)[1] + log_interval(Q("3.1416"))[1]
    conductor_loss = log_interval(61)[1] / 60
    prime_sum = (2 * log_interval(62)[1] + 2) / 61**2 + log_interval(61)[1] / (60 * (61**2 - 1))
    pole_loss = pole * (exp_hi(-1) + exp_hi(1) / 4 - 1) / 60
    cancellation_intercept = Q("3.92")
    assert arch_loss + conductor_loss + (2 * exponential_tail * prime_sum + pole_loss) / value_at_zero < cancellation_intercept
    assert log_interval(61)[0] > cancellation_intercept

    cancellation = Q(0)
    if use_cancellation:
        cancellation = amount * value_at_zero / (1 + amount * (width * alpha**2 + 4 / width))
    return (
        WEIGHT_INTEGRAL + amount * integral,
        polynomial + amount - cancellation,
        -Q("1.38") * polynomial + amount * average + cancellation_intercept * cancellation,
        polynomial + amount,
        Q("4.002") * polynomial + amount * unmarked,
        3 * polynomial + amount * pole,
        Q(3, 8) + amount * peak,
    )


def radial_antiderivative(value):
    return (Q(2), 2 * (value + 2), 2 * (value**2 + 4 * value + 8))


@cache
def radial_cells(width):
    """Enclose the radial mass and log(m/N) in u = log(N/p)."""
    step = Q(1, 40)
    assert width % step == 0
    cells = []
    for j in range(int(2 * width / step)):
        left = j * step
        right = left + step
        if left < width:
            coefficients = (Q(0), 1 / width, -1 / (width * UPPER))
        else:
            coefficients = (Q(2), -1 / width - 2 / UPPER, 1 / (width * UPPER))
        at_left = sum(x * y for x, y in zip(coefficients, radial_antiderivative(left), strict=True))
        at_right = sum(x * y for x, y in zip(coefficients, radial_antiderivative(right), strict=True))
        left_bounds = sorted(at_left * end for end in (exp_lo(-left / 2), exp_hi(-left / 2)))
        right_bounds = sorted(at_right * end for end in (exp_lo(-right / 2), exp_hi(-right / 2)))
        mass_lo = down(left_bounds[0] - right_bounds[1])
        mass_hi = up(left_bounds[1] - right_bounds[0])
        assert mass_lo > 0
        log_lo = down(log_interval(1 - exp_hi(-left))[0]) if left else None
        log_hi = up(log_interval(1 - exp_lo(-right))[1])
        cells.append((mass_lo, mass_hi, log_lo, log_hi))
    return tuple(cells)


def harmonic_bins(log_y, primes=None):
    mass = defaultdict(lambda: [0, 0])
    cap = exp_hi(UPPER - 2 * log_y)
    for q in outer_primes() if primes is None else primes:
        if q <= 59:
            continue
        if q > cap:
            break
        width = max(1, (1 << (q.bit_length() - 1)) // 16)
        left = q - q % width
        lo, hi = mass[left, left + width - 1]
        mass[left, left + width - 1] = (lo + GRID // q, hi + (GRID + q - 1) // q)
    return tuple(
        (down(log_interval(left)[0]), up(log_interval(right)[1]), Q(lo, GRID), Q(hi, GRID))
        for (left, right), (lo, hi) in mass.items()
    )


def long_kernel(total, log_y, upper):
    if total <= 2 * log_y:
        return Q(0)
    ratio = (total - 2 * log_y) / log_y
    assert 0 < ratio < 1
    degree = 15 if upper else 14
    value = Q(0)
    for k in range(degree, 0, -1):
        value = ratio * (value + Q((-1)**(k + 1), k))
    return (up if upper else down)(2 * value / total)


def continuous_principals(log_y, width=WIDTH, primes=None):
    assert 3 * log_y > UPPER
    integral_lo, integral_hi, *_ = tent_constants(width)
    bins = harmonic_bins(log_y, primes)
    triple_lo = triple_hi = bad_lo = bad_hi = Q(0)
    lo_ratio, hi_ratio = log_interval(Q(10, 9))
    for mass_lo, mass_hi, offset_lo, offset_hi in radial_cells(width):
        high = sum(weight * long_kernel(UPPER + offset_hi - log_q, log_y, True)
                   for log_q, _, _, weight in bins)
        triple_hi += up(mass_hi * high)
        if offset_lo is not None:
            low = sum(weight * long_kernel(LOWER + offset_lo - log_q, log_y, False)
                      for _, log_q, weight, _ in bins)
            triple_lo += down(mass_lo * low)
            bad_lo += down(mass_lo * lo_ratio * UPPER / (UPPER + offset_hi))
            bad_hi += up(mass_hi * hi_ratio * LOWER / (LOWER + offset_lo))
        else:
            bad_hi += up(mass_hi * hi_ratio * LOWER / (LOWER - log_interval(1000)[1]))
    return (LOWER * triple_lo / (4 * integral_hi), UPPER * triple_hi / (4 * integral_lo),
            bad_lo / integral_hi, bad_hi / integral_lo)


def verify():
    integral, _, average, unmarked, pole, peak = tent_constants()
    print(f"Tent integral {float(integral):.10f}, averaged archimedean term "
          f"{float(average):.10f}, unmarked term {float(unmarked):.10f}, "
          f"pole {float(pole):.10f}, peak {float(peak):.10f}", flush=True)
    for cut in (LOG_Y, NEW_CUTOFF):
        ordinary = ordinary_tent(cut)
        print(f"log y = {float(cut):.2f}, ordinary lower = {float(ordinary):.10f}", flush=True)
        if cut == LOG_Y:
            assert ordinary > Q("0.27213")
        if cut == NEW_CUTOFF:
            assert ordinary > Q("0.21901")
            brackets = continuous_principals(cut)
            assert brackets[1] < Q("0.171321") and brackets[3] < Q("0.100758")
            print("Continuous triple and bad-pair brackets:", *(f"{float(v):.10f}" for v in brackets), flush=True)
    tent_radial = continuous_principals(LOG_Y, Q(2))
    _, tent_integral_hi, *_ = tent_constants(Q(2))
    # These are the outward-rounded polynomial principal bounds in the prior certificate.
    poly_principal = Q("0.224568") + Q("0.105023")
    for amount in (Q(1, 10), Q(1, 5)):
        constants = mixed_tent_constants(amount)
        ordinary = ordinary_weight(LOG_Y, *constants)
        plain = ordinary_weight(LOG_Y, *mixed_tent_constants(amount, use_cancellation=False))
        assert ordinary > plain
        if amount == Q(1, 5):
            assert ordinary > Q("0.26970")
        main = (WEIGHT_INTEGRAL * poly_principal + amount * tent_integral_hi *
                (tent_radial[1] + tent_radial[3])) / constants[0]
        print(f"Polynomial plus {amount} times the width-2 tent, ordinary lower = "
              f"{float(ordinary):.10f}, before the cancellation = {float(plain):.10f}, coefficient = "
              f"{float(constants[1] / constants[0]):.10f}, continuous principal upper = "
              f"{float(main):.10f}, density ratio = {float(ordinary / main):.10f}", flush=True)


if __name__ == "__main__":
    verify()
