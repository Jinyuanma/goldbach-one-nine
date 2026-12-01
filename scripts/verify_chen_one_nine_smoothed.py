"""Verify the overlapping finite intervals and the upper ray after product smoothing."""

from fractions import Fraction as Q
import json

from verify_chen_one_nine_triangular import WEIGHTS, truncated, verify

FINITE_WEIGHTS = WEIGHTS.with_name('chen_one_nine_finite_bridge.json')
SMOOTHING = Q(1, 10**6)


if __name__ == '__main__':
    options = dict(fold_ordinary=True, fold_switch=True, smaller_first=True)
    ray = json.loads(WEIGHTS.read_text())
    ray.update(lower_log_n=13350, level='0.4983967', switch_level='0.4977138',
               switch_log_width='0.000036', residual_floor='0.000025')
    finite_data = json.loads(FINITE_WEIGHTS.read_text())
    lower_parameters = finite_data.pop('lower_bridge')
    upper_parameters = finite_data.pop('upper_bridge')
    extension_parameters = finite_data.pop('extension_parameters', {})
    early_parameters = finite_data.pop('early_extension')
    initial_parameters = finite_data.pop('initial_extension')
    extension_lower_log = lower_parameters.pop('extension_lower_log_n')
    first = {**finite_data, **lower_parameters}
    extension = {**first, **extension_parameters,
                 'lower_log_n': extension_lower_log, 'upper_log_n': first['lower_log_n']}
    early = {**extension, **early_parameters, 'upper_log_n': extension_lower_log}
    initial = {**early, **initial_parameters, 'upper_log_n': early['lower_log_n']}
    intervals = (initial, early, extension, first, finite_data, {**finite_data, **upper_parameters})
    assert all(Q(entry['residual_floor']) >= Q('0.00001') for entry in (*intervals, ray))
    for current, following in zip(intervals, (*intervals[1:], ray), strict=True):
        assert current['lower_log_n'] <= following['lower_log_n'] <= current['upper_log_n']
    for interval in intervals:
        upper_log = interval['upper_log_n']
        print(f"Finite interval [{interval['lower_log_n']:,}, {upper_log:,}]", flush=True)
        verify(interval, upper_log=upper_log, **options,
               product_smoothing=Q(interval.get('product_smoothing', SMOOTHING)),
               product_slice=Q(interval.get('product_slice', truncated.PRODUCT_SLICE)),
               radial_pieces=interval.get('radial_pieces', 32))
    print('Upper ray', flush=True)
    verify(ray, product_smoothing=SMOOTHING, **options)
