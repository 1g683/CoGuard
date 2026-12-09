import argparse
import json
import math
from pathlib import Path


def summarize(data):
    n = data['detection_calls']
    k = data['recovery_calls']
    if isinstance(n, bool) or isinstance(k, bool) or int(n) != n or int(k) != k:
        raise ValueError('Frame/call counts must be integers')
    n, k = int(n), int(k)
    if n <= 0 or not 0 <= k <= n:
        raise ValueError('Require detection_calls > 0 and 0 <= recovery_calls <= detection_calls')
    d, r = float(data['detection_seconds']), float(data['recovery_seconds'])
    if not all(math.isfinite(v) and v >= 0 for v in (d, r)):
        raise ValueError('Stage times must be finite and nonnegative')
    if k == 0 and r != 0:
        raise ValueError('Nonzero recovery time with zero recovery calls')
    return dict(frames=n, recovery_calls=k, trigger_rate=k/n,
                detection_ms_per_frame=1000*d/n,
                recovery_ms_per_trigger=1000*r/k if k else None,
                recovery_ms_amortized=1000*r/n,
                total_seconds=d+r, total_ms_per_frame=1000*(d+r)/n,
                equivalent_serial_fps=n/(d+r) if d+r > 0 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', required=True, help='Own-method timing_summary.json')
    parser.add_argument('--cbm_summary', help='Optional Welsch-CBM summary.json')
    parser.add_argument('--output', help='Optional destination JSON')
    args = parser.parse_args()
    data = json.loads(Path(args.timing).read_text(encoding='utf-8-sig'))
    result = summarize(data)
    print('[Own method: recorded receiver processing stages]')
    print('Detection: {:.3f} ms/frame'.format(result['detection_ms_per_frame']))
    if result['recovery_calls']:
        print('Recovery: {:.3f} ms/trigger | {}/{} frames triggered'.format(
            result['recovery_ms_per_trigger'], result['recovery_calls'], result['frames']))
    else:
        print('Recovery: no triggers')
    print('Recovery amortized: {:.3f} ms/frame'.format(result['recovery_ms_amortized']))
    print('Own detect + recover: {:.3f} ms/frame | {:.4f} s total | {} frames'.format(
        result['total_ms_per_frame'], result['total_seconds'], result['frames']))
    if args.cbm_summary:
        cbm = json.loads(Path(args.cbm_summary).read_text(encoding='utf-8-sig'))
        if int(cbm['frames']) != result['frames']:
            raise ValueError('Different frame counts: use the same evaluation cohort')
        stages = cbm['stage_seconds']
        seconds = sum(float(stages[key]) for key in ('cbm_matching_welsch', 'late_fusion'))
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid CBM stage times')
        result['cbm_receiver_ms_per_frame'] = 1000*seconds/result['frames']
        print('CBM Welsch receiver: {:.3f} ms/frame'.format(result['cbm_receiver_ms_per_frame']))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
