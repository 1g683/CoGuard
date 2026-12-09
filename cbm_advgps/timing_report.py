import argparse
import json
from pathlib import Path


def receiver_seconds(summary):
    stages = summary['stage_seconds']
    return sum(float(stages[key]) for key in ('cbm_matching_welsch', 'late_fusion'))


def print_timing(summary):
    count = int(summary['frames'])
    seconds = receiver_seconds(summary)
    average = seconds * 1000 / count if count else 0.
    fps = count / seconds if seconds else 0.
    print('[Defense Timing]')
    print('CBM Welsch receiver processing : {:10.4f} s total | {:9.3f} ms average | '
          '{:7.3f} FPS | {} calls'.format(seconds, average, fps, count))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', required=True)
    parser.add_argument('--own_timing', help='Optional own-method timing_summary.json')
    args = parser.parse_args()
    summary = json.loads(Path(args.summary).read_text())
    print_timing(summary)
    if args.own_timing:
        own = json.loads(Path(args.own_timing).read_text())
        if int(own['detection_calls']) != int(summary['frames']):
            raise ValueError('Different frame counts; compare identical frame cohorts')
        seconds = float(own['detection_seconds']) + float(own['recovery_seconds'])
        count = int(own['detection_calls'])
        print('Own detect+recover  : {:10.4f} s total | {:9.3f} ms average | '
              '{:7.3f} FPS | {} frames'.format(seconds, seconds*1000/count, count/seconds if seconds else 0., count))
