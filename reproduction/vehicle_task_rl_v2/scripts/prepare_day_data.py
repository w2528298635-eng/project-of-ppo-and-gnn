"""Run one bounded, auditable day-v2 synthesis phase."""
import argparse
from pathlib import Path

from vehicle_task_rl.synthetic.day_generation import prepare_day_data
from vehicle_task_rl.synthetic.day_settings import DayDataSettings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/synthetic_day_v2.yaml'))
    parser.add_argument('--phase', choices=('precheck', 'calibrate', 'generate'), required=True)
    parser.add_argument('--retry-precheck', action='store_true',
                        help='Archive a failed unchanged-input precheck before an explicitly authorized retry')
    args = parser.parse_args()
    print(prepare_day_data(DayDataSettings.load(args.config), phase=args.phase,
                           retry_precheck=args.retry_precheck), flush=True)


if __name__ == '__main__':
    main()
