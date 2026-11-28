"""Independently audit day-v2 files and their physics before allowing training."""
import argparse
from pathlib import Path

from vehicle_task_rl.synthetic.day_audit import audit_day_dataset
from vehicle_task_rl.synthetic.day_settings import DayDataSettings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/synthetic_day_v2.yaml'))
    args = parser.parse_args()
    settings = DayDataSettings.load(args.config)
    report = audit_day_dataset(settings.output_root, settings)
    print('审核通过' if report.passed else '审核失败：' + '; '.join(report.issues), flush=True)
    return 0 if report.passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
