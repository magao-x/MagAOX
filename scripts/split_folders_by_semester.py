#!/usr/bin/env python
import datetime

today = datetime.date.today()
for yr in range(2019, today.year):
    SEMESTER_ENDS[f"{yr}A"] = (yr, 6, 15)
    SEMESTER_ENDS[f"{yr}B"] = (yr, 12, 31)

ROLES = ['aoc', 'rtc', 'icc']
DATA_FOLDERS = ['rawimages', 'logs', 'telem']

def organize_role(role, root_dir, semesters_root, dry_run):
    for data_folder in DATA_FOLDERS:
        subfolder_root : pathlib.Path = root_dir / data_folder
        # e.g. /srv/nas/magaox_rawdata/aoc/telem
        children = subfolder_root.glob('*')
        for c in children:
            c.name.split('_')

def main(mixed_root, semesters_root, dry_run):
    mixed_root = pathlib.Path(mixed_root)
    for role in ROLES:
        if not (mixed_root / role).is_dir():
            raise RuntimeError(f"{mixed_root} not organized by {ROLES}")
    for role in ROLES:
        root_dir = mixed_root / role
        organize_role(role, root_dir, semesters_root, dry_run)
    return 0

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('MIXED_ROOT', nargs='+')
    parser.add_argument('SEMESTERS_ROOT', nargs='+')
    parser.add_argument('--apply-changes', action='store_true')
    args = parser.parse_args()
    dry_run = not args.apply_changes
    sys.exit(main(args.MIXED_ROOT, args.SEMESTERS_ROOT, dry_run))
