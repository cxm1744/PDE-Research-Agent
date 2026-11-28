"""Import a completed run or locate the latest cumulative research report."""

import argparse
from pathlib import Path

from services.research_history import _read, append_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir",type=Path,required=True)
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--add-run",type=Path)
    actions.add_argument("--show",action="store_true")
    parser.add_argument("--study-parent")
    parser.add_argument("--study-note",default="")
    parser.add_argument("--follow-recommendation",action="store_true")
    args=parser.parse_args()
    try:
        if args.show:
            if args.study_parent or args.study_note or args.follow_recommendation:
                raise ValueError("--show 不能组合续算参数。")
            path=args.study_dir.resolve()
            print(path/_read(path/"study.json")["latest_report"])
        else:
            print(append_run(args.study_dir,args.add_run,parent=args.study_parent,
                             follow=args.follow_recommendation,note=args.study_note))
        return 0
    except (ValueError,OSError,KeyError,RuntimeError,ImportError) as error:
        print(f"研究档案未更新：{error}")
        return 2


if __name__=="__main__":
    raise SystemExit(main())
