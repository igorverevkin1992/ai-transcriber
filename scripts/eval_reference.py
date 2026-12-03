"""Сверка ИИ-стенограммы с эталоном.

    python scripts/eval_reference.py ai.docx эталон.docx [--json] [--fps 25]
    python scripts/eval_reference.py --dir папка_с_парами   # name.docx + name_эталон.docx
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.eval_reference import compare, compare_dir, format_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ai", nargs="?")
    ap.add_argument("ref", nargs="?")
    ap.add_argument("--dir")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.dir:
        results = compare_dir(args.dir, args.fps)
        if not results:
            print("Пары «имя.docx» + «имя_эталон.docx» не найдены", file=sys.stderr)
            return 1
    elif args.ai and args.ref:
        results = [(Path(args.ai).stem, compare(args.ai, args.ref, args.fps))]
    else:
        ap.print_help()
        return 2

    if args.json:
        print(json.dumps(dict(results), ensure_ascii=False, indent=2))
    else:
        print("\n\n".join(format_report(m, name) for name, m in results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
