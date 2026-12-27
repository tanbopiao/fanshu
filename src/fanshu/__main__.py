"""Command-line interface for fanshu."""
import argparse
import json
import sys

from fanshu import core


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fanshu", description="范数: 向量度量工具：L1/L2/Linf/Lp 范数、余弦相似度、min-max 与 z-score 归一化，纯标准库实现。")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("norm", help="compute norms of numbers")
    p.add_argument("values", nargs="+", type=float)
    p.set_defaults(func=cmd_fanshu_norm)

    p = sub.add_parser("cosine", help="cosine similarity of two comma vectors")
    p.add_argument("a"); p.add_argument("b")
    p.set_defaults(func=cmd_fanshu_cosine)
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except Exception as exc:  # noqa: BLE001
        print("error: %s" % exc, file=sys.stderr)
        return 1


def cmd_fanshu_norm(args):
    print(json.dumps({"l1": core.l1(args.values), "l2": core.l2(args.values),
                      "linf": core.linf(args.values)}))


def cmd_fanshu_cosine(args):
    a = [float(x) for x in args.a.split(",")]
    b = [float(x) for x in args.b.split(",")]
    print(json.dumps({"cosine": core.cosine(a, b)}))


if __name__ == "__main__":
    sys.exit(main())
