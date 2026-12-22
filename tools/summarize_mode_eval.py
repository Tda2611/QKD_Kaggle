"""python tools/summarize_mode_eval.py <log> [<log> ...] [--out summary.json]
Parses `MODE_EVAL task t: {...}` lines and prints one table per task (head acc / NCM acc per fusion rule)."""
import argparse, json, re


def parse(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"MODE_EVAL task (\d+): (\{.*\})", line)
        if m:
            out[int(m.group(1))] = json.loads(m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    allres = {}
    for p in a.logs:
        res = parse(p)
        allres[p] = res
        print("=" * 8, p)
        for t, modes in sorted(res.items()):
            print(f"-- task {t}")
            print(f"{'rule':16} {'head':>7} {'old':>7} {'new':>7} | {'NCM':>7} {'old':>7} {'new':>7}")
            for mode, r in modes.items():
                if mode.startswith("_"):
                    print(f"({mode} = {r})")
                    continue
                if "error" in r:
                    print(f"{mode:16} ERROR {r['error']}")
                    continue
                h, n = r["head"], r["ncm"]
                f = lambda d, k: f"{d.get(k, float('nan')):7.2f}"
                print(f"{mode:16} {f(h,'acc')} {f(h,'old')} {f(h,'new')} | {f(n,'acc')} {f(n,'old')} {f(n,'new')}")
    if a.out:
        json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
