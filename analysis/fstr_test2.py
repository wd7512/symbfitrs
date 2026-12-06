def print_rows():
    rows = [{"model": "x", "p": 2, "m": 3, "ratio": 1.2, "ttt_base": 1.0, "ttt_our": 2.0, "nfev_base": 20, "nfev_our": 6, "elapsed_base": 1.0, "elapsed_our": 2.0}]
    for r in rows:
        print(f"  {r['model']} (p={r['p'], } m={r['m']}) ratio={r['ratio']:.2f}: "
              f"base ttt={r['ttt_base']:.3f} nfev={r['nfev_base']} elapsed={r['elapsed_base']:.3f} | "
              f"ours ttt={r['ttt_our']:.3f} nfev={r['nfev_our']} elapsed={r['elapsed_our']:.3f}")

print_rows()