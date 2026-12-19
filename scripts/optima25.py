"""25残基6配列の厳密解と、1接触不足からの末尾回転を調べる。"""

import json

from scripts.check_square_targets import solve
from scripts.diversity_pilot import CASES_25, ROOT
from scripts.enumerate_short_hp import normalized, predecessors


def enumerate_optima():
    results = {}
    for name, _, hp, target in CASES_25:
        result = solve(hp, target - 1, keep=64)
        optima = {normalized(fold) for fold in result["examples"]}
        if result["best"] != target or len(optima) != result["count"]:
            raise ValueError(name)
        result["sequence"] = hp
        result["optimal"] = result.pop("count")
        result.pop("example")
        result["predecessors"] = predecessors(result)
        results[name] = result
        print(name, result["best"], result["optimal"], result["near"],
              result["predecessors"], flush=True)
    return results


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    data = enumerate_optima()
    (ROOT / "optima25.json").write_text(json.dumps(data), encoding="utf-8")
