"""打印 EDD 评估报告（CI 里当产物，也方便本地对比改动前后）。

用法：
    python scripts/eval_report.py            # 打印表格
    python scripts/eval_report.py --json     # 输出机器可读 JSON
    python scripts/eval_report.py --strict   # 未达阈值则退出码 1
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.eval_service import DEFAULT_THRESHOLDS, EvalService  # noqa: E402

_LABELS = {
    "tool_call_accuracy": "工具调用解析",
    "routing_accuracy": "路由准确率",
    "slot_accuracy": "槽位归一化",
    "rag_hit_at_3": "RAG Top-3 命中",
    "quote_accuracy": "计价一致率",
    "safety_accuracy": "安全拦截准确率",
}


def main() -> int:
    strict = "--strict" in sys.argv
    report = asyncio.run(EvalService().run_async())

    if "--json" in sys.argv:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print("=== EDD 评估 ===")
        for key, value in report.metrics.items():
            threshold = DEFAULT_THRESHOLDS.get(key, 0)
            flag = "OK  " if value >= threshold else "FAIL"
            print(
                f"{flag} {_LABELS.get(key, key):<16} "
                f"{value:>6.2%}  (阈值 {threshold:.0%})"
            )

        failures = [
            (key, value, DEFAULT_THRESHOLDS.get(key, 0))
            for key, value in report.metrics.items()
            if value < DEFAULT_THRESHOLDS.get(key, 0)
        ]
        for key, value, threshold in failures:
            print(f"\n[未达标] {_LABELS.get(key, key)}：{value:.2%} < {threshold:.0%}")
            for case in report.details.get(key.replace("_accuracy", "").replace("rag_hit_at_3", "rag"), []):
                if not case.get("ok", case.get("hit")):
                    print("   -", case)

    if strict and not report.passed():
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
