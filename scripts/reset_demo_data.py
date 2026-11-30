"""清空演示订单数据（保留护航员与知识库种子）。

⚠️ 这是**破坏性操作**，会删掉所有订单、档期占用和客户行为记录。
必须显式加 --force 才会执行，避免误删正在演示的数据。

用法：
    python scripts/reset_demo_data.py --force
    python scripts/reset_demo_data.py data/delta_escort.db --force
"""

import sqlite3
import sys


def _has_sequence(connection) -> bool:
    """sqlite_sequence 只在用了 AUTOINCREMENT 时才存在。"""
    row = connection.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
    ).fetchone()
    return bool(row and row[0])


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv

    path = args[0] if args else "data/delta_escort.db"

    if not force:
        print("这会删除所有订单 / 档期占用 / 客户行为记录（护航员与知识库保留）。")
        print(f"目标库：{path}")
        print("确认请重新执行并加上 --force：")
        print(f"    python scripts/reset_demo_data.py {path} --force")
        return 1

    conn = sqlite3.connect(path)
    for table in ("escort_availabilities", "orders", "customer_behaviors"):
        conn.execute("DELETE FROM " + table)
    if _has_sequence(conn):
        conn.execute(
            "DELETE FROM sqlite_sequence WHERE name IN "
            "('orders','escort_availabilities','customer_behaviors')"
        )
    conn.commit()

    for table in ("orders", "escorts", "knowledge_documents"):
        print(table, conn.execute("SELECT COUNT(*) FROM " + table).fetchone()[0])

    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
