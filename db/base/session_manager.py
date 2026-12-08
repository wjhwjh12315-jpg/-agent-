"""数据库会话管理。

职责：连接管理、建表、结构升级（加列 / 重建表）、会话上下文。
"""

from contextlib import contextmanager
from pathlib import Path

import logging

from sqlalchemy import create_engine, event
from sqlalchemy.orm import scoped_session, sessionmaker

from config.database import db_config

from ..models import Base

logger = logging.getLogger(__name__)


class SessionManager:
    """数据库会话管理器。"""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or db_config.connection_string
        self._ensure_dir(self.db_path)

        kwargs = {}
        if self.db_path.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.engine = create_engine(self.db_path, **kwargs)

        if self.db_path.startswith("sqlite"):
            self._enable_sqlite_fk(self.engine)

        Base.metadata.create_all(self.engine)
        self._migrate(self.engine)
        self.Session = scoped_session(sessionmaker(bind=self.engine, expire_on_commit=False))

    @classmethod
    def _migrate(cls, engine) -> None:
        """给已存在的库做结构升级。

        `create_all` 只建表、不改表。项目迭代时加字段（护航员性别、订单的单护/双护）
        或改约束（允许一个订单占多段档期）都需要显式迁移。
        """
        from sqlalchemy import inspect

        cls._rebuild_availability_if_needed(engine, inspect)
        cls._add_missing_columns(engine, inspect)
        cls._backfill_escort_gender(engine)

    @staticmethod
    def _backfill_escort_gender(engine) -> None:
        """给老库里的种子护航员补性别。

        ALTER TABLE 加列时给了默认值 '男'，历史数据会全变男——所以按名字回填一次。
        幂等：每次启动都跑，只影响已知的种子护航员。
        """
        from sqlalchemy import text

        gender_by_name = {
            "疾风": "男",
            "老黑": "男",
            "阿七": "女",
            "白狼": "男",
            "小满": "女",
            "雷公": "男",
            "阿泽": "男",
            "夜鹰": "女",
        }
        with engine.begin() as conn:
            for name, gender in gender_by_name.items():
                conn.execute(
                    text("UPDATE escorts SET gender = :gender WHERE name = :name"),
                    {"gender": gender, "name": name},
                )

    @staticmethod
    def _rebuild_availability_if_needed(engine, inspect_factory) -> None:
        """老库里 `order_id` 是唯一约束，双护需要一单占两行，得重建表。"""
        from sqlalchemy import inspect, text

        from ..models import EscortAvailability

        inspector = inspect_factory(engine)
        if "escort_availabilities" not in set(inspector.get_table_names()):
            return

        uniques = inspector.get_unique_constraints("escort_availabilities")
        if not any("order_id" in (u.get("column_names") or []) for u in uniques):
            return

        logger.info("迁移：重建 escort_availabilities，允许一个订单占用多段档期（双护）")
        with engine.begin() as conn:
            conn.execute(
                text("ALTER TABLE escort_availabilities RENAME TO escort_availabilities_bak")
            )
            EscortAvailability.__table__.create(bind=conn, checkfirst=True)
            conn.execute(
                text(
                    "INSERT INTO escort_availabilities "
                    "(id, escort_id, start_time, end_time, status, slots, order_id, created_at) "
                    "SELECT id, escort_id, start_time, end_time, status, slots, order_id, created_at "
                    "FROM escort_availabilities_bak"
                )
            )
            conn.execute(text("DROP TABLE escort_availabilities_bak"))

    @staticmethod
    def _add_missing_columns(engine, inspect_factory) -> None:
        """给已存在的表补新增列（SQLite 的 ALTER TABLE ADD COLUMN 足够）。"""
        from sqlalchemy import text

        spec = {
            "escorts": {
                "gender": "VARCHAR DEFAULT '男'",
            },
            "orders": {
                "escort_ids": "JSON",
                "escort_names": "VARCHAR",
                "escort_count": "INTEGER DEFAULT 1",
                "target_w": "FLOAT DEFAULT 1000",
                "platform": "VARCHAR DEFAULT '手游'",
            },
            "audit_logs": {
                # 指标聚合要用：token 成本与工具选择成功率都基于这张表
                "tokens": "INTEGER DEFAULT 0",
            },
        }

        inspector = inspect_factory(engine)
        existing_tables = set(inspector.get_table_names())
        with engine.begin() as conn:
            for table, columns in spec.items():
                if table not in existing_tables:
                    continue
                present = {c["name"] for c in inspector.get_columns(table)}
                for column, ddl in columns.items():
                    if column in present:
                        continue
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
                    logger.info("数据库补列：%s.%s", table, column)

    @staticmethod
    def _enable_sqlite_fk(engine) -> None:
        """SQLite 默认不校验外键，显式打开。"""

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    @contextmanager
    def session_scope(self):
        """会话上下文：自动提交 / 回滚 / 关闭。"""
        session = self.Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    @staticmethod
    def _ensure_dir(db_path: str) -> None:
        """确保 SQLite 文件所在目录存在。"""
        if not db_path.startswith("sqlite") or ":memory:" in db_path:
            return
        raw = db_path.split("sqlite:///", 1)[-1]
        parent = Path(raw).expanduser().resolve().parent
        parent.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self.Session.remove()
        self.engine.dispose()
