"""数据库配置。

负责连接串、引擎参数与 SQLite 目录创建。
"""

import os
from pathlib import Path


DEFAULT_DB_URL = "sqlite:///data/delta_escort.db"


class DatabaseConfig:
    """数据库配置类"""

    def __init__(self):
        self.db_path = os.getenv("DATABASE_URL", DEFAULT_DB_URL)
        self.echo = os.getenv("DB_ECHO", "false").lower() == "true"
        self.pool_size = int(os.getenv("DB_POOL_SIZE", "10"))
        self.max_overflow = int(os.getenv("DB_MAX_OVERFLOW", "20"))

    @property
    def connection_string(self) -> str:
        return self.db_path

    @property
    def is_sqlite(self) -> bool:
        return self.db_path.startswith("sqlite")

    def get_engine_kwargs(self) -> dict:
        kwargs = {"echo": self.echo}
        if not self.is_sqlite:
            kwargs.update(
                {"pool_size": self.pool_size, "max_overflow": self.max_overflow}
            )
        elif ":memory:" not in self.db_path:
            # SQLite 在多线程下需要放开同线程限制（FastAPI 默认线程池执行同步代码）
            kwargs.update({"connect_args": {"check_same_thread": False}})
        return kwargs

    def ensure_sqlite_dir(self) -> None:
        """确保 SQLite 文件所在目录存在。"""
        if not self.is_sqlite or ":memory:" in self.db_path:
            return
        raw = self.db_path.split("sqlite:///", 1)[-1]
        parent = Path(raw).expanduser().resolve().parent
        parent.mkdir(parents=True, exist_ok=True)


db_config = DatabaseConfig()
