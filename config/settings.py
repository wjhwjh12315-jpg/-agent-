"""应用级设置。

保留为未来集中配置的落点；当前真正在用的配置分散在
`config.database`（库连接）、`config.model_provider`（模型）、
`config.constants`（业务枚举）中。
"""

import os


class AppSettings:
    """应用设置"""

    def __init__(self):
        self.app_name = "Delta Escort AI Agent"
        self.version = "2.0.0"
        self.debug = os.getenv("DEBUG", "false").lower() == "true"
        self.log_level = os.getenv("LOG_LEVEL", "INFO").upper()

        # 单会话场景下的默认客户 ID；接入登录后只需改这一处
        self.default_customer_id = os.getenv("DEFAULT_CUSTOMER_ID", "default_customer")

        # 主管 Agent 模式：react（默认，ReAct 规划）/ classifier（纯分类器路由）
        self.supervisor_mode = (
            os.getenv("SUPERVISOR_MODE", "react").strip().lower() or "react"
        )


settings = AppSettings()
