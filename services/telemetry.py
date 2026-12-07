"""OpenTelemetry 接入（可选，默认关闭）。

为什么做成"可选 + 可降级"
------------------------
可观测性不该成为启动的硬依赖：
* 没装 SDK、没配 collector 时，`span()` 必须是**零成本的空操作**；
* 开了之后，一次 ReAct 规划要能串成一条 trace（规划 → 工具调用 → 收尾），
  这样排查"哪一步慢/哪一步失败"才有依据。

启用方式：
    OTEL_ENABLED=true
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318   # 可选，缺省走控制台导出器
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "delta-escort-ai-agent")

_enabled = False
_tracer: Optional[Any] = None


def is_enabled() -> bool:
    return _enabled


def setup_telemetry() -> bool:
    """按环境变量装配 tracer。返回是否真的启用了。"""
    global _enabled, _tracer

    if os.getenv("OTEL_ENABLED", "false").strip().lower() not in {"1", "true", "yes", "on"}:
        return False

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:  # 没装 SDK
        logger.warning("OTEL_ENABLED=true 但未安装 opentelemetry-sdk（已跳过）：%s", exc)
        return False

    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    exporter_mode = os.getenv("OTEL_EXPORTER", "").strip().lower()
    if exporter_mode == "none":          # 测试/本地验证用：只记录不导出
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer(SERVICE_NAME)
        _enabled = True
        return True

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()

    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces"))
            )
            logger.info("OTel 已启用，导出到 %s", endpoint)
        except Exception as exc:
            logger.warning("OTLP 导出器初始化失败，改用控制台导出：%s", exc)
            _add_console_exporter(provider)
    else:
        _add_console_exporter(provider)

    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(SERVICE_NAME)
    _enabled = True
    return True


def _add_console_exporter(provider) -> None:
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Optional[Any]]:
    """包一段逻辑。未启用时是纯空操作，不会有任何开销。"""
    if not _enabled or _tracer is None:
        yield None
        return

    with _tracer.start_as_current_span(name) as current:
        for key, value in attributes.items():
            try:
                current.set_attribute(key, value)
            except Exception:  # 属性类型不支持就跳过，不能影响业务
                continue
        yield current


def record_exception(current: Optional[Any], exc: BaseException) -> None:
    if current is None:
        return
    try:
        current.record_exception(exc)
        current.set_status(_status_error())
    except Exception:
        pass


def _status_error():
    from opentelemetry.trace import Status, StatusCode

    return Status(StatusCode.ERROR)


def reset_for_tests() -> None:
    """测试用：把模块状态清回未启用。"""
    global _enabled, _tracer
    _enabled = False
    _tracer = None
