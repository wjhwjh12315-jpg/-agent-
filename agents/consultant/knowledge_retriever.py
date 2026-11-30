"""知识检索器。"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from services.knowledge_service import KnowledgeService, get_knowledge_service

logger = logging.getLogger(__name__)


class KnowledgeRetriever:
    """封装知识库检索，附带日志与降级。"""

    def __init__(self, knowledge_service: Optional[KnowledgeService] = None):
        self.knowledge_service = knowledge_service or get_knowledge_service()
        self.ready = False

    async def initialize(self) -> bool:
        if not self.ready:
            self.ready = await self.knowledge_service.initialize()
        return self.ready

    async def search_knowledge(
        self, query: str, top_k: int = 3, category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if not self.ready:
            await self.initialize()

        docs = await self.knowledge_service.search(query, top_k=top_k, category=category)
        if docs:
            logger.debug(
                "检索命中 %s 条（%s）",
                len(docs),
                ", ".join(f"{d.get('match')}:{d.get('score')}" for d in docs),
            )
        else:
            logger.info("知识库未命中：%s", query)
        return docs or []
