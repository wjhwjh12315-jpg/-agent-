"""知识库数据访问对象。"""

from typing import Any, Dict, List, Optional

from ..base.interfaces import BaseKnowledgeRepository
from ..base.session_manager import SessionManager
from ..models import KnowledgeDocument

_DOC_UPDATABLE = {"content", "category", "keywords", "embedding"}


class KnowledgeRepository(BaseKnowledgeRepository):
    """知识库数据访问对象"""

    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    def add_document(
        self,
        content: str,
        category: str,
        keywords: Optional[List[str]] = None,
        embedding: Optional[List[float]] = None,
    ) -> int:
        with self.session_manager.session_scope() as session:
            doc = KnowledgeDocument(
                content=content,
                category=category,
                keywords=keywords,
                embedding=embedding,
            )
            session.add(doc)
            session.flush()
            return doc.id

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            doc = session.get(KnowledgeDocument, doc_id)
            return self._to_dict(doc) if doc else None

    def get_all_documents(self, include_inactive: bool = False) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            query = session.query(KnowledgeDocument)
            if not include_inactive:
                query = query.filter(KnowledgeDocument.is_active == 1)
            return [self._to_dict(d) for d in query.order_by(KnowledgeDocument.id).all()]

    def update_document(self, doc_id: int, **fields) -> bool:
        payload = {k: v for k, v in fields.items() if k in _DOC_UPDATABLE}
        if not payload:
            return False
        with self.session_manager.session_scope() as session:
            doc = session.get(KnowledgeDocument, doc_id)
            if not doc:
                return False
            for key, value in payload.items():
                setattr(doc, key, value)
            return True

    def delete_document(self, doc_id: int, soft_delete: bool = True) -> bool:
        with self.session_manager.session_scope() as session:
            doc = session.get(KnowledgeDocument, doc_id)
            if not doc:
                return False
            if soft_delete:
                doc.is_active = 0
            else:
                session.delete(doc)
            return True

    def search_by_category(self, category: str) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(KnowledgeDocument)
                .filter(
                    KnowledgeDocument.category == category,
                    KnowledgeDocument.is_active == 1,
                )
                .all()
            )
            return [self._to_dict(d) for d in rows]

    def search_by_keywords(self, keywords: List[str]) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(KnowledgeDocument)
                .filter(KnowledgeDocument.is_active == 1)
                .all()
            )
            return [
                self._to_dict(d)
                for d in rows
                if set(keywords) & set(d.keywords or [])
            ]

    def get_all_categories(self) -> List[str]:
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(KnowledgeDocument.category)
                .filter(KnowledgeDocument.is_active == 1)
                .distinct()
                .all()
            )
            return [r[0] for r in rows]

    def count_documents(self) -> int:
        with self.session_manager.session_scope() as session:
            return (
                session.query(KnowledgeDocument)
                .filter(KnowledgeDocument.is_active == 1)
                .count()
            )

    def count_by_category(self) -> Dict[str, int]:
        from sqlalchemy import func

        with self.session_manager.session_scope() as session:
            rows = (
                session.query(
                    KnowledgeDocument.category,
                    func.count(KnowledgeDocument.id),
                )
                .filter(KnowledgeDocument.is_active == 1)
                .group_by(KnowledgeDocument.category)
                .all()
            )
            return {category: count for category, count in rows}

    def _to_dict(self, doc: KnowledgeDocument) -> Dict[str, Any]:
        return {
            "id": doc.id,
            "content": doc.content,
            "category": doc.category,
            "keywords": doc.keywords or [],
            "embedding": doc.embedding,
            "created_at": doc.created_at,
            "updated_at": doc.updated_at,
            "is_active": bool(doc.is_active),
        }
