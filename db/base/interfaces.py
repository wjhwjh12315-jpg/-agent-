"""数据访问抽象接口。

保留 ABC 的价值在于：Service 层依赖接口而不是具体实现，
将来换 Postgres / 远程存储时只需新增实现类。
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional


class BaseEscortRepository(ABC):
    """护航员数据访问接口"""

    @abstractmethod
    def add_escort(self, name: str, **kwargs) -> int: ...

    @abstractmethod
    def get_escort_by_id(self, escort_id: int) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def get_escort_by_name(self, name: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def get_all_escorts(self) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def update_escort(self, escort_id: int, **updates) -> bool: ...

    @abstractmethod
    def delete_escort(self, escort_id: int) -> bool: ...


class BaseAvailabilityRepository(ABC):
    """档期数据访问接口"""

    @abstractmethod
    def add_availability(
        self,
        escort_id: int,
        start_time: datetime,
        end_time: datetime,
        slots: int = 1,
        order_id: Optional[int] = None,
        status: str = "busy",
    ) -> int: ...

    @abstractmethod
    def get_availabilities_by_date(
        self, escort_id: int, date: datetime
    ) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def get_overlapping(
        self, escort_id: int, start_time: datetime, end_time: datetime
    ) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def delete_by_order(self, order_id: int) -> bool: ...


class BaseOrderRepository(ABC):
    """订单数据访问接口"""

    @abstractmethod
    def create_order(self, **fields) -> int: ...

    @abstractmethod
    def get_order(self, order_id: int) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def get_order_by_no(self, order_no: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def list_orders(
        self,
        status: Optional[str] = None,
        customer_id: Optional[str] = None,
        escort_id: Optional[int] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def update_order(self, order_id: int, **fields) -> bool: ...


class BaseKnowledgeRepository(ABC):
    """知识库数据访问接口"""

    @abstractmethod
    def add_document(
        self,
        content: str,
        category: str,
        keywords: Optional[List[str]] = None,
        embedding: Optional[List[float]] = None,
    ) -> int: ...

    @abstractmethod
    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def get_all_documents(self, include_inactive: bool = False) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def update_document(self, doc_id: int, **fields) -> bool: ...

    @abstractmethod
    def delete_document(self, doc_id: int, soft_delete: bool = True) -> bool: ...


class BaseCustomerRepository(ABC):
    """客户行为 / 偏好 / 召回接口"""

    @abstractmethod
    def record_behavior(
        self,
        customer_id: str,
        action_type: str,
        action_data: Optional[Dict[str, Any]] = None,
        escort_id: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> int: ...

    @abstractmethod
    def get_behaviors(
        self,
        customer_id: str,
        action_type: Optional[str] = None,
        days_back: Optional[int] = None,
    ) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def update_preference(
        self, customer_id: str, preference_type: str, preference_value: str
    ) -> bool: ...

    @abstractmethod
    def get_preferences(
        self, customer_id: str, preference_type: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...
