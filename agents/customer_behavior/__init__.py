"""客户画像子模块：记录 / 偏好 / 分析。"""

from .behavior_recorder import BehaviorRecorder
from .pattern_analyzer import PatternAnalyzer
from .preference_manager import PreferenceManager

__all__ = ["BehaviorRecorder", "PatternAnalyzer", "PreferenceManager"]
