import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseAnalyzer(ABC):
    """Base analyzer."""

    def __init__(self, analysis_name: str):
        self.analysis_name = analysis_name
        self.results = {}

    def _check_results_not_empty(self):
        if not self.results:
            raise ValueError("No results available. Please run compute() first.")

    @abstractmethod
    def compute(self):
        pass

    @abstractmethod
    def plot(self):
        pass
