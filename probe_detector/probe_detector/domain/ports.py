from abc import ABC, abstractmethod
from typing import List

import numpy as np

from probe_detector.domain.probe import ProbeKeypoints


class ProbeKeypointDetector(ABC):
    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> List[ProbeKeypoints]:
        ...
