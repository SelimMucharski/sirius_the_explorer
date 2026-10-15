import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple


class SpawnArea(ABC):
    @abstractmethod
    def contains(self, x: float, y: float) -> bool:
        pass

    @abstractmethod
    def sample(self, rng: random.Random) -> Tuple[float, float]:
        pass


@dataclass(frozen=True)
class RectangleArea(SpawnArea):
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    def __post_init__(self):
        if self.min_x > self.max_x or self.min_y > self.max_y:
            raise ValueError(f'Empty rectangle: {self}')

    def contains(self, x: float, y: float) -> bool:
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y

    def sample(self, rng: random.Random) -> Tuple[float, float]:
        return rng.uniform(self.min_x, self.max_x), rng.uniform(self.min_y, self.max_y)
