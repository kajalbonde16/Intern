from __future__ import annotations
from typing import Tuple, Iterable

def bbox_to_polygon(bbox: Iterable[float]):
    # minx, miny, maxx, maxy
    minx, miny, maxx, maxy = bbox
    return [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy), (minx, miny)]
