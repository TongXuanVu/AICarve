"""Bon kich ban bo tri du lieu tren dia, tu lien khoi toi pha nat.

Moi kich ban tra ve danh sach cluster cho tung file. Danh sach giu dung thu tu
logic cua file, nhung vi tri vat ly co the nhay lung tung, do la cai carver
phai doan lai.
"""

from __future__ import annotations

import random

SCENARIOS = ("contiguous", "gap", "shuffled", "both")


class ClusterPlanner:
    def __init__(self, first_cluster: int, rng: random.Random):
        self.cursor = first_cluster
        self.rng = rng
        self.used: set[int] = set()

    def _take(self, n: int) -> list[int]:
        out = list(range(self.cursor, self.cursor + n))
        self.cursor += n
        self.used.update(out)
        return out

    def _skip(self, n: int) -> None:
        self.cursor += n

    def plan(self, n_clusters: int, scenario: str) -> list[int]:
        if n_clusters <= 1 or scenario == "contiguous":
            return self._take(n_clusters)

        if scenario == "gap":
            # Hai manh, chen mot khoang trong o giua. Dung ca the ma
            # bifragment gap carving nham toi.
            cut = self.rng.randrange(1, n_clusters)
            head = self._take(cut)
            self._skip(self.rng.randrange(1, 6))
            tail = self._take(n_clusters - cut)
            return head + tail

        if scenario == "shuffled":
            # Hai manh nhung manh sau nam trước manh dau tren dia.
            cut = self.rng.randrange(1, n_clusters)
            tail = self._take(n_clusters - cut)
            self._skip(self.rng.randrange(0, 3))
            head = self._take(cut)
            return head + tail

        # "both": nhieu manh, vua co khoang trong vua dao thu tu
        k = min(n_clusters, self.rng.randrange(2, 5))
        cuts = sorted(self.rng.sample(range(1, n_clusters), k - 1)) if k > 1 else []
        sizes, prev = [], 0
        for c in cuts + [n_clusters]:
            sizes.append(c - prev)
            prev = c
        # Chon truoc thu tu vat ly cua cac manh, roi cap phat theo thu tu do.
        order = list(range(len(sizes)))
        self.rng.shuffle(order)
        slots: dict[int, list[int]] = {}
        for logical in order:
            slots[logical] = self._take(sizes[logical])
            self._skip(self.rng.randrange(0, 5))
        out: list[int] = []
        for logical in range(len(sizes)):
            out.extend(slots[logical])
        return out
