"""最长匹配的术语扫描（字符级 trie）。中文无空格，用最长匹配避免「黄金」吃掉「黄金裔」。"""
from __future__ import annotations


class TermMatcher:
    def __init__(self, keys: list[str]):
        self.root: dict = {}
        for k in keys:
            if not k:
                continue
            node = self.root
            for ch in k:
                node = node.setdefault(ch, {})
            node["$"] = k

    def find(self, text: str) -> list[tuple[int, int, str]]:
        """返回不重叠的 (start, end, key)，从左到右贪心取最长。"""
        out, i, n = [], 0, len(text)
        while i < n:
            node, j, best = self.root, i, None
            while j < n and text[j] in node:
                node = node[text[j]]
                j += 1
                if "$" in node:
                    best = (i, j, node["$"])
            if best:
                out.append(best)
                i = best[1]
            else:
                i += 1
        return out
