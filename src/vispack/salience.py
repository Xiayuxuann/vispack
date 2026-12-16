"""NLP + CV query-aware visual salience scoring for task-guided compression.

Given an agent's natural-language intent (e.g. "click the Save button",
"read the error log", "inspect top navigation", "查看右上角按钮"), scores
detected CV regions by combining:
  1. Lexical overlap with optional OCR text
  2. UI semantic intent priors (action/button, navigation, code/log, chart/media)
  3. Spatial location priors (top/bottom/left/right/center cues)

High-relevance regions stay at 1.0x sharpness in the packed ROI atlas while
off-task large panels downscale gently to maximize token savings.
"""

from __future__ import annotations

import re
from typing import Dict, Sequence, Set, Tuple

from vispack.cv_engine import Region

_INTENT_KEYWORDS: Dict[str, Set[str]] = {
    "button_or_control": {
        "click", "press", "tap", "button", "btn", "submit", "save", "login",
        "sign", "confirm", "delete", "cancel", "create", "new", "star", "toggle",
        "input", "field", "checkbox", "dropdown", "select",
        "点击", "按钮", "提交", "保存", "登录", "确认", "删除", "新建", "勾选", "输入",
    },
    "header_or_nav": {
        "nav", "navbar", "header", "menu", "tab", "tabs", "search", "bar",
        "toolbar", "sidebar", "breadcrumb", "profile", "avatar", "settings",
        "导航", "菜单", "搜索", "顶栏", "标签", "设置", "侧边栏",
    },
    "text_or_code": {
        "text", "read", "code", "error", "exception", "traceback", "log", "logs",
        "terminal", "console", "diff", "json", "config", "paragraph", "doc", "title",
        "代码", "报错", "异常", "日志", "终端", "文档", "文字", "标题", "段落",
    },
    "chart_or_media": {
        "chart", "graph", "plot", "figure", "diagram", "image", "photo", "video",
        "trend", "metric", "dashboard", "bar", "line", "pie", "heatmap",
        "图表", "折线", "柱状图", "曲线", "图片", "画面", "大屏", "趋势",
    },
}


def _tokenize(text: str) -> Set[str]:
    """Tokenize mixed English + CJK strings into normalized search terms."""
    lower = text.lower()
    ascii_words = set(re.findall(r"[a-z0-9_]{2,}", lower))
    cjk_chunks = re.findall(r"[\u4e00-\u9fff]+", lower)
    cjk_tokens: Set[str] = set()
    for chunk in cjk_chunks:
        cjk_tokens.add(chunk)
        for i in range(len(chunk) - 1):
            cjk_tokens.add(chunk[i : i + 2])
    return ascii_words | cjk_tokens


def _spatial_bonus(query_lower: str, region: Region, orig_size: Tuple[int, int]) -> float:
    w, h = max(1, orig_size[0]), max(1, orig_size[1])
    cx, cy = region.orig_bbox.center
    nx, ny = cx / w, cy / h
    bonus = 0.0

    if any(k in query_lower for k in ("top", "header", "upper", "顶部", "上方", "右上", "左上")):
        if ny < 0.30:
            bonus += 0.25
    if any(k in query_lower for k in ("bottom", "footer", "lower", "底部", "下方", "右下", "左下")):
        if ny > 0.70:
            bonus += 0.25
    if any(k in query_lower for k in ("left", "sidebar", "左侧", "左边", "左上", "左下")):
        if nx < 0.35:
            bonus += 0.20
    if any(k in query_lower for k in ("right", "右侧", "右边", "右上", "右下")):
        if nx > 0.65:
            bonus += 0.20
    if any(k in query_lower for k in ("center", "middle", "main", "中间", "中央", "主体")):
        if 0.25 <= nx <= 0.75 and 0.20 <= ny <= 0.80:
            bonus += 0.15
    return min(0.35, bonus)


def score_regions_for_query(
    regions: Sequence[Region],
    query: str,
    orig_size: Tuple[int, int],
) -> Dict[int, float]:
    """Return a normalized relevance score in [0.0, 1.0] per region ID."""
    if not regions or not query or not query.strip():
        return {r.id: 1.0 for r in regions}

    q_lower = query.lower().strip()
    q_tokens = _tokenize(q_lower)

    # Determine which UI semantic categories the query implies
    matched_kinds: Set[str] = set()
    for kind, vocab in _INTENT_KEYWORDS.items():
        if any((tok in vocab) or (w in q_lower) for tok in q_tokens for w in ()) or bool(q_tokens & vocab):
            matched_kinds.add(kind)
        else:
            for kw in vocab:
                if len(kw) >= 2 and kw in q_lower:
                    matched_kinds.add(kind)
                    break

    scores: Dict[int, float] = {}
    for r in regions:
        score = 0.25  # baseline

        # 1. OCR lexical match (strongest signal when OCR text is present)
        if r.text:
            r_tokens = _tokenize(r.text)
            if r_tokens and q_tokens:
                overlap = len(q_tokens & r_tokens) / max(1, min(len(q_tokens), len(r_tokens)))
                score += 0.65 * overlap
            elif q_lower in r.text.lower():
                score += 0.65

        # 2. UI kind intent match
        if matched_kinds and r.kind_hint in matched_kinds:
            score += 0.35

        # 3. Spatial cue alignment
        score += _spatial_bonus(q_lower, r, orig_size)

        # 4. High edge density tiny tie-breaker for text readability
        score += min(0.08, r.edge_density * 0.25)

        scores[r.id] = round(max(0.0, min(1.0, score)), 4)

    return scores
