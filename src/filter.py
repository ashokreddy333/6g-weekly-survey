"""
Filter, score, and deduplicate fetched papers/posts.

Pipeline:
  1. Drop items already seen in previous weeks (SQLite seen-store).
  2. Match each item against topics from topics.yaml using keyword scan
     on title + abstract.
  3. Compute a relevance score:
        score = sum(weight_i for each topic matched) * source_multiplier
     where source_multiplier slightly favors arXiv/IEEE over vendor blogs
     when both match the same number of topics (vendor posts are usually
     marketing-heavy; the LLM stage will still rate them, but we want
     research papers to surface first when relevance ties).
  4. Sort by score descending and return top N (max_papers from config).
  5. Dedup near-duplicates by normalized title (papers that appear on
     both arXiv and a publisher feed).

Returned items have two extra fields:
  - "matched_topics": list[str]
  - "relevance_score": float
"""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# A paper is filed under one section: its primary topic. Topics listed here win
# over any other match (so demos/trials get their own section); otherwise the
# highest-weight matched topic wins, ties broken by order in topics.yaml.
PRIORITY_TOPICS = ["6G Demos & Trials"]

# Company blogs, white papers and alliance news go into their own report
# section instead of competing with research papers inside each topic.
INDUSTRY_SECTION = "Industry blogs & white papers"
INDUSTRY_SOURCES = {"vendor", "rss"}

SOURCE_MULTIPLIER = {
    "arxiv": 1.0,
    "ieee": 1.0,
    "vendor": 0.85,
    "rss": 0.9,
    "scholar": 0.95,
}


# ---------- Seen-store (SQLite) ----------

class SeenStore:
    """Tracks IDs of items already reported, to avoid resending across weeks."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS seen (
                id TEXT PRIMARY KEY,
                first_seen TEXT NOT NULL,
                title TEXT
            )
        """)
        self._conn.commit()

    def filter_unseen(self, items: list[dict]) -> list[dict]:
        cur = self._conn.cursor()
        out = []
        for item in items:
            cur.execute("SELECT 1 FROM seen WHERE id = ?", (item["id"],))
            if cur.fetchone() is None:
                out.append(item)
        return out

    def mark_seen(self, items: list[dict]) -> None:
        cur = self._conn.cursor()
        now = datetime.now(timezone.utc).isoformat()
        cur.executemany(
            "INSERT OR IGNORE INTO seen (id, first_seen, title) VALUES (?, ?, ?)",
            [(it["id"], now, it.get("title", "")[:300]) for it in items],
        )
        self._conn.commit()

    def close(self):
        self._conn.close()


# ---------- Topic matching ----------

def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def _match_topics(item: dict, topics: list[dict]) -> tuple[list[str], float]:
    """Return (matched_topic_names, raw_score)."""
    haystack = _normalize(f"{item.get('title', '')} {item.get('abstract', '')}")
    matched: list[str] = []
    score = 0.0
    for topic in topics:
        name = topic["name"]
        weight = float(topic.get("weight", 1.0))
        for kw in topic.get("keywords", []):
            if kw.lower() in haystack:
                matched.append(name)
                score += weight
                break   # one keyword hit per topic is enough
    return matched, score


def _primary_topic(matched: list[str], topics: list[dict]) -> str:
    for name in PRIORITY_TOPICS:
        if name in matched:
            return name
    order = {t["name"]: i for i, t in enumerate(topics)}
    weight = {t["name"]: float(t.get("weight", 1.0)) for t in topics}
    return min(matched, key=lambda n: (-weight.get(n, 0.0), order.get(n, 1_000)))


def _cap_per_topic(items: list[dict], cap: int) -> list[dict]:
    """Keep the first `cap` items of each primary topic (items must be pre-sorted)."""
    counts: dict[str, int] = {}
    out = []
    for it in items:
        t = it["primary_topic"]
        if counts.get(t, 0) < cap:
            counts[t] = counts.get(t, 0) + 1
            out.append(it)
    return out


# ---------- Near-duplicate detection (by normalized title) ----------

_PUNCT_RE = re.compile(r"[^\w\s]")

def _title_key(title: str) -> str:
    return _PUNCT_RE.sub("", title.lower()).strip()


def _dedup_by_title(items: list[dict]) -> list[dict]:
    seen_keys: dict[str, dict] = {}
    for it in items:
        key = _title_key(it.get("title", ""))
        if not key:
            continue
        existing = seen_keys.get(key)
        if existing is None:
            seen_keys[key] = it
        else:
            # Keep the higher-scoring source (arXiv preprint over vendor mention, etc.)
            if it.get("relevance_score", 0) > existing.get("relevance_score", 0):
                seen_keys[key] = it
    return list(seen_keys.values())


# ---------- Main entry point ----------

def filter_and_rank(
    items: list[dict],
    topics: list[dict],
    seen_store: SeenStore,
    max_items: int = 20,
    min_score: float = 0.5,
    candidates_per_topic: int | None = None,
    industry_keywords: list[str] | None = None,
    industry_candidates: int = 15,
) -> list[dict]:
    """
    Drop seen items, score by topic match, dedup, sort, and cap.
    Does NOT mark items as seen -- caller should do that AFTER the report
    is successfully sent, so a failed send doesn't suppress them next week.
    """
    initial = len(items)
    items = seen_store.filter_unseen(items)
    logger.info("Filter: %d -> %d after seen-store", initial, len(items))

    scored: list[dict] = []
    industry_kw = [k.lower() for k in (industry_keywords or [])]
    for it in items:
        matched, raw = _match_topics(it, topics)
        if not matched and it.get("source") in INDUSTRY_SOURCES and industry_kw:
            # Blog titles rarely use our exact topic phrases; let a broad
            # wireless keyword through and leave relevance to the LLM rating.
            hay = _normalize(f"{it.get('title', '')} {it.get('abstract', '')}")
            if any(re.search(rf"\b{re.escape(k)}\b", hay) for k in industry_kw):
                matched, raw = ["Industry (general wireless)"], 0.7  # below a real topic hit
        if not matched:
            continue
        mult = SOURCE_MULTIPLIER.get(it.get("source", ""), 0.8)
        it["matched_topics"] = sorted(set(matched))
        if it.get("source") in INDUSTRY_SOURCES:
            it["primary_topic"] = INDUSTRY_SECTION
        else:
            it["primary_topic"] = _primary_topic(matched, topics)
        it["relevance_score"] = round(raw * mult, 3)
        if it["relevance_score"] >= min_score:
            scored.append(it)
    logger.info("Filter: %d items matched at least one topic above min_score=%.2f",
                len(scored), min_score)

    deduped = _dedup_by_title(scored)
    if len(deduped) < len(scored):
        logger.info("Filter: %d -> %d after title dedup", len(scored), len(deduped))

    deduped.sort(key=lambda x: (x["relevance_score"], x.get("published", datetime.min.replace(tzinfo=timezone.utc))),
                 reverse=True)

    if candidates_per_topic:
        caps = {INDUSTRY_SECTION: industry_candidates}
        counts: dict[str, int] = {}
        kept = []
        for it in deduped:
            t = it["primary_topic"]
            if counts.get(t, 0) < caps.get(t, candidates_per_topic):
                counts[t] = counts.get(t, 0) + 1
                kept.append(it)
        deduped = kept

    # max_items caps research papers only, so the lower keyword scores of
    # blog posts don't push the industry section out of the report.
    research = [it for it in deduped if it["primary_topic"] != INDUSTRY_SECTION]
    industry = [it for it in deduped if it["primary_topic"] == INDUSTRY_SECTION]
    logger.info("Filter: %d industry (blog/white paper) items matched a topic; "
                "%d sent for rating", sum(1 for it in scored if it.get("source") in INDUSTRY_SOURCES),
                len(industry))
    capped = research[:max_items] + industry
    logger.info("Filter: returning top %d (of %d eligible)", len(capped), len(deduped))
    return capped


# ---------- Final selection (after LLM rating) ----------

def _is_relevant(item: dict, min_importance: int) -> bool:
    llm = item.get("llm") or {}
    if int(llm.get("importance_1_to_5", 0)) < min_importance:
        return False
    if str(llm.get("your_relevance", "")).strip().lower().startswith("tangential"):
        return False
    return True


def _cap_by_rating(items: list[dict], max_per_topic: int, high_rating: int,
                   max_lower_rated: int) -> list[dict]:
    """
    Per primary topic: at most `max_per_topic` papers in total, of which at most
    `max_lower_rated` may be rated below `high_rating`. So a topic only fills up
    to 4 papers with 4-5/5 papers; 3/5 papers take at most 2 slots.
    Items must be pre-sorted best-first.
    """
    total: dict[str, int] = {}
    lower: dict[str, int] = {}
    out = []
    for it in items:
        t = it["primary_topic"]
        is_lower = int(it["llm"]["importance_1_to_5"]) < high_rating
        if total.get(t, 0) >= max_per_topic:
            continue
        if is_lower and lower.get(t, 0) >= max_lower_rated:
            continue
        total[t] = total.get(t, 0) + 1
        if is_lower:
            lower[t] = lower.get(t, 0) + 1
        out.append(it)
    return out


def _source_group(venue: str) -> str:
    """Company/organisation behind a source, so 'Nokia Blog' and 'Nokia Bell
    Labs' count as one source ('nokia')."""
    words = venue.lower().split()
    return words[0] if words else ""


def select_final(
    items: list[dict],
    max_per_topic: int = 4,
    min_importance: int = 3,
    high_rating: int = 4,
    max_lower_rated_per_topic: int = 2,
    industry_min_importance: int = 2,
    industry_max: int = 3,
    industry_max_per_source: int = 1,
) -> tuple[list[dict], list[dict]]:
    """
    Apply the LLM's judgement: drop low-relevance items, then cap each primary
    topic (see _cap_by_rating). Topics with nothing left simply don't
    appear in the report. `items` must already be sorted best-first.

    The industry section has its own rule: the top `industry_max` posts rated
    at least `industry_min_importance` (and not 'tangential'), so company news
    shows up even when it is mostly product announcements.

    Returns (kept, rejected_as_irrelevant). Items cut only by the per-topic cap
    are in neither list, so they can be reconsidered next week.
    """
    industry = [it for it in items if it["primary_topic"] == INDUSTRY_SECTION]
    research = [it for it in items if it["primary_topic"] != INDUSTRY_SECTION]

    relevant = [it for it in research if _is_relevant(it, min_importance)]
    rejected = [it for it in research if not _is_relevant(it, min_importance)]
    kept = _cap_by_rating(relevant, max_per_topic, high_rating, max_lower_rated_per_topic)

    ind_ok = [it for it in industry if _is_relevant(it, industry_min_importance)]
    rejected += [it for it in industry if not _is_relevant(it, industry_min_importance)]
    per_source: dict[str, int] = {}
    ind_kept = []
    for it in ind_ok:   # best-first; skip extra posts from a source already shown
        if len(ind_kept) >= industry_max:
            break
        src = _source_group(it.get("venue", ""))
        if per_source.get(src, 0) >= industry_max_per_source:
            continue
        per_source[src] = per_source.get(src, 0) + 1
        ind_kept.append(it)
    kept += ind_kept
    relevant += ind_ok

    shown = {it["primary_topic"] for it in kept}
    dropped_topics = sorted({it["primary_topic"] for it in items} - shown)
    logger.info("Select: %d relevant of %d rated; keeping %d (max %d per topic, "
                "max %d rated below %d/5)", len(relevant), len(items), len(kept),
                max_per_topic, max_lower_rated_per_topic, high_rating)
    for it in items:
        if it["primary_topic"] == INDUSTRY_SECTION:
            llm = it.get("llm") or {}
            logger.info("Select:   industry [%s/5%s] %s (%s)", llm.get("importance_1_to_5"),
                        ", tangential" if str(llm.get("your_relevance", "")).lower().startswith("tangential") else "",
                        it.get("title", "")[:90], it.get("venue", ""))
    per_topic: dict[str, list[int]] = {}
    for it in kept:
        per_topic.setdefault(it["primary_topic"], []).append(int(it["llm"]["importance_1_to_5"]))
    for t, r in per_topic.items():
        logger.info("Select:   %s -> %d paper(s), ratings %s", t, len(r), r)
    if dropped_topics:
        logger.info("Select: topics left out this week (low relevance): %s",
                    ", ".join(dropped_topics))
    return kept, rejected


if __name__ == "__main__":
    # Self-test
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from datetime import timezone as tz
    fake_topics = [
        {"name": "NTN", "weight": 1.0, "keywords": ["NTN", "non-terrestrial"]},
        {"name": "Semantic", "weight": 1.0, "keywords": ["semantic communication"]},
    ]
    fake_items = [
        {"id": "a1", "title": "NTN coverage for 6G",
         "abstract": "Non-terrestrial network analysis.",
         "source": "arxiv", "published": datetime.now(tz.utc)},
        {"id": "a2", "title": "Unrelated paper on graph theory",
         "abstract": "Graphs and stuff.", "source": "arxiv",
         "published": datetime.now(tz.utc)},
        {"id": "v1", "title": "NTN coverage for 6G",   # duplicate of a1
         "abstract": "Vendor blog about NTN.",
         "source": "vendor", "published": datetime.now(tz.utc)},
        {"id": "a3", "title": "Semantic communication advances",
         "abstract": "Task-oriented semantic communication for 6G.",
         "source": "arxiv", "published": datetime.now(tz.utc)},
    ]
    store = SeenStore("/tmp/test_seen.sqlite")
    result = filter_and_rank(fake_items, fake_topics, store, max_items=10)
    for r in result:
        print(f"  [{r['relevance_score']}] {r['title']} ({r['source']}) topics={r['matched_topics']}")
    store.close()
    Path("/tmp/test_seen.sqlite").unlink(missing_ok=True)
