-- ============================================================
--  Scholarly Topic Navigator — SQL Queries
-- ============================================================

-- ── 1. Corpus Overview by Domain & Year ──────────────────────
SELECT
    topic                                  AS domain,
    year,
    COUNT(*)                               AS paper_count,
    ROUND(AVG(citations), 1)               AS avg_citations,
    ROUND(AVG(n_authors), 1)               AS avg_authors,
    SUM(CASE WHEN open_access THEN 1 ELSE 0 END) AS open_access_count,
    SUM(CASE WHEN has_code THEN 1 ELSE 0 END)    AS papers_with_code
FROM processed_papers
GROUP BY topic, year
ORDER BY topic, year;


-- ── 2. NMF Topic Distribution & Confidence ───────────────────
SELECT
    nmf_topic_label                        AS topic_label,
    COUNT(*)                               AS papers,
    ROUND(AVG(topic_confidence), 4)        AS avg_confidence,
    ROUND(MIN(topic_confidence), 4)        AS min_confidence,
    ROUND(MAX(topic_confidence), 4)        AS max_confidence,
    ROUND(AVG(citations), 1)               AS avg_citations
FROM processed_papers
GROUP BY nmf_topic_label
ORDER BY nmf_topic_label;


-- ── 3. Citation Impact Analysis ──────────────────────────────
SELECT
    topic,
    journal,
    COUNT(*)                               AS papers,
    ROUND(AVG(citations), 1)               AS avg_citations,
    MAX(citations)                         AS max_citations,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY citations), 1) AS median_citations
FROM processed_papers
GROUP BY topic, journal
HAVING COUNT(*) >= 10
ORDER BY avg_citations DESC
LIMIT 30;


-- ── 4. Open Access vs Closed Comparison ──────────────────────
SELECT
    open_access,
    has_code,
    COUNT(*)                               AS papers,
    ROUND(AVG(citations), 2)               AS avg_citations,
    ROUND(AVG(n_authors), 2)               AS avg_authors,
    ROUND(AVG(word_count), 1)              AS avg_abstract_words
FROM processed_papers
GROUP BY open_access, has_code
ORDER BY avg_citations DESC;


-- ── 5. Top Papers by Citation Count ──────────────────────────
SELECT
    paper_id,
    title,
    topic,
    journal,
    year,
    citations,
    n_authors,
    open_access,
    has_code,
    auto_summary
FROM processed_papers
ORDER BY citations DESC
LIMIT 50;


-- ── 6. Domain Trend — YoY Growth ─────────────────────────────
WITH yearly AS (
    SELECT topic, year, COUNT(*) AS papers
    FROM processed_papers
    GROUP BY topic, year
)
SELECT
    curr.topic,
    curr.year,
    curr.papers,
    prev.papers                            AS prior_year_papers,
    ROUND((curr.papers - prev.papers) * 100.0 / NULLIF(prev.papers, 0), 2) AS yoy_growth_pct
FROM yearly curr
LEFT JOIN yearly prev ON curr.topic = prev.topic AND curr.year = prev.year + 1
ORDER BY curr.topic, curr.year;


-- ── 7. Journal Performance Analysis ──────────────────────────
SELECT
    journal,
    COUNT(*)                               AS papers,
    ROUND(AVG(citations), 2)               AS avg_citations,
    ROUND(AVG(n_authors), 2)              AS avg_authors,
    SUM(CASE WHEN open_access THEN 1 ELSE 0 END) AS open_access_papers,
    ROUND(SUM(CASE WHEN open_access THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS open_access_pct,
    COUNT(DISTINCT topic)                  AS domains_covered
FROM processed_papers
GROUP BY journal
ORDER BY avg_citations DESC;


-- ── 8. Cluster-Domain Alignment Report ───────────────────────
SELECT
    cluster,
    topic                                  AS dominant_domain,
    COUNT(*)                               AS papers,
    ROUND(AVG(citations), 1)               AS avg_citations,
    ROUND(AVG(topic_confidence), 4)        AS avg_nmf_confidence,
    ROUND(COUNT(*) * 100.0 /
          SUM(COUNT(*)) OVER (PARTITION BY cluster), 2) AS pct_of_cluster
FROM processed_papers
GROUP BY cluster, topic
ORDER BY cluster, papers DESC;
