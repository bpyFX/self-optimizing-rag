# LumQL Query Language

LumQL is Lumina's query language. It is intentionally similar to SQL but adds first-class support for time-series operations.

## Basic Syntax

A LumQL query has three required clauses: SELECT, FROM, and a time range.

```
SELECT level, count(*) AS n
FROM logs
WHERE timestamp BETWEEN now() - 1h AND now()
GROUP BY level
```

## Time-Bucket Functions

The `bucket()` function rounds timestamps down to a fixed interval. This is the most common way to aggregate log data over time.

```
SELECT bucket(timestamp, '5m') AS t, count(*) AS n
FROM logs
GROUP BY t
ORDER BY t
```

Valid bucket sizes are seconds (1s), minutes (1m), hours (1h), and days (1d).

## Percentile Functions

LumQL provides `p50`, `p90`, `p95`, and `p99` aggregation functions for latency analysis. These are computed using a t-digest algorithm and are exact within 0.1 percent.

```
SELECT p99(duration_ms) AS p99_latency
FROM logs
WHERE service = 'api'
```

## Limitations

LumQL does not support JOIN operations across collections. If you need to correlate logs from multiple sources, ingest them into a single collection with a discriminator field.
