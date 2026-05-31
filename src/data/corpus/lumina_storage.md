# Lumina Storage Internals

Lumina stores logs in a custom columnar format called LCF (Lumina Columnar Format). Understanding LCF helps with capacity planning and tuning.

## Columnar Layout

Each log field is stored in its own column file. When a query reads only a subset of fields, Lumina reads only those column files from disk. This typically reduces I/O by an order of magnitude compared to row-oriented formats.

## Compression

LCF uses Zstandard compression with a default level of 3. Compression ratios depend on the data:

- Highly repetitive fields like `level` or `service`: 30x to 50x
- Free-text fields like `message`: 5x to 10x
- Numeric fields like `duration_ms`: 8x to 15x

The overall ratio across a typical log corpus is between 10x and 20x.

## Retention

Logs are stored in segments of 1 GB each. Lumina deletes segments older than the configured retention period. The default retention is 30 days. To change it, set `retention_days` in the config file.

## Tiered Storage

Lumina supports tiered storage where older segments are moved to cheaper object storage like S3. Once moved, queries against tiered segments are slower (typically 5x to 10x) but the segments cost much less to retain. Tiered storage is configured per-collection.
