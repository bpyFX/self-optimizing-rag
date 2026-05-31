# Lumina Overview

Lumina is a self-hosted log analytics platform designed for engineering teams that want full control over their observability stack. It ingests structured logs over HTTP, indexes them in a columnar store, and provides a SQL-like query language called LumQL.

## Key Features

- **Self-hosted by default**: Lumina runs on your own infrastructure. There is no cloud version. All data stays within your network perimeter.
- **Columnar storage**: Lumina uses a custom columnar format optimized for time-series log data. Compression ratios typically reach 10x to 20x compared to raw JSON.
- **LumQL query language**: SQL-inspired syntax with built-in time-bucket and percentile functions. Queries against billions of rows typically return in under two seconds.
- **Zero external dependencies**: Lumina ships as a single static binary. No PostgreSQL, no Redis, no Kafka. The only requirement is a Linux host with at least 4 GB of RAM.

## Licensing

Lumina is released under the Apache 2.0 license. Commercial support contracts are available through Lumina Labs, the company that maintains the project.
