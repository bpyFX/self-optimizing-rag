# Installing Lumina

Lumina ships as a single static binary. Installation takes about three minutes on a fresh Linux host.

## System Requirements

- Linux kernel 4.18 or newer
- 4 GB of RAM minimum, 16 GB recommended for production
- 10 GB of disk space for the binary and metadata
- A separate volume for log storage (size depends on retention)

## Installation Steps

1. Download the latest binary from releases.lumina.dev
2. Move it to /usr/local/bin/lumina and make it executable
3. Create the configuration directory at /etc/lumina
4. Write a config file at /etc/lumina/config.toml
5. Start Lumina with `lumina serve --config /etc/lumina/config.toml`

By default, Lumina listens on port 8484 for the HTTP ingest API and port 8485 for the query API. These ports are configurable in the config file.

## Verifying the Install

Send a test log line:

```
curl -X POST http://localhost:8484/ingest \
  -H 'Content-Type: application/json' \
  -d '{"timestamp": "2026-01-01T00:00:00Z", "level": "info", "message": "hello"}'
```

Then query it back via LumQL on port 8485. If you see your log line in the response, Lumina is working correctly.
