# Multi-stage minimal, non-root Dockerfile for running `mimo-voice` as a sandboxed stdio MCP server.
FROM rust:1.88-slim-bookworm AS builder

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /usr/sbin/nologin appuser \
    && mkdir -p /workspace \
    && chown appuser:appuser /workspace

COPY --from=builder /app/target/release/mimo-voice /usr/local/bin/mimo-voice

USER appuser
WORKDIR /workspace

CMD ["mimo-voice", "mcp", "--workspace", "/workspace"]
