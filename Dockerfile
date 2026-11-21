# syntax=docker/dockerfile:1

# ---------- Build stage ----------
FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        build-essential \
        cmake \
        pkg-config \
        libssl-dev \
    && rm -rf /var/lib/apt/lists/*

ARG RUST_VERSION=1.83.0
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain ${RUST_VERSION} \
    && rustup component add rustfmt clippy

WORKDIR /src

# Cache dependencies before copying the full source tree.
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY cxx ./cxx
COPY include ./include
COPY cxx/CMakeLists.txt ./cxx/CMakeLists.txt

RUN cargo build --release --locked -p novium-virt-cli

# ---------- Runtime stage ----------
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libssl3 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 nve \
    && useradd --system --uid 10001 --gid nve --no-create-home --shell /usr/sbin/nologin nve \
    && mkdir -p /opt/nve/models /opt/nve/data \
    && chown -R nve:nve /opt/nve

COPY --from=builder /src/target/release/nve /usr/local/bin/nve

USER nve:nve
WORKDIR /opt/nve

# HTTP API. The NVP1 binary listener uses the following port (NVE_BINARY_ADDR).
EXPOSE 8080 8081

ENV NVE_ADDR=0.0.0.0:8080 \
    NVE_MODEL=/opt/nve/models/model.gguf \
    NVE_MAX_BATCH=32 \
    NVE_BINARY_ADDR=0.0.0.0:8081 \
    RUST_LOG=info

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/ready > /dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/nve"]
CMD ["serve"]
