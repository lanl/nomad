# A CPU-only Nomad base for the distributed build integration test.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim@sha256:531f855bda2c73cd6ef67d56b733b357cea384185b3022bd09f05e002cd144ca
ENV UV_NATIVE_TLS=true UV_TORCH_BACKEND=cpu UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 NOMAD_CACHE=/var/cache/nomad
WORKDIR /opt/nomad
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv pip install --system -r pyproject.toml
COPY test/oci/fixture ./fixture
COPY src/nomad ./src/nomad
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv build --no-sources --wheel && uv pip install --system --no-deps dist/*.whl ./fixture
ENV UV_FIND_LINKS=/opt/nomad/dist
