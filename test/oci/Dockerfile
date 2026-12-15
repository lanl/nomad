# A CPU-only Nomad base for the distributed build integration test.
FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /uvx /bin/
ENV UV_SYSTEM_CERTS=1 UV_TORCH_BACKEND=cpu \
    UV_CACHE_DIR=/var/cache/packages UV_LINK_MODE=symlink \
    UV_PREVIEW_FEATURES=content-addressed-cache UV_VENV_RELOCATABLE=1 \
    PYTHONDONTWRITEBYTECODE=1 NOMAD_CACHE=/var/cache/nomad
WORKDIR /opt/nomad
COPY pyproject.toml README.md ./
RUN --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv pip install --system -r pyproject.toml 'numpy>=2.4' \
    && rm -rf "${UV_CACHE_DIR:?}/files-v0"
COPY test/oci/fixture ./fixture
COPY src/nomad ./src/nomad
RUN --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv build --no-sources --wheel && uv pip install --system --no-deps dist/*.whl ./fixture \
    && rm -rf "${UV_CACHE_DIR:?}/files-v0"
ENV UV_FIND_LINKS=/opt/nomad/dist
