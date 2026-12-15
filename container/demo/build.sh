#!/usr/bin/env bash
# Build locally by default. Pass a full image URI to publish the merged image.
set -eo pipefail
destination=${1:-docker://nomad-demo:latest}
bake=$(mktemp -d)
trap 'rm -rf "$bake"' EXIT
nomad=(uv run --frozen --inexact --extra oci nomad build)
build_args=()
bake_args=()
if [[ -n "${NOMAD_CA_CERT_PATH:-}" ]]; then
    NOMAD_CA_CERT_PATH=$(realpath "$NOMAD_CA_CERT_PATH")
    secret="id=nomad_build_ca,src=$NOMAD_CA_CERT_PATH"
    build_args+=(--secret "$secret")
    bake_args+=(--set "*.secrets=$secret")
fi

cd "$(dirname "$0")/../.."
docker buildx build --load "${build_args[@]}" -t nomad:base .
docker buildx build --load "${build_args[@]}" -f container/demo/Dockerfile -t nomad-demo:base .

"${nomad[@]}" prepare-bake container/demo/nomad.yml \
    --base-image docker://nomad-demo:base --repository nomad-demo --output "$bake"
(cd "$bake" && docker buildx bake --load "${bake_args[@]}")

sources=()
for dir in "$bake"/env-*; do
    target=${dir##*/}
    image="docker://nomad-demo:models-${target#env-}"
    echo "Adding weights to $target"
    "${nomad[@]}" add-weights --src-image "docker://nomad-demo:$target" --dst-image "$image"
    sources+=(--src-image "$image")
done
"${nomad[@]}" merge "${sources[@]}" --dst-image "$destination"
echo "Built $destination"
