#!/usr/bin/env bash
# Checks an image of the layout service: for each of its models, starts a container and sends
# it a PDF (smoke_test.py).
#
#   deploy/docker/test_image.sh grobid-layout                    # every model of the image
#   deploy/docker/test_image.sh grobid-layout PP-DocLayoutV3     # these models
#   DOCKER_RUN_OPTIONS="--gpus all" deploy/docker/test_image.sh grobid-layout:gpu
#
# PORT is the port of this machine the containers are given (8080), TIMEOUT the seconds a
# model has to load and to answer (300).
set -euo pipefail

image=${1:?usage: test_image.sh IMAGE [MODEL...]}
shift
here=$(cd "$(dirname "$0")" && pwd)
port=${PORT:-8080}
options=${DOCKER_RUN_OPTIONS:-}
container=grobid-layout-test
log=$(mktemp)
trap 'docker rm -f "$container" > /dev/null 2>&1 || true; rm -f "$log"' EXIT

# shellcheck disable=SC2086
models=${*:-$(docker run --rm $options --entrypoint ls "$image" /model)}
for model in $models; do
  docker rm -f "$container" > /dev/null 2>&1 || true
  # PP-DocLayout-L is what a container runs when no model is named, and it is run that way
  named="-e GROBID_LAYOUT_MODEL=$model"
  if [ "$model" = PP-DocLayout-L ]; then named=""; fi
  # shellcheck disable=SC2086
  docker run -d --name "$container" -p "$port:8080" $options $named "$image" > /dev/null
  echo "== $model"
  if ! python3 "$here/smoke_test.py" --url "http://localhost:$port" --model "$model" \
      --timeout "${TIMEOUT:-300}" 2>&1 | tee "$log"; then
    docker logs "$container" 2>&1 | tail -n 30
    if [ "${GITHUB_ACTIONS:-}" = true ]; then
      echo "::error title=$model in $image::$(tail -n 5 "$log" | tr '\n' ' ') --" \
        "$(docker logs "$container" 2>&1 | tail -n 15 | tr '\n' ' ')"
    fi
    exit 1
  fi
  if [ "${GITHUB_ACTIONS:-}" = true ]; then
    echo "::notice title=$model in $image on $(uname -m)::$(grep -m1 '^regions' "$log" | cut -c1-200)"
  fi
done
echo "The models of $image answer: $(echo $models)"
