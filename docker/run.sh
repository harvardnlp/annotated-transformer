#!/usr/bin/env bash

set -e
image="pytorch/pytorch"
tag="2.3.0-cuda12.1-cudnn8-runtime"
full_image="${image}:${tag}"
docker pull "${full_image}"

docker build \
  --build-arg UID="${UID}" \
  --build-arg USER="${USER}" \
  --build-arg HOME_DIR="${HOME}" \
  --network host \
  -t "run-${image}:latest" .

nvidia-docker run \
  -it \
  --rm \
  --privileged \
  --network host \
  --log-driver=syslog \
  --cap-add=sys_nice \
  -e DISPLAY="${DISPLAY}" \
  -v "${HOME}"/.Xauthority:"${HOME}"/.Xauthority \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "${HOME}"/:"${HOME}"/host \
  -v /mnt/:/mnt/ \
  -v /media/:/media/ \
  -v /dev/:/dev/ \
  --name "pytorch-2.3.0" \
  "run-${image}:latest" \
  /bin/bash
