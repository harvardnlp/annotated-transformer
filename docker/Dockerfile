FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

ARG UID
ARG USER
ARG HOME_DIR

RUN \
  apt update && \
  apt -y install sudo vim

RUN \
  pip uninstall -y typing_extensions && \
  pip install typing_extensions==4.11.0 && \
  pip install portalocker>=2.0.0 && \
  pip install notebook

RUN \
  mkdir -p /home && \
  useradd -u $UID -g users -c Container -s /bin/bash --create-home --home-dir $HOME_DIR $USER && \
  usermod -a -G sudo $USER && \
  echo "$USER ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

USER $USER
WORKDIR $HOME_DIR

COPY --chown=$USER files/.bashrc ./
ADD --chown=$USER files/.jupyter ./.jupyter
