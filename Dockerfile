FROM nvcr.io/nvidia/pytorch:25.10-py3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      git \
      cmake \
      libgl1 \
      libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/ML/Clipasso/CLIPasso
COPY ML/Clipasso/CLIPasso /workspace/ML/Clipasso/CLIPasso

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/workspace/ML/Clipasso/CLIPasso \
    XDG_CACHE_HOME=/workspace/ML/Clipasso/CLIPasso/.cache \
    PYTHONPATH=/workspace/ML/Clipasso/CLIPasso

RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install -r requirements.docker.txt

RUN bash docker/install_diffvg.sh
RUN python docker/prefetch_models.py

EXPOSE 8888
CMD ["bash"]
