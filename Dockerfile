# CalibAnything (ICRA 2024) - target-less LiDAR-camera extrinsic calibration with
# Segment Anything masks. CPU-only C++ (PCL 1.10, OpenCV 4, Eigen 3, jsoncpp).
#
# Build:   docker build -t osrr/opencalib__calibanything:demo .
#          (downloads the authors' processed sample data, 59 MB zip from Google Drive,
#           with SAM masks already computed; set --build-arg FETCH_DATA=0 to skip and
#           mount your own data folder at /data instead)
#
# Run the headless demo (bundled KITTI + nuScenes examples, then KITTI with
# perturbed initial extrinsics; prints "[demo] RESULT: PASS|FAIL"):
#          docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/opencalib__calibanything:demo
#
# Keep the projection images / extrinsic.txt of every run:
#          docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v "$PWD/out":/out \
#              -e DEMO_OUT=/out osrr/opencalib__calibanything:demo
#
# Calibrate your own data (folder layout as in README.md, masks from SAM):
#          docker run --rm -v /path/to/my_data:/mydata -w /tmp osrr/opencalib__calibanything:demo \
#              run_lidar2camera /mydata/calib.json
#
# Environment for the demo: DEMO_PERTURB_RUNS (default 5), DEMO_ROT_DEG (3),
# DEMO_TRANS_M (0.1), DEMO_SEED (0), DEMO_OUT (default: a temporary directory).

FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ca-certificates curl unzip \
        libpcl-dev libopencv-dev libeigen3-dev libjsoncpp-dev libboost-system-dev \
        python3 python3-numpy python3-opencv \
    && rm -rf /var/lib/apt/lists/*

COPY CMakeLists.txt README.md processed_mask.py /calibanything/
COPY include /calibanything/include
COPY src /calibanything/src
COPY docker /calibanything/docker
WORKDIR /calibanything

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PROJECT_INCLUDE=/calibanything/docker/compat.cmake \
    && cmake --build build -j3 \
    && ln -s /calibanything/bin/run_lidar2camera /usr/local/bin/run_lidar2camera

# Authors' processed sample data (README "Run Example"): 5 KITTI odometry frames and
# 10 nuScenes frames with images, PCD clouds, SAM masks and processed masks.
ARG FETCH_DATA=1
ARG DATA_SHA256=66cbcfd4ef423a6724835a6496949346a600e7f9fad3012c229073050e5452c9
RUN mkdir -p /data && if [ "$FETCH_DATA" = "1" ]; then \
        curl -fsSL -o /tmp/calibanything_data.zip \
          "https://drive.usercontent.google.com/download?id=1OCtbIGilLOBnHzY5VNHqRZzbxXj3xiXc&export=download&confirm=t" \
        && echo "$DATA_SHA256  /tmp/calibanything_data.zip" | sha256sum -c - \
        && unzip -q /tmp/calibanything_data.zip -d /tmp/calibanything_data \
        && mv /tmp/calibanything_data/data/* /data/ \
        && rm -rf /tmp/calibanything_data /tmp/calibanything_data.zip; \
    fi

RUN useradd -m -u 1000 calib
USER calib
ENV DATA_ROOT=/data
CMD ["bash", "/calibanything/docker/run_demo.sh"]
