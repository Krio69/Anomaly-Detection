#!/bin/bash
set -e

docker build -t anomalydetection -f ../docker/Dockerfile-MediaPipeSkeleton .
