#!/bin/bash 
set -e

docker run --rm -it \
	-v $(pwd)/..:/app \
	media-pipeline \
	bash
