#!/bin/sh
# Launch the shared-kernel live WebGPU browser visualizer server.
# Honors PORT (default 8080) and HOST (default 127.0.0.1).
set -eu
exec node src/server.js "$@"
