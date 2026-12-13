#!/usr/bin/env bash
# GitHub-hosted Ubuntu runners also configure unrelated third-party feeds.
# Keep the image's Ubuntu mirrors, signature checks and retry settings.
set -euo pipefail

sources=/etc/apt/sources.list.d/ubuntu.sources
if [[ ! -s "$sources" ]]; then
    echo "Expected the GitHub Ubuntu runner's package sources at $sources" >&2
    exit 1
fi

apt=(sudo apt-get -o "Dir::Etc::sourcelist=$sources" -o Dir::Etc::sourceparts=-)
"${apt[@]}" update --error-on=any
"${apt[@]}" install -y --no-install-recommends ffmpeg libsndfile1
ffmpeg -version | sed -n '1p'
ffprobe -version | sed -n '1p'
