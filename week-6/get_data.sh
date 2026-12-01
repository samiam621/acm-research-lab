#!/bin/sh
# downloads the authors' religion dataset (Christianity vs Atheism web pages) into week-6/data/ (not committed)
set -e
cd "$(dirname "$0")"
mkdir -p data
curl -sL -o data/religion_dataset.tar.gz https://github.com/marcotcr/lime-experiments/raw/master/religion_dataset.tar.gz
tar -xzf data/religion_dataset.tar.gz -C data
ls data/atheism | wc -l; ls data/christianity | wc -l
