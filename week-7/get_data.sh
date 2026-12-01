#!/bin/sh
# Downloads the Books and DVD reviews (Blitzer et al. 2007, processed_acl format) into week-7/data/ (not committed).
# The original JHU link is down; this is a Hugging Face mirror of the same files.
set -e
cd "$(dirname "$0")"
for dom in books dvd; do
  mkdir -p data/$dom
  for pol in positive negative; do
    curl -sfL -o data/$dom/$pol.review "https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/main/$dom/$pol.review"
  done
  wc -l data/$dom/*.review
done
