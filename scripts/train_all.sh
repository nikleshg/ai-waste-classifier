#!/bin/sh
# Every run behind the numbers in the README.
set -e
for seed in 0 1 2; do python -m wastenet.train --split grouped --seed $seed; done
for seed in 0 1 2; do python -m wastenet.train --split random --seed $seed; done
python -m wastenet.train --split grouped --seed 0 --warmup-epochs 10 --epochs 0
for seed in 0 1 2; do python -m wastenet.train --split grouped --seed $seed --realwaste; done
