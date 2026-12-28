#!/bin/sh
# TrashNet (MIT) for training; RealWaste (CC BY 4.0) for the cross-dataset test.
set -e
mkdir -p data/trashnet data/realwaste
curl -fL -o data/trashnet/trashnet.zip \
  https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip
unzip -qo data/trashnet/trashnet.zip -d data/trashnet -x '__MACOSX/*'
rm -rf data/trashnet/images && mv data/trashnet/dataset-resized data/trashnet/images
curl -fL -o data/realwaste.zip https://archive.ics.uci.edu/static/public/908/realwaste.zip
unzip -qo data/realwaste.zip -d data/realwaste
