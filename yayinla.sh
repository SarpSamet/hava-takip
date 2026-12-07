#!/usr/bin/env bash
set -euo pipefail

cd site

if [ -z "$(git status --porcelain)" ]; then
  echo "Değişiklik yok, yayın atlandı."
  exit 0
fi

git config user.name "HavaTakip Bot"
git config user.email "bot@hava-takip.local"

GECICI="yayin-yeni-$$"
git checkout --orphan "$GECICI"
git add -A
git commit -q -m "Otomatik harita güncelleme"
git branch -M "$GECICI" yayin
git push -q --force origin yayin
echo "yayin dalı güncellendi."
