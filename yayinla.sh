#!/usr/bin/env bash
# site/ klasörünü 'yayin' dalına gönderir. Cloudflare bu dalı izler ve otomatik yayına alır.
# Dal her seferinde TEK commit'e indirilir (geçmiş birikmez, depo şişmez); yalnızca yeni/değişen
# dosyalar ağdan gider (daha önce yayındakiler zaten sunucuda olduğu için tekrar yüklenmez).
set -euo pipefail
cd site
git config user.name "HavaTakip Bot"
git config user.email "actions@github.com"
git add -A
if git diff --cached --quiet; then
  echo "Yayınlanacak değişiklik yok."
  exit 0
fi
if git rev-parse -q --verify HEAD >/dev/null 2>&1; then
  git checkout -q --orphan yayin-yeni   # geçmişi at: tek commit
fi
git add -A
git commit -q -m "Otomatik harita güncelleme"
git push --force origin HEAD:refs/heads/yayin
echo "yayin dalı güncellendi."
