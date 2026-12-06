#!/usr/bin/env python3
"""Hafif ön kontrol (yalnızca standart kütüphane, ağır kurulum gerektirmez).

Hangi model için yayında olmayan YENİ veri var? Cevabı GITHUB_OUTPUT'a yazar:
    gfs=true|false
    ecmwf=true|false
Böylece zamanlanmış çalıştırmaların çoğu, kütüphane kurmadan ~15 saniyede biter
(Actions dakikası harcanmaz) ve yalnızca gerçekten yeni veri varsa harita üretilir.
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

ADIMLAR = list(range(6, 193, 6))
SITE = "site"
GFS_KOK = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
ECMWF_KAYNAKLAR = [
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "https://storage.googleapis.com/ecmwf-open-data",
]


def var_mi(url):
    try:
        istek = urllib.request.Request(url, method="GET", headers={"User-Agent": "HavaTakipBot/2.1"})
        with urllib.request.urlopen(istek, timeout=15) as yanit:
            return yanit.status == 200
    except Exception:
        return False


def gfs_idx(run, step):
    t, h = run.strftime("%Y%m%d"), run.strftime("%H")
    return f"{GFS_KOK}/gfs.{t}/{h}/atmos/gfs.t{h}z.pgrb2.0p25.f{step:03d}.idx"


def ecmwf_idx(kok, run, step):
    t, h = run.strftime("%Y%m%d"), run.strftime("%H")
    return f"{kok}/{t}/{h}z/ifs/0p25/oper/{t}{h}0000-{step}h-oper-fc.index"


def en_son_gfs():
    simdi = datetime.now(timezone.utc)
    aday = simdi.replace(hour=(simdi.hour // 6) * 6, minute=0, second=0, microsecond=0)
    for _ in range(8):
        if var_mi(gfs_idx(aday, 6)):
            return aday, lambda s, a=aday: gfs_idx(a, s)
        aday -= timedelta(hours=6)
    return None, None


def en_son_ecmwf():
    simdi = datetime.now(timezone.utc)
    aday = simdi.replace(hour=(simdi.hour // 12) * 12, minute=0, second=0, microsecond=0)
    for _ in range(6):
        for kok in ECMWF_KAYNAKLAR:
            for adim in (6, 0, 12):
                if var_mi(ecmwf_idx(kok, aday, adim)):
                    return aday, lambda s, a=aday, k=kok: ecmwf_idx(k, a, s)
        aday -= timedelta(hours=12)
    return None, None


def yayinlanan_adimlar(model, run_iso):
    yol = os.path.join(SITE, "data", f"{model}_meta.json")
    try:
        with open(yol, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return set()
    if meta.get("run_iso") != run_iso:
        return set()
    # Durum dosyası yoksa devam edilemez; harita üretici baştan başlayacaktır
    if not os.path.exists(os.path.join(SITE, ".state", f"{model}_state.npz")):
        return set()
    return set(meta.get("adimlar", []))


def kontrol(model):
    run, idx_url = en_son_gfs() if model == "gfs" else en_son_ecmwf()
    if run is None:
        print(f"[{model.upper()}] kaynakta çalıştırma bulunamadı -> atla")
        return False
    eksik = [s for s in ADIMLAR if s not in yayinlanan_adimlar(model, run.isoformat())]
    if not eksik:
        print(f"[{model.upper()}] {run:%Y-%m-%d %HZ}: 32/32 adım yayında -> atla")
        return False
    hazir = var_mi(idx_url(eksik[0]))
    print(f"[{model.upper()}] {run:%Y-%m-%d %HZ}: {len(ADIMLAR) - len(eksik)}/32 yayında, "
          f"sıradaki +{eksik[0]}s kaynakta {'HAZIR -> üret' if hazir else 'henüz yok -> atla'}")
    return hazir


def main():
    istenen = sys.argv[1:] or ["gfs", "ecmwf"]
    sonuc = {m: (kontrol(m) if m in istenen else False) for m in ("gfs", "ecmwf")}
    cikti = os.environ.get("GITHUB_OUTPUT")
    satirlar = [f"{m}={'true' if v else 'false'}" for m, v in sonuc.items()]
    if cikti:
        with open(cikti, "a", encoding="utf-8") as f:
            f.write("\n".join(satirlar) + "\n")
    print("Sonuç:", ", ".join(satirlar))


if __name__ == "__main__":
    main()
