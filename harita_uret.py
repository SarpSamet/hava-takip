import os
import sys
import json
import time
import shutil
import argparse
import tempfile
from datetime import datetime, timedelta, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed

import requests
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from shapely.geometry import box
import eccodes

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature

sys.stdout.reconfigure(line_buffering=True)
eccodes.codes_grib_multi_support_on()

# --- AYARLAR ---
ADIMLAR = list(range(6, 193, 6))  # 6h - 192h (6 saatlik adımlar, 32 harita)
CIKTI_KOK = "site"
GFS_AWS_KOK = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
ECMWF_AWS_KOK = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
ECMWF_GCS_KOK = "https://storage.googleapis.com/ecmwf-open-data"
ECMWF_AZURE_KOK = "https://ai4edataeuwest.blob.core.windows.net/ecmwf"
ECMWF_RESMI_KOK = "https://data.ecmwf.int/forecasts"
ECMWF_KAYNAKLAR = [ECMWF_AWS_KOK, ECMWF_GCS_KOK, ECMWF_AZURE_KOK, ECMWF_RESMI_KOK]
ECMWF_KOK = ECMWF_AWS_KOK  # en_son_ecmwf_calistirmasini_bul() gerçek değeri atar
DPI_AYAR = 180

TUM_BOLGELER = ["turkiye", "avrupa_lcc", "avrupa"]
BOLGELER = [b for b in os.environ.get("BOLGELER", ",".join(TUM_BOLGELER)).split(",") if b in TUM_BOLGELER] or TUM_BOLGELER
ZORLA = os.environ.get("ZORLA") == "1"

MODEL_BASLIK = {
    "gfs": "GFS 0.25°",
    "ecmwf": "ECMWF 0.25°",
}

AYLAR = {
    1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
    7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara",
}
GUNLER = {0: "Pzt", 1: "Sal", 2: "Çar", 3: "Per", 4: "Cum", 5: "Cmt", 6: "Paz"}

TR_SEHIRLER = [
    (41.67, 26.55), (41.01, 28.97), (40.76, 29.94), (40.18, 29.06),
    (39.65, 27.88), (38.42, 27.14), (37.77, 29.08), (38.75, 30.54),
    (39.77, 30.52), (40.73, 31.61), (41.45, 31.79), (41.38, 33.78),
    (39.93, 32.85), (40.55, 34.95), (41.29, 36.33), (40.98, 37.88),
    (41.00, 39.72), (41.02, 40.52), (41.18, 41.82), (37.87, 32.48),
    (36.89, 30.71), (36.80, 34.63), (37.00, 35.32), (38.73, 35.48),
    (39.75, 37.02), (39.75, 39.49), (38.35, 38.31), (38.67, 39.22),
    (37.58, 36.93), (37.06, 37.38), (37.16, 38.79), (37.91, 40.23),
    (39.90, 41.27), (40.60, 43.09), (39.72, 43.05), (38.50, 43.38),
    (37.57, 43.74),
]

GLOBAL_LATS = np.linspace(-90.0, 90.0, 721, dtype=np.float32)
GLOBAL_LONS = np.linspace(-180.0, 179.75, 1440, dtype=np.float32)
EU_LAT_MASK = (GLOBAL_LATS >= 20.0) & (GLOBAL_LATS <= 78.0)
EU_LON_MASK = (GLOBAL_LONS >= -60.0) & (GLOBAL_LONS <= 70.0)
EU_LATS = GLOBAL_LATS[EU_LAT_MASK]
EU_LONS = GLOBAL_LONS[EU_LON_MASK]

BOLGE_CACHE = {}


def grib_oku(ham_veri, hedef_param_no=None):
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(ham_veri)
        yol = tf.name
    try:
        with open(yol, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    if hedef_param_no is not None:
                        if eccodes.codes_get(gid, "parameterNumber") != hedef_param_no:
                            continue
                    ni = eccodes.codes_get(gid, "Ni")
                    nj = eccodes.codes_get(gid, "Nj")
                    if nj != 721 or ni != 1440:
                        continue
                    vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                    if eccodes.codes_get(gid, "bitmapPresent") == 1:
                        mv = eccodes.codes_get(gid, "missingValue")
                        vals[vals == mv] = np.nan

                    lon0 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                    di = eccodes.codes_get(gid, "iDirectionIncrementInDegrees")
                    if eccodes.codes_get(gid, "iScansNegatively") == 1:
                        di = -di
                    lonlar = ((lon0 + np.arange(ni) * di + 180.0) % 360.0) - 180.0
                    sira = np.argsort(lonlar, kind="stable")
                    vals = vals[:, sira]

                    lat0 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                    lat1 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
                    if lat0 > lat1:
                        vals = vals[::-1, :]

                    return vals[np.ix_(EU_LAT_MASK, EU_LON_MASK)].copy()
                finally:
                    eccodes.codes_release(gid)
    finally:
        if os.path.exists(yol):
            os.remove(yol)
    return None


def _url_hazir_mi(oturum, url):
    for _ in range(3):
        try:
            r = oturum.get(url, headers={"Range": "bytes=0-64"}, timeout=15)
            code = r.status_code
            r.close()
            if code in (200, 206):
                return True
            if code in (403, 404):
                return False
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def termal_kar_maskesi(t2m, t850):
    """Yüksek rakımlı İç Anadolu dahil sıcaklık tabanlı kar olasılık maskesi."""
    return (
        ((t2m <= 0.5) & (t850 <= 1.5))
        | ((t2m <= 1.8) & (t850 <= -1.0))
    ).astype(np.float32)


# --- GFS VERİ İNDİRME ---
def en_son_gfs_calistirmasini_bul(oturum):
    simdi = datetime.now(timezone.utc)
    en_yakin_saat = (simdi.hour // 6) * 6
    aday = simdi.replace(hour=en_yakin_saat, minute=0, second=0, microsecond=0)
    for _ in range(8):
        tarih_str = aday.strftime("%Y%m%d")
        saat_str = aday.strftime("%H")
        test_url = f"{GFS_AWS_KOK}/gfs.{tarih_str}/{saat_str}/atmos/gfs.t{saat_str}z.pgrb2.0p25.f006.idx"
        if _url_hazir_mi(oturum, test_url):
            return aday
        aday -= timedelta(hours=6)
    raise RuntimeError("Güncel GFS verisi bulunamadı.")


def idx_cozumle(idx_metin):
    satirlar = []
    for satir in idx_metin.strip().splitlines():
        p = satir.split(":")
        if len(p) >= 6:
            satirlar.append({
                "offset": int(p[1]),
                "var": p[3],
                "level": p[4],
                "ftime": p[5],
            })
    return satirlar


def aralik_bul(satirlar, idx_i):
    baslangic = satirlar[idx_i]["offset"]
    bitis = ""
    for j in range(idx_i + 1, len(satirlar)):
        if satirlar[j]["offset"] > baslangic:
            bitis = str(satirlar[j]["offset"] - 1)
            break
    return baslangic, bitis


def gfs_adim_indir(oturum, run_dt, step):
    tarih_str = run_dt.strftime("%Y%m%d")
    saat_str = run_dt.strftime("%H")
    grib_url = f"{GFS_AWS_KOK}/gfs.{tarih_str}/{saat_str}/atmos/gfs.t{saat_str}z.pgrb2.0p25.f{step:03d}"
    idx_url = grib_url + ".idx"

    r_idx = None
    for _ in range(3):
        try:
            r = oturum.get(idx_url, timeout=25)
            if r.status_code == 200:
                r_idx = r
                break
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(1)
    if r_idx is None:
        return None
    satirlar = idx_cozumle(r_idx.text)

    apcp_etiket = f"{step - 6}-{step} hour acc"
    hedefler = {
        "z500":  lambda s: s["var"] == "HGT" and s["level"] == "500 mb",
        "prmsl": lambda s: s["var"] == "PRMSL" and s["level"] == "mean sea level",
        "t2m":   lambda s: s["var"] == "TMP" and s["level"] == "2 m above ground",
        "t850":  lambda s: s["var"] == "TMP" and s["level"] == "850 mb",
        "t500":  lambda s: s["var"] == "TMP" and s["level"] == "500 mb",
        "u10":   lambda s: s["var"] == "UGRD" and s["level"] == "10 m above ground",
        "v10":   lambda s: s["var"] == "VGRD" and s["level"] == "10 m above ground",
        "snod":  lambda s: s["var"] == "SNOD" and s["level"] == "surface",
        "apcp6": lambda s: s["var"] == "APCP" and s["level"] == "surface" and apcp_etiket in s["ftime"],
        "csnow": lambda s: s["var"] == "CSNOW" and s["level"] == "surface",
    }

    indirme_onbellek = {}
    veriler = {}
    for anahtar, kosul in hedefler.items():
        eslesen = [i for i, s in enumerate(satirlar) if kosul(s)]
        if not eslesen and anahtar == "apcp6":
            eslesen = [i for i, s in enumerate(satirlar) if s["var"] == "APCP" and s["level"] == "surface"]
        if not eslesen:
            continue

        bas, bit = aralik_bul(satirlar, eslesen[0])
        aralik_kodu = f"{bas}-{bit}"
        if aralik_kodu not in indirme_onbellek:
            for _ in range(3):
                try:
                    rr = oturum.get(grib_url, headers={"Range": f"bytes={aralik_kodu}"}, timeout=30)
                    if rr.status_code in (200, 206):
                        indirme_onbellek[aralik_kodu] = rr.content
                        break
                except requests.RequestException:
                    time.sleep(1)

        if aralik_kodu in indirme_onbellek:
            pno = 2 if anahtar == "u10" else (3 if anahtar == "v10" else None)
            arr = grib_oku(indirme_onbellek[aralik_kodu], hedef_param_no=pno)
            if arr is not None:
                veriler[anahtar] = arr

    eksik_zorunlu = [k for k in ("z500", "prmsl", "t2m", "t850", "t500") if k not in veriler]
    if eksik_zorunlu:
        print(f"[GFS] +{step}h eksik parametreler: {', '.join(eksik_zorunlu)}")
        return None

    veriler["z500"] = veriler["z500"] / 10.0
    veriler["prmsl"] = veriler["prmsl"] / 100.0
    veriler["t2m"] = veriler["t2m"] - 273.15
    veriler["t850"] = veriler["t850"] - 273.15
    veriler["t500"] = veriler["t500"] - 273.15
    veriler["snod"] = np.clip(np.nan_to_num(veriler.get("snod", np.zeros_like(veriler["t2m"])), nan=0.0) * 100.0, 0, 500)
    veriler["apcp6"] = np.clip(np.nan_to_num(veriler.get("apcp6", np.zeros_like(veriler["t2m"])), nan=0.0), 0, 500)

    if "csnow" in veriler:
        veriler["snow_mask"] = np.clip(np.nan_to_num(veriler["csnow"], nan=0.0), 0, 1).astype(np.float32)
    else:
        veriler["snow_mask"] = termal_kar_maskesi(veriler["t2m"], veriler["t850"])

    if "u10" in veriler and "v10" in veriler:
        veriler["wspd10"] = np.hypot(veriler["u10"], veriler["v10"]) * 3.6
    else:
        veriler["u10"] = np.zeros_like(veriler["t2m"])
        veriler["v10"] = np.zeros_like(veriler["t2m"])
        veriler["wspd10"] = np.zeros_like(veriler["t2m"])

    return veriler


# --- ECMWF 0.25° VERİ İNDİRME ---
def en_son_ecmwf_calistirmasini_bul(oturum):
    """Erişilebilen en son ECMWF 00Z/12Z çalıştırmasını (+6h hazır olacak şekilde) bulur."""
    global ECMWF_KOK
    simdi = datetime.now(timezone.utc)
    en_yakin_saat = (simdi.hour // 12) * 12
    aday = simdi.replace(hour=en_yakin_saat, minute=0, second=0, microsecond=0)

    for _ in range(6):
        t = aday.strftime("%Y%m%d")
        h = aday.strftime("%H")
        for kok in ECMWF_KAYNAKLAR:
            url = f"{kok}/{t}/{h}z/ifs/0p25/oper/{t}{h}0000-6h-oper-fc.index"
            if _url_hazir_mi(oturum, url):
                ECMWF_KOK = kok
                print(f"[ECMWF] Eşleşen kaynak: {url}")
                return aday
        aday -= timedelta(hours=12)
    raise RuntimeError("Güncel ECMWF verisi bulunamadı.")


def ecmwf_adim_indir(oturum, run_dt, step):
    tarih_str = run_dt.strftime("%Y%m%d")
    saat_str = run_dt.strftime("%H")
    kaynak_sirasi = [ECMWF_KOK] + [k for k in ECMWF_KAYNAKLAR if k != ECMWF_KOK]

    hedefler = {
        "z500":  lambda k: k.get("param") == "gh" and str(k.get("levelist")) == "500",
        "prmsl": lambda k: k.get("param") == "msl",
        "t2m":   lambda k: k.get("param") == "2t",
        "t850":  lambda k: k.get("param") == "t" and str(k.get("levelist")) == "850",
        "t500":  lambda k: k.get("param") == "t" and str(k.get("levelist")) == "500",
        "u10":   lambda k: k.get("param") == "10u",
        "v10":   lambda k: k.get("param") == "10v",
        "tp":    lambda k: k.get("param") == "tp",
        "ptype": lambda k: k.get("param") == "ptype",
        "snod":  lambda k: k.get("param") in ("sd", "sde"),
    }

    for kok in kaynak_sirasi:
        base = f"{kok}/{tarih_str}/{saat_str}z/ifs/0p25/oper/{tarih_str}{saat_str}0000-{step}h-oper-fc"
        idx_url = base + ".index"
        grib_url = base + ".grib2"

        r_idx = None
        for _ in range(3):
            try:
                r = oturum.get(idx_url, timeout=25)
                if r.status_code == 200:
                    r_idx = r
                    break
                if r.status_code in (403, 404):
                    break
            except requests.RequestException:
                pass
            time.sleep(1)

        if r_idx is None:
            continue

        kayitlar = []
        for satir in r_idx.text.strip().splitlines():
            try:
                kayitlar.append(json.loads(satir))
            except json.JSONDecodeError:
                continue

        veriler = {}
        for anahtar, kosul in hedefler.items():
            eslesen = [k for k in kayitlar if kosul(k)]
            if not eslesen:
                continue
            bas = int(eslesen[0]["_offset"])
            bit = bas + int(eslesen[0]["_length"]) - 1
            for _ in range(3):
                try:
                    rr = oturum.get(grib_url, headers={"Range": f"bytes={bas}-{bit}"}, timeout=30)
                    if rr.status_code in (200, 206):
                        arr = grib_oku(rr.content)
                        if arr is not None:
                            veriler[anahtar] = arr
                            break
                except requests.RequestException:
                    pass
                time.sleep(1)

        eksik_zorunlu = [k for k in ("z500", "prmsl", "t2m", "t850", "t500") if k not in veriler]
        if eksik_zorunlu:
            print(f"[ECMWF] +{step}h eksik parametreler: {', '.join(eksik_zorunlu)} ({grib_url}) -> sonraki ayna deneniyor")
            continue

        veriler["z500"] = veriler["z500"] / 10.0
        veriler["prmsl"] = veriler["prmsl"] / 100.0
        veriler["t2m"] = veriler["t2m"] - 273.15
        veriler["t850"] = veriler["t850"] - 273.15
        veriler["t500"] = veriler["t500"] - 273.15

        veriler["tp_cum"] = np.clip(np.nan_to_num(veriler.get("tp", np.zeros_like(veriler["t2m"])), nan=0.0) * 1000.0, 0, 1500)

        termal_kar = termal_kar_maskesi(veriler["t2m"], veriler["t850"])
        if "ptype" in veriler:
            pt = np.round(np.nan_to_num(veriler["ptype"], nan=0.0))
            # ECMWF GRIB2 ptype: 5=Kar, 6=Islak kar, 7=Karla karışık, 8=Buz paleti
            ptype_kar = np.where(
                np.isin(pt, [5, 6]), 1.0,
                np.where(np.isin(pt, [7, 8]), 0.6, 0.0)
            ).astype(np.float32)
            # ptype == 0 ise (tam o dakikada yağış durmuşsa) termal kuralı kullan
            veriler["snow_mask"] = np.where(pt > 0, ptype_kar, termal_kar).astype(np.float32)
        else:
            veriler["snow_mask"] = termal_kar

        if "snod" in veriler:
            veriler["snod"] = np.clip(np.nan_to_num(veriler["snod"], nan=0.0) * 1000.0, 0, 500)
        else:
            veriler["snod"] = None

        if "u10" in veriler and "v10" in veriler:
            veriler["wspd10"] = np.hypot(veriler["u10"], veriler["v10"]) * 3.6
        else:
            veriler["u10"] = np.zeros_like(veriler["t2m"])
            veriler["v10"] = np.zeros_like(veriler["t2m"])
            veriler["wspd10"] = np.zeros_like(veriler["t2m"])

        return veriler

    return None


# --- HARİTA ALTYAPISI ---
def katman_hazirla(feature, minx, miny, maxx, maxy, proj, is_pc=False):
    kutu = box(minx, miny, maxx, maxy)
    sonuc = []
    for g in feature.geometries():
        if g is None or g.is_empty:
            continue
        gb = g.bounds
        if gb[2] < minx or gb[0] > maxx or gb[3] < miny or gb[1] > maxy:
            continue
        try:
            kesilmis = g.intersection(kutu)
        except Exception:
            try:
                kesilmis = g.buffer(0).intersection(kutu)
            except Exception:
                continue
        if kesilmis.is_empty:
            continue
        if is_pc:
            sonuc.append(kesilmis)
        else:
            try:
                pg = proj.project_geometry(kesilmis, ccrs.PlateCarree())
                if not pg.is_empty:
                    sonuc.append(pg)
            except Exception:
                continue
    return sonuc


def bolgeleri_hazirla():
    print("Harita sınırları ve projeksiyonlar hazırlanıyor...")
    t0 = time.time()

    ayarlar = {
        "turkiye": {
            "proj": ccrs.LambertConformal(central_longitude=35.2, central_latitude=39.2, standard_parallels=(36.0, 42.0)),
            "extent": [24.8, 45.8, 35.0, 42.8],
            "kutu": (21.5, 32.5, 49.0, 45.5),
            "boyut": (10.5, 6.8),
            "olcek": "10m",
            "is_pc": False,
        },
        "avrupa_lcc": {
            "proj": ccrs.LambertConformal(central_longitude=12.0, central_latitude=52.0, standard_parallels=(38.0, 62.0)),
            "extent": [-26, 48, 29, 69],
            "kutu": (-58.0, 20.5, 68.0, 77.5),
            "boyut": (10.5, 7.5),
            "olcek": "50m",
            "is_pc": False,
        },
        "avrupa": {
            "proj": ccrs.PlateCarree(),
            "extent": [-46, 48, 28, 72],
            "kutu": (-48.0, 26.0, 50.0, 74.0),
            "boyut": (10.5, 7.0),
            "olcek": "50m",
            "is_pc": True,
        },
    }

    for kod, a in ayarlar.items():
        if kod not in BOLGELER:
            continue
        proj = a["proj"]
        minx, miny, maxx, maxy = a["kutu"]
        olcek = a["olcek"]

        if kod == "turkiye":
            my = (EU_LATS >= 33.0) & (EU_LATS <= 45.0)
            mx = (EU_LONS >= 22.0) & (EU_LONS <= 48.5)
            lats, lons = EU_LATS[my], EU_LONS[mx]
        else:
            my, mx = None, None
            lats, lons = EU_LATS, EU_LONS

        lon2d, lat2d = np.meshgrid(lons, lats)
        if a["is_pc"]:
            X, Y = lon2d, lat2d
        else:
            pts = proj.transform_points(ccrs.PlateCarree(), lon2d, lat2d)
            X, Y = pts[:, :, 0], pts[:, :, 1]

        b = {
            "proj": proj,
            "extent": a["extent"],
            "boyut": a["boyut"],
            "my": my,
            "mx": mx,
            "lats": lats,
            "lons": lons,
            "X": X,
            "Y": Y,
            "coast": katman_hazirla(cfeature.COASTLINE.with_scale(olcek), minx, miny, maxx, maxy, proj, a["is_pc"]),
            "borders": katman_hazirla(cfeature.BORDERS.with_scale(olcek), minx, miny, maxx, maxy, proj, a["is_pc"]),
            "land": katman_hazirla(cfeature.LAND.with_scale(olcek), minx, miny, maxx, maxy, proj, a["is_pc"]),
            "lakes": [],
            "iller": [],
            "sehir_xy": [],
        }

        if kod == "turkiye":
            b["lakes"] = katman_hazirla(cfeature.LAKES.with_scale("10m"), minx, miny, maxx, maxy, proj, False)
            il_feat = cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none")
            b["iller"] = katman_hazirla(il_feat, minx, miny, maxx, maxy, proj, False)
            for lat, lon in TR_SEHIRLER:
                iy = int(np.argmin(np.abs(lats - lat)))
                ix = int(np.argmin(np.abs(lons - lon)))
                cx, cy = proj.transform_point(lon, lat, ccrs.PlateCarree())
                b["sehir_xy"].append((cx, cy, iy, ix))

        BOLGE_CACHE[kod] = b

    print(f"Harita altyapısı {time.time() - t0:.1f} saniyede hazırlandı.")


# --- RENK SKALALARI ---
def skala_olustur(seviyeler, renkler, under=None, over=None):
    cmap = mcolors.ListedColormap(renkler)
    if under:
        cmap.set_under(under)
    if over:
        cmap.set_over(over)
    norm = mcolors.BoundaryNorm(seviyeler, cmap.N, clip=False)
    return cmap, norm


def weatherbell_kar_skalasi():
    ticks = [0.2, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30, 40, 50, 60, 75, 90, 110]
    seg = [
        ("#e8e8e8", "#9e9e9e"), ("#9e9e9e", "#4d4d4d"), ("#8fd3ff", "#4aa8ff"),
        ("#4aa8ff", "#1a75ff"), ("#1a75ff", "#0044cc"), ("#0044cc", "#00148f"),
        ("#00148f", "#45008f"), ("#45008f", "#8f0080"), ("#8f0080", "#db006b"),
        ("#db006b", "#ff2e97"), ("#ff2e97", "#ff80c2"), ("#ff80c2", "#ffcce8"),
        ("#ffcce8", "#c2b8eb"), ("#c2b8eb", "#5cb8f0"), ("#5cb8f0", "#38bfbf"),
        ("#38bfbf", "#854dbf"),
    ]
    levels, cols = [], []
    for i, (c1, c2) in enumerate(seg):
        levels.extend(np.linspace(ticks[i], ticks[i + 1], 3, endpoint=False))
        r1, r2 = np.array(mcolors.to_rgb(c1)), np.array(mcolors.to_rgb(c2))
        for k in range(3):
            t = k / 2.0
            cols.append(tuple(r1 * (1 - t) + r2 * t))
    levels.append(ticks[-1])
    cmap = mcolors.ListedColormap(cols)
    cmap.set_over("#33005c")
    norm = mcolors.BoundaryNorm(levels, len(cols), clip=False)
    return ticks, levels, cmap, norm


def bolge_ekseni(b, deniz_gri=False):
    fig = plt.figure(figsize=b["boyut"], dpi=DPI_AYAR, facecolor="white")
    ax = fig.add_axes([0.015, 0.105, 0.97, 0.835], projection=b["proj"])
    ax.set_extent(b["extent"], crs=ccrs.PlateCarree())
    if deniz_gri:
        ax.set_facecolor("#b8bcc4")
        ax.add_geometries(b["land"], crs=b["proj"], facecolor="#ffffff", edgecolor="none", zorder=1)
    else:
        ax.set_facecolor("white")
    return fig, ax


def sinirlari_ekle(ax, b):
    proj = b["proj"]
    if b["lakes"]:
        ax.add_geometries(b["lakes"], crs=proj, facecolor="none", edgecolor="#333333", linewidth=0.45, zorder=6)
    if b["iller"]:
        ax.add_geometries(b["iller"], crs=proj, facecolor="none", edgecolor="#333333", linewidth=0.38, zorder=6)
    ax.add_geometries(b["coast"], crs=proj, facecolor="none", edgecolor="#111111", linewidth=0.80, zorder=6)
    ax.add_geometries(b["borders"], crs=proj, facecolor="none", edgecolor="#111111", linewidth=0.90, zorder=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)


def sehir_degeri_yaz(ax, b, veri, esik=None, tam_sayi=False):
    for cx, cy, iy, ix in b["sehir_xy"]:
        val = float(veri[iy, ix])
        if np.isnan(val):
            continue
        if esik is not None and val < esik:
            continue
        metin = f"{val:.0f}" if tam_sayi else f"{val:.1f}"
        ax.text(
            cx, cy, metin,
            fontsize=7.3, fontweight="bold", color="#111111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.80, edgecolor="none"),
            zorder=9
        )


def baslik_ve_kaydet(fig, harita, ticks, birim_etiket, baslik_sol, baslik_sag, dosya_yolu, extend="neither", tick_size=7.0):
    fig.text(0.015, 0.955, baslik_sol, fontsize=10.2, fontweight="bold", color="#111111", ha="left", va="bottom")
    fig.text(0.985, 0.955, baslik_sag, fontsize=9.6, fontweight="bold", color="#1f2937", ha="right", va="bottom")

    cax = fig.add_axes([0.04, 0.056, 0.92, 0.020])
    cbar = fig.colorbar(harita, cax=cax, orientation="horizontal", ticks=ticks, extend=extend)
    cbar.ax.tick_params(labelsize=tick_size, length=2, pad=2)
    cbar.set_ticklabels([f"{t:g}" for t in ticks])
    cbar.outline.set_linewidth(0.6)
    fig.text(0.5, 0.008, birim_etiket, fontsize=7.8, color="#4b5563", ha="center", va="bottom")

    os.makedirs(os.path.dirname(dosya_yolu), exist_ok=True)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    Image.fromarray(rgba, mode="RGBA").convert("RGB").save(dosya_yolu, format="WEBP", quality=88, method=2)
    plt.close(fig)


def adim_haritalarini_ciz(paket):
    model, step, run_iso, veriler, bolge_listesi = paket
    if not BOLGE_CACHE:
        bolgeleri_hazirla()

    run_dt = datetime.fromisoformat(run_iso)
    valid_tsi = run_dt + timedelta(hours=step + 3)

    run_str = f"{MODEL_BASLIK[model]} • {run_dt.hour:02d}Z ({run_dt.day} {AYLAR[run_dt.month]} {run_dt.year})"
    valid_str = f"+{step}s | {GUNLER[valid_tsi.weekday()]} {valid_tsi.day} {AYLAR[valid_tsi.month]} {valid_tsi.strftime('%H:%M')} TSİ"

    wb_ticks, wb_levels, wb_cmap, wb_norm = weatherbell_kar_skalasi()

    # Meteociel 500 hPa Jeopotansiyel (492 - 612 dam, 4 dam adımlı)
    z_lvl = list(range(492, 616, 4))
    z_cols = [
        "#450045", "#750075", "#a800a8", "#800080", "#540066",
        "#2d2273", "#142e9c", "#001fd9", "#0033ff", "#0066ff",
        "#009dff", "#29ccff", "#73f0ff", "#7af5c4", "#5ce87a",
        "#4ce024", "#9be817", "#e8f519", "#fff54d", "#ffe02e",
        "#ffc214", "#ff9c00", "#ff7300", "#ff4800", "#f01800",
        "#cc0000", "#a30000", "#7a0000", "#4f0000", "#260000",
    ]
    z_cmap, z_norm = skala_olustur(z_lvl, z_cols, under="#290029", over="#120000")

    # Meteociel 850 hPa Sıcaklık (-34°C .. +34°C, 0°C altı doğrudan mavi, üstü yeşil)
    t8_lvl = list(range(-34, 36, 2))
    t8_cols = [
        "#cccccc", "#b0a0b0", "#8e6b8e", "#6b3b6b", "#4c004c",
        "#730073", "#a300a3", "#7a008c", "#50007a", "#2b1e7a",
        "#0d2b99", "#0018cc", "#0033ff", "#0066ff", "#0099ff", "#24c4ff", "#7ae6ff",
        "#66f0a8", "#4be66e", "#5ce024", "#9ee619", "#e6f21a", "#fff24d", "#ffe033",
        "#ffc41a", "#ffa000", "#ff7b00", "#ff5500", "#ff2a00",
        "#e60000", "#bf0000", "#990000", "#6e0000", "#450000",
    ]
    t8_cmap, t8_norm = skala_olustur(t8_lvl, t8_cols, under="#e6e6e6", over="#1f0000")

    # Meteociel 2m Sıcaklık (-24°C .. +42°C, 0°C hizası 850 hPa ile birebir aynı)
    t2_lvl = list(range(-24, 44, 2))
    t2_cols = t8_cols[5:] + ["#2e0014", "#5c003d", "#8f0066", "#cc3399"]
    t2_cmap, t2_norm = skala_olustur(t2_lvl, t2_cols, under="#4c004c", over="#ff99cc")

    p6_lvl = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 25, 30, 40, 55]
    p6_cols = ["#cceeff", "#80d4ff", "#33adff", "#0080ff", "#00cc88", "#00b359",
               "#33cc33", "#80e600", "#cce600", "#e6c300", "#ff9900", "#ff5500"]
    p6_cmap, p6_norm = skala_olustur(p6_lvl, p6_cols, over="#cc0033")

    pc_lvl = [0.5, 1, 2, 5, 10, 20, 30, 40, 50, 70, 100, 150, 200, 300]
    pc_cols = ["#ccf2ff", "#80dfff", "#33b5ff", "#0080ff", "#00d98c", "#00b359",
               "#33cc33", "#8ce600", "#d9e600", "#ffaa00", "#ff6600", "#e62e00", "#a30029"]
    pc_cmap, pc_norm = skala_olustur(pc_lvl, pc_cols, over="#800080")

    sn_lvl = [0.2, 1, 2, 4, 6, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200]
    sn_cols = ["#ccf2ff", "#80d4ff", "#1a9cff", "#00cc88", "#33cc33", "#8ce600",
               "#d9e600", "#ffaa00", "#ff6633", "#e61a00", "#990026", "#800080", "#cc00cc", "#ff66ff"]
    sn_cmap, sn_norm = skala_olustur(sn_lvl, sn_cols, over="#cccccc")

    w_lvl = [10, 20, 30, 40, 50, 60, 70, 85, 100, 120]
    w_cols = ["#ccf2ff", "#80d4ff", "#33adff", "#00cc88", "#66e600",
              "#e6e600", "#ff9900", "#ff3300", "#cc0066"]
    w_cmap, w_norm = skala_olustur(w_lvl, w_cols, over="#660099")

    t5_lvl = list(range(-46, -4, 2))
    t5_cmap = plt.get_cmap("nipy_spectral", len(t5_lvl) - 1)
    t5_norm = mcolors.BoundaryNorm(t5_lvl, t5_cmap.N)

    for bolge in bolge_listesi:
        b = BOLGE_CACHE[bolge]
        X, Y = b["X"], b["Y"]
        lats, lons = b["lats"], b["lons"]
        if b["my"] is not None:
            dilim = lambda k: veriler[k][np.ix_(b["my"], b["mx"])]
        else:
            dilim = lambda k: veriler[k]

        cikti = lambda p: os.path.join(CIKTI_KOK, "img", model, bolge, p, f"{step:03d}.webp")

        # 1. 500 hPa & Basınç (Meteociel stili)
        fig, ax = bolge_ekseni(b)
        h = ax.contourf(X, Y, dilim("z500"), levels=z_lvl, cmap=z_cmap, norm=z_norm, extend="both", zorder=2)
        pr_smooth = gaussian_filter(dilim("prmsl"), sigma=1.2)
        cs = ax.contour(X, Y, pr_smooth, levels=range(940, 1065, 5), colors="white", linewidths=1.55, zorder=5)
        try:
            etiketler = ax.clabel(cs, inline=True, inline_spacing=2, fontsize=7.4, fmt="%d", colors="white")
            for txt in etiketler:
                txt.set_fontweight("bold")
                txt.set_path_effects([pe.withStroke(linewidth=2.3, foreground="#000000")])
        except Exception:
            pass
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, z_lvl, "500 hPa Jeopotansiyel (dam) & Yer Basıncı (hPa)",
                         f"{run_str} — 500 hPa & Basınç", valid_str, cikti("z500"), extend="both", tick_size=6.3)

        # 2. 850 hPa Sıcaklık (Meteociel stili — 0°C'de maviye geçiş + kalın siyah 0°C hattı)
        fig, ax = bolge_ekseni(b)
        t8 = dilim("t850")
        h = ax.contourf(X, Y, t8, levels=t8_lvl, cmap=t8_cmap, norm=t8_norm, extend="both", zorder=2)
        cs_t8 = ax.contour(X, Y, t8, levels=list(range(-32, 36, 4)), colors="#111111", linewidths=0.65, alpha=0.85, zorder=4)
        ax.contour(X, Y, t8, levels=[0], colors="#000000", linewidths=2.0, zorder=5)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, b, t8, tam_sayi=True)
        else:
            try:
                etiketler = ax.clabel(cs_t8, inline=False, fontsize=7.2, fmt="%d", colors="#000000")
                for txt in etiketler:
                    txt.set_fontweight("bold")
                    txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="#ffffff")])
            except Exception:
                pass
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, t8_lvl, "850 hPa Sıcaklık (°C) — Kalın siyah çizgi: 0°C",
                         f"{run_str} — 850 hPa Sıcaklık", valid_str, cikti("t850"), extend="both", tick_size=6.2)

        # 3. 500 hPa Sıcaklık
        fig, ax = bolge_ekseni(b)
        t5 = dilim("t500")
        h = ax.contourf(X, Y, t5, levels=t5_lvl, cmap=t5_cmap, norm=t5_norm, extend="both", zorder=2)
        cs_t5 = ax.contour(X, Y, t5, levels=[-40, -35, -30, -25, -20, -15], colors="white", linewidths=0.85, alpha=0.85, zorder=4)
        try:
            etiketler = ax.clabel(cs_t5, inline=True, fontsize=7.0, fmt="%d", colors="white")
            for txt in etiketler:
                txt.set_fontweight("bold")
                txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#000000")])
        except Exception:
            pass
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, list(range(-46, -4, 4)), "500 hPa Sıcaklık (°C)",
                         f"{run_str} — 500 hPa Sıcaklık", valid_str, cikti("t500"), extend="both")

        # 4. 2m Sıcaklık (Meteociel stili — 0°C'de maviye geçiş + kalın siyah 0°C hattı)
        fig, ax = bolge_ekseni(b)
        t2 = dilim("t2m")
        h = ax.contourf(X, Y, t2, levels=t2_lvl, cmap=t2_cmap, norm=t2_norm, extend="both", zorder=2)
        cs_t2 = ax.contour(X, Y, t2, levels=list(range(-20, 44, 4)), colors="#111111", linewidths=0.55, alpha=0.65, zorder=4)
        ax.contour(X, Y, t2, levels=[0], colors="#000000", linewidths=1.8, zorder=5)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, b, t2, tam_sayi=True)
        else:
            try:
                etiketler = ax.clabel(cs_t2, inline=False, fontsize=7.0, fmt="%d", colors="#000000")
                for txt in etiketler:
                    txt.set_fontweight("bold")
                    txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#ffffff")])
            except Exception:
                pass
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, t2_lvl, "2m Yer Sıcaklığı (°C) — Kalın siyah çizgi: 0°C",
                         f"{run_str} — 2m Sıcaklık", valid_str, cikti("t2m"), extend="both", tick_size=6.2)

        # 5. 6 Saatlik Yağış + Kar Riski
        fig, ax = bolge_ekseni(b)
        ap6 = dilim("apcp6")
        sm = dilim("snow_mask")
        h = ax.contourf(X, Y, ap6, levels=p6_lvl, cmap=p6_cmap, norm=p6_norm, extend="max", zorder=2)
        kar_risk = ((ap6 >= 0.2) & (sm >= 0.4)).astype(np.float32)
        if np.any(kar_risk > 0.5):
            plt.rcParams["hatch.color"] = "white"
            plt.rcParams["hatch.linewidth"] = 1.0
            ax.contourf(X, Y, kar_risk, levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=4)
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, p6_lvl, "6 Saatlik Yağış (mm) • Beyaz tarama: Kar riski",
                         f"{run_str} — 6 Saatlik Yağış & Kar Riski", valid_str, cikti("yagis_6s"), extend="max")

        # 6. Toplam Yağış
        fig, ax = bolge_ekseni(b)
        tot_p = dilim("toplam_yagis")
        h = ax.contourf(X, Y, tot_p, levels=pc_lvl, cmap=pc_cmap, norm=pc_norm, extend="max", zorder=2)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, b, tot_p, esik=1.0, tam_sayi=True)
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, pc_lvl, "0. Saatten İtibaren Toplam Birikmiş Yağış (mm)",
                         f"{run_str} — Toplam Yağış", valid_str, cikti("toplam_yagis"), extend="max")

        # 7. Kar Örtüsü / Kalınlığı
        fig, ax = bolge_ekseni(b, deniz_gri=True)
        snod = dilim("snod")
        h = ax.contourf(X, Y, snod, levels=sn_lvl, cmap=sn_cmap, norm=sn_norm, extend="max", zorder=3)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, b, snod, esik=0.5, tam_sayi=False)
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, sn_lvl, "Yerdeki Kar Örtüsü / Kalınlığı (cm)",
                         f"{run_str} — Kar Kalınlığı", valid_str, cikti("kar_ortusu"), extend="max")

        # 8. Toplam Kar Yağışı (10:1)
        fig, ax = bolge_ekseni(b)
        tot_k = dilim("toplam_kar")
        h = ax.contourf(X, Y, np.clip(tot_k, 0, 110), levels=wb_levels, cmap=wb_cmap, norm=wb_norm, extend="max", zorder=2)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, b, tot_k, esik=0.5, tam_sayi=False)
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, wb_ticks, "0. Saatten İtibaren Toplam Kar Yağışı (10:1 Oranı, cm)",
                         f"{run_str} — Toplam Kar (10:1)", valid_str, cikti("toplam_kar"), extend="max")

        # 9. 10m Rüzgar
        fig, ax = bolge_ekseni(b)
        wspd = dilim("wspd10")
        h = ax.contourf(X, Y, wspd, levels=w_lvl, cmap=w_cmap, norm=w_norm, extend="max", zorder=2)
        atlama = 4 if bolge == "turkiye" else 12
        u_d, v_d = dilim("u10")[::atlama, ::atlama], dilim("v10")[::atlama, ::atlama]
        mag = np.hypot(u_d, v_d)
        mag_safe = np.where(mag < 1e-3, 1.0, mag)
        ax.quiver(
            lons[::atlama], lats[::atlama], u_d / mag_safe, v_d / mag_safe,
            transform=ccrs.PlateCarree(), color="#111111", alpha=0.55,
            scale=38 if bolge == "turkiye" else 48, width=0.0022, zorder=5
        )
        sinirlari_ekle(ax, b)
        baslik_ve_kaydet(fig, h, w_lvl, "10m Rüzgar Hızı (km/sa) ve Yönü",
                         f"{run_str} — 10m Rüzgar", valid_str, cikti("ruzgar10m"), extend="max")

    return step


def model_calistir(model, oturum):
    t_bas = time.time()
    run_dt = en_son_gfs_calistirmasini_bul(oturum) if model == "gfs" else en_son_ecmwf_calistirmasini_bul(oturum)
    run_iso = run_dt.isoformat()
    print(f"[{model.upper()}] Aktif güncelleme: {run_dt.strftime('%Y-%m-%d %HZ')}")

    meta_yol = os.path.join(CIKTI_KOK, "data", f"{model}_meta.json")
    durum_yol = os.path.join(CIKTI_KOK, ".state", f"{model}_state.npz")
    model_img_dir = os.path.join(CIKTI_KOK, "img", model)
    mevcut_adimlar = set()
    birikmis_yagis = None
    birikmis_kar = None
    onceki_snow_mask = None

    eski_meta = None
    if os.path.exists(meta_yol) and not ZORLA:
        try:
            with open(meta_yol, "r", encoding="utf-8") as f:
                eski_meta = json.load(f)
        except Exception:
            eski_meta = None

    if eski_meta and eski_meta.get("run_iso") == run_iso and os.path.exists(durum_yol):
        try:
            npz = np.load(durum_yol)
            birikmis_yagis = npz["yagis"]
            birikmis_kar = npz["kar"]
            onceki_snow_mask = npz["snow_mask"] if "snow_mask" in npz.files else None
            mevcut_adimlar = set(eski_meta.get("adimlar", []))
            print(f"[{model.upper()}] Önceki dalgadan {len(mevcut_adimlar)} adım korunuyor.")
        except Exception:
            mevcut_adimlar = set()
            birikmis_yagis = birikmis_kar = onceki_snow_mask = None

    kalan_adimlar = [s for s in ADIMLAR if s not in mevcut_adimlar]
    if not kalan_adimlar:
        print(f"[{model.upper()}] Tüm 192 saat zaten güncel, işlem atlandı.")
        return False

    temizlenecek = not bool(mevcut_adimlar)

    if not BOLGE_CACHE:
        bolgeleri_hazirla()

    bolgeler = [b for b in BOLGELER if b in BOLGE_CACHE]
    gorevler = []
    yeni_adimlar = []

    cekirdek = os.cpu_count() or 2
    with ProcessPoolExecutor(max_workers=cekirdek) as havuz:
        for step in kalan_adimlar:
            try:
                v = gfs_adim_indir(oturum, run_dt, step) if model == "gfs" else ecmwf_adim_indir(oturum, run_dt, step)
            except requests.RequestException as hata:
                print(f"[{model.upper()}] +{step}h indirilirken ağ hatası ({hata.__class__.__name__}), dalga burada bitiyor.")
                break
            if v is None:
                print(f"[{model.upper()}] +{step}h henüz hazır değil, bu dalga burada bitiyor.")
                break

            # Eski haritaları ANCAK yeni çalıştırmanın ilk adımı başarıyla indikten sonra temizle
            if temizlenecek:
                if os.path.exists(model_img_dir):
                    shutil.rmtree(model_img_dir)
                for eski in (durum_yol, meta_yol):
                    if os.path.exists(eski):
                        os.remove(eski)
                print(f"[{model.upper()}] Yeni çalıştırma doğrulandı, eski haritalar temizlendi.")
                temizlenecek = False

            # 6 saatlik aralık için başlangıç ve bitiş kar maskesini harmanla
            anlik_snow_mask = v["snow_mask"].copy()
            if onceki_snow_mask is not None:
                v["snow_mask"] = (0.5 * (onceki_snow_mask + anlik_snow_mask)).astype(np.float32)
            onceki_snow_mask = anlik_snow_mask

            if model == "gfs":
                if birikmis_yagis is None:
                    birikmis_yagis = v["apcp6"].copy()
                    birikmis_kar = (v["apcp6"] * v["snow_mask"]).copy()
                else:
                    birikmis_yagis = birikmis_yagis + v["apcp6"]
                    birikmis_kar = birikmis_kar + (v["apcp6"] * v["snow_mask"])
            else:
                if birikmis_yagis is None:
                    v["apcp6"] = v["tp_cum"].copy()
                    birikmis_yagis = v["tp_cum"].copy()
                    birikmis_kar = (v["apcp6"] * v["snow_mask"]).copy()
                else:
                    v["apcp6"] = np.clip(v["tp_cum"] - birikmis_yagis, 0, 500)
                    birikmis_yagis = v["tp_cum"].copy()
                    birikmis_kar = birikmis_kar + (v["apcp6"] * v["snow_mask"])
                if v["snod"] is None:
                    v["snod"] = birikmis_kar.copy()

            v["toplam_yagis"] = birikmis_yagis.copy()
            v["toplam_kar"] = birikmis_kar.copy()

            print(f"[{model.upper()}] İndi ve çizime alındı: +{step}h")
            gorevler.append(havuz.submit(adim_haritalarini_ciz, (model, step, run_iso, v, bolgeler)))

        toplam = len(gorevler)
        for i, g in enumerate(as_completed(gorevler), 1):
            st = g.result()
            yeni_adimlar.append(st)
            print(f"[{model.upper()}] Çizildi: +{st}h ({i}/{toplam})")

    if not yeni_adimlar:
        print(f"[{model.upper()}] Bu dalgada yeni saat bulunamadı (mevcut haritalar korundu).")
        return False

    tum_adimlar = sorted(mevcut_adimlar.union(yeni_adimlar))
    simdi_tsi = datetime.now(timezone.utc) + timedelta(hours=3)
    meta = {
        "model": model,
        "run_etiket": f"{run_dt.hour:02d}Z • {run_dt.day} {AYLAR[run_dt.month]} {run_dt.year}",
        "run_iso": run_iso,
        "guncellenme_tsi": simdi_tsi.strftime("%d.%m.%Y %H:%M TSİ"),
        "adimlar": tum_adimlar,
        "bolgeler": bolgeler,
    }

    os.makedirs(os.path.dirname(durum_yol), exist_ok=True)
    kayit_verisi = {"yagis": birikmis_yagis, "kar": birikmis_kar}
    if onceki_snow_mask is not None:
        kayit_verisi["snow_mask"] = onceki_snow_mask
    np.savez_compressed(durum_yol, **kayit_verisi)
    os.makedirs(os.path.dirname(meta_yol), exist_ok=True)
    with open(meta_yol, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[{model.upper()}] Tamamlandı! +{len(yeni_adimlar)} yeni adım (toplam {len(tum_adimlar)}/{len(ADIMLAR)}) {time.time() - t_bas:.1f} sn.")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gfs", "ecmwf", "ikisi"], default="gfs")
    args = parser.parse_args()

    oturum = requests.Session()
    oturum.headers.update({"User-Agent": "HavaTakipBot/2.4"})

    modeller = ["gfs", "ecmwf"] if args.model == "ikisi" else [args.model]
    hatali = False
    for m in modeller:
        try:
            model_calistir(m, oturum)
        except Exception as hata:
            hatali = True
            print(f"[{m.upper()}] HATA: {hata.__class__.__name__}: {hata}")
    if hatali:
        sys.exit(1)


if __name__ == "__main__":
    main()
