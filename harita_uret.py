import io
import os
import json
import time
import tempfile
from datetime import datetime, timedelta, timezone
from concurrent.futures import ProcessPoolExecutor

import requests
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
import eccodes

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature

eccodes.codes_grib_multi_support_on()

# --- AYARLAR ---
ADIMLAR = list(range(6, 193, 6))  # 6h - 192h (6 saatlik adımlar, 32 harita)
CIKTI_KOK = "site"
AWS_KOK = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"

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

# Küresel GFS 0.25° koordinatları (-90..90, -180..179.75)
GLOBAL_LATS = np.linspace(-90.0, 90.0, 721, dtype=np.float32)
GLOBAL_LONS = np.linspace(-180.0, 179.75, 1440, dtype=np.float32)
EU_LAT_MASK = (GLOBAL_LATS >= 14.0) & (GLOBAL_LATS <= 85.0)
EU_LON_MASK = (GLOBAL_LONS >= -75.0) & (GLOBAL_LONS <= 75.0)
EU_LATS = GLOBAL_LATS[EU_LAT_MASK]
EU_LONS = GLOBAL_LONS[EU_LON_MASK]


def en_son_gfs_calistirmasini_bul(oturum):
    """AWS S3 üzerinde verisi erişilebilir en son GFS (00/06/12/18Z) çalıştırmasını bulur."""
    simdi = datetime.now(timezone.utc)
    # 00, 06, 12, 18Z adaylarını geriye doğru tara
    en_yakin_saat = (simdi.hour // 6) * 6
    aday = simdi.replace(hour=en_yakin_saat, minute=0, second=0, microsecond=0)
    for _ in range(8):
        tarih_str = aday.strftime("%Y%m%d")
        saat_str = aday.strftime("%H")
        test_url = f"{AWS_KOK}/gfs.{tarih_str}/{saat_str}/atmos/gfs.t{saat_str}z.pgrb2.0p25.f024.idx"
        try:
            r = oturum.head(test_url, timeout=15)
            if r.status_code == 200:
                return aday
        except requests.RequestException:
            pass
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
                    vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                    if eccodes.codes_get(gid, "bitmapPresent") == 1:
                        mv = eccodes.codes_get(gid, "missingValue")
                        vals[vals == mv] = np.nan
                    vals = np.roll(vals, ni // 2, axis=1)[::-1, :]
                    return vals[np.ix_(EU_LAT_MASK, EU_LON_MASK)].copy()
                finally:
                    eccodes.codes_release(gid)
    finally:
        if os.path.exists(yol):
            os.remove(yol)
    return None


def adim_verisi_indir(oturum, run_dt, step):
    """Tek bir tahmin saati için yalnızca gerekli 10 parametreyi parça parça indirir (~1.5 MB)."""
    tarih_str = run_dt.strftime("%Y%m%d")
    saat_str = run_dt.strftime("%H")
    grib_url = f"{AWS_KOK}/gfs.{tarih_str}/{saat_str}/atmos/gfs.t{saat_str}z.pgrb2.0p25.f{step:03d}"
    idx_url = grib_url + ".idx"

    r_idx = oturum.get(idx_url, timeout=25)
    if r_idx.status_code != 200:
        return None
    satirlar = idx_cozumle(r_idx.text)

    apcp_etiket = f"{step - 6}-{step} hour acc"
    hedefler = {
        "z500":   lambda s: s["var"] == "HGT" and s["level"] == "500 mb",
        "prmsl":  lambda s: s["var"] == "PRMSL" and s["level"] == "mean sea level",
        "t2m":    lambda s: s["var"] == "TMP" and s["level"] == "2 m above ground",
        "t850":   lambda s: s["var"] == "TMP" and s["level"] == "850 mb",
        "t500":   lambda s: s["var"] == "TMP" and s["level"] == "500 mb",
        "u10":    lambda s: s["var"] == "UGRD" and s["level"] == "10 m above ground",
        "v10":    lambda s: s["var"] == "VGRD" and s["level"] == "10 m above ground",
        "snod":   lambda s: s["var"] == "SNOD" and s["level"] == "surface",
        "apcp6":  lambda s: s["var"] == "APCP" and s["level"] == "surface" and apcp_etiket in s["ftime"],
        "csnow":  lambda s: s["var"] == "CSNOW" and s["level"] == "surface",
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

    if "z500" not in veriler or "t850" not in veriler:
        return None

    # Birim dönüşümleri
    veriler["z500"] = veriler["z500"] / 10.0          # dam
    veriler["prmsl"] = veriler["prmsl"] / 100.0       # hPa
    veriler["t2m"] = veriler["t2m"] - 273.15          # °C
    veriler["t850"] = veriler["t850"] - 273.15        # °C
    veriler["t500"] = veriler["t500"] - 273.15        # °C
    if "snod" in veriler:
        veriler["snod"] = np.clip(np.nan_to_num(veriler["snod"], nan=0.0) * 100.0, 0, 500)
    else:
        veriler["snod"] = np.zeros_like(veriler["t2m"])

    if "apcp6" in veriler:
        veriler["apcp6"] = np.clip(np.nan_to_num(veriler["apcp6"], nan=0.0), 0, 500)
    else:
        veriler["apcp6"] = np.zeros_like(veriler["t2m"])

    if "csnow" in veriler:
        veriler["snow_mask"] = np.clip(np.nan_to_num(veriler["csnow"], nan=0.0), 0, 1)
    else:
        veriler["snow_mask"] = ((veriler["t850"] <= -2.0) & (veriler["t2m"] <= 1.5)).astype(np.float32)

    if "u10" in veriler and "v10" in veriler:
        veriler["wspd10"] = np.hypot(veriler["u10"], veriler["v10"]) * 3.6  # km/sa
    else:
        veriler["wspd10"] = np.zeros_like(veriler["t2m"])

    return veriler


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
        levels.extend(np.linspace(ticks[i], ticks[i + 1], 4, endpoint=False))
        r1, r2 = np.array(mcolors.to_rgb(c1)), np.array(mcolors.to_rgb(c2))
        for k in range(4):
            t = k / 3.0
            cols.append(tuple(r1 * (1 - t) + r2 * t))
    levels.append(ticks[-1])
    cmap = mcolors.ListedColormap(cols)
    cmap.set_over("#33005c")
    norm = mcolors.BoundaryNorm(levels, len(cols), clip=False)
    return ticks, levels, cmap, norm


def bolge_ekseni(bolge_kodu):
    if bolge_kodu == "avrupa":
        proj = ccrs.PlateCarree()
        extent = [-46, 48, 28, 72]
        boyut = (11.5, 7.6)
    elif bolge_kodu == "avrupa_lcc":
        proj = ccrs.LambertConformal(central_longitude=12.0, central_latitude=52.0, standard_parallels=(38.0, 62.0))
        extent = [-26, 48, 29, 69]
        boyut = (11.5, 8.2)
    else:  # turkiye
        proj = ccrs.LambertConformal(central_longitude=35.2, central_latitude=39.2, standard_parallels=(36.0, 42.0))
        extent = [24.8, 45.8, 35.0, 42.8]
        boyut = (11.5, 7.4)

    fig = plt.figure(figsize=boyut, dpi=115, facecolor="white")
    ax = fig.add_axes([0.015, 0.085, 0.97, 0.855], projection=proj)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    return fig, ax


def sinirlari_ekle(ax, bolge_kodu, deniz_gri=False):
    olcek = "10m" if bolge_kodu == "turkiye" else "50m"
    if deniz_gri:
        ax.add_feature(cfeature.OCEAN.with_scale(olcek), facecolor="#b8bcc4", zorder=1)
        ax.add_feature(cfeature.LAND.with_scale(olcek), facecolor="#ffffff", zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale(olcek), linewidth=0.75, edgecolor="#111111", zorder=6)
    ax.add_feature(cfeature.BORDERS.with_scale(olcek), linewidth=0.85, edgecolor="#111111", zorder=7)
    if bolge_kodu == "turkiye":
        ax.add_feature(cfeature.LAKES.with_scale("10m"), facecolor="none", edgecolor="#333333", linewidth=0.45, zorder=6)
        iller = cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none")
        ax.add_feature(iller, linewidth=0.38, edgecolor="#333333", zorder=6)
    for sp in ax.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)


def sehir_degeri_yaz(ax, lons, lats, veri, esik=None, tam_sayi=False):
    halo = [pe.withStroke(linewidth=2.3, foreground="white", alpha=0.92)]
    for lat, lon in TR_SEHIRLER:
        iy = int(np.argmin(np.abs(lats - lat)))
        ix = int(np.argmin(np.abs(lons - lon)))
        val = float(veri[iy, ix])
        if np.isnan(val):
            continue
        if esik is not None and val < esik:
            continue
        metin = f"{val:.0f}" if tam_sayi else f"{val:.1f}"
        ax.text(
            lon, lat, metin, transform=ccrs.PlateCarree(),
            fontsize=7.6, fontweight="bold", color="#111111",
            ha="center", va="center", path_effects=halo, zorder=9
        )


def baslik_ve_kaydet(fig, harita, ticks, birim_etiket, baslik_sol, baslik_sag, dosya_yolu, extend="neither"):
    fig.text(0.015, 0.955, baslik_sol, fontsize=10.5, fontweight="bold", color="#111111", ha="left", va="bottom")
    fig.text(0.985, 0.955, baslik_sag, fontsize=10.0, fontweight="semibold", color="#1f2937", ha="right", va="bottom")

    cax = fig.add_axes([0.04, 0.032, 0.92, 0.022])
    cbar = fig.colorbar(harita, cax=cax, orientation="horizontal", ticks=ticks, extend=extend)
    cbar.ax.tick_params(labelsize=7.5, length=2, pad=2)
    cbar.set_ticklabels([f"{t:g}" for t in ticks])
    cbar.outline.set_linewidth(0.6)
    fig.text(0.5, 0.004, birim_etiket, fontsize=8.0, color="#4b5563", ha="center", va="bottom")

    os.makedirs(os.path.dirname(dosya_yolu), exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115)
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(dosya_yolu, format="WEBP", quality=82, method=4)


def adim_haritalarini_ciz(paket):
    """Tek bir tahmin adımı için 3 bölge x 9 parametre = 27 haritayı çizer."""
    step, run_iso, veriler, bolge_listesi = paket
    run_dt = datetime.fromisoformat(run_iso)
    valid_tsi = run_dt + timedelta(hours=step + 3)  # TSİ (UTC+3)

    run_str = f"GFS 0.25° • {run_dt.hour:02d}Z ({run_dt.day} {AYLAR[run_dt.month]} {run_dt.year})"
    valid_str = f"+{step}s | {GUNLER[valid_tsi.weekday()]} {valid_tsi.day} {AYLAR[valid_tsi.month]} {valid_tsi.strftime('%H:%M')} TSİ"

    # Türkiye için veriyi önceden küçük dilime indirge
    tr_y = (EU_LATS >= 33.5) & (EU_LATS <= 44.5)
    tr_x = (EU_LONS >= 22.5) & (EU_LONS <= 48.0)

    wb_ticks, wb_levels, wb_cmap, wb_norm = weatherbell_kar_skalasi()

    for bolge in bolge_listesi:
        if bolge == "turkiye":
            lats, lons = EU_LATS[tr_y], EU_LONS[tr_x]
            dilim = lambda k: veriler[k][np.ix_(tr_y, tr_x)]
        else:
            lats, lons = EU_LATS, EU_LONS
            dilim = lambda k: veriler[k]

        cikti = lambda p: os.path.join(CIKTI_KOK, "img", "gfs", bolge, p, f"{step:03d}.webp")

        # 1. 500 hPa Jeopotansiyel & Yer Basıncı (Meteociel tarzı)
        fig, ax = bolge_ekseni(bolge)
        z_lvl = list(range(492, 605, 4))
        z_cols = [
            "#3b0047", "#5c006e", "#82008a", "#5e004f", "#331466", "#1a248f", "#0033cc",
            "#0055ff", "#0088ff", "#00bfff", "#33e6ff", "#4dffcc", "#33e680", "#33cc33",
            "#80e619", "#ccff00", "#ffff00", "#ffdd00", "#ffbb00", "#ff9900", "#ff7700",
            "#ff4400", "#ee1100", "#cc0000", "#990000", "#660000", "#400000", "#260000",
        ]
        cmap, norm = skala_olustur(z_lvl, z_cols, under="#24002b", over="#140000")
        h = ax.contourf(lons, lats, dilim("z500"), levels=z_lvl, cmap=cmap, norm=norm, extend="both", transform=ccrs.PlateCarree(), zorder=2)
        pr_smooth = gaussian_filter(dilim("prmsl"), sigma=1.4)
        cs = ax.contour(lons, lats, pr_smooth, levels=range(940, 1065, 5), colors="white", linewidths=1.15, transform=ccrs.PlateCarree(), zorder=5)
        try:
            lbls = ax.clabel(cs, inline=True, fontsize=7.5, fmt="%d", colors="white")
            for lb in lbls:
                lb.set_path_effects([pe.withStroke(linewidth=2.0, foreground="black")])
        except Exception:
            pass
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, list(range(492, 605, 8)), "500 hPa Jeopotansiyel (dam) & Yer Basıncı (hPa)",
                         f"{run_str} — 500 hPa & Basınç", valid_str, cikti("z500"), extend="both")

        # 2. 850 hPa Sıcaklık
        fig, ax = bolge_ekseni(bolge)
        t8_lvl = list(range(-24, 30, 2))
        cmap = plt.get_cmap("turbo", len(t8_lvl) - 1)
        norm = mcolors.BoundaryNorm(t8_lvl, cmap.N)
        t8 = dilim("t850")
        h = ax.contourf(lons, lats, t8, levels=t8_lvl, cmap=cmap, norm=norm, extend="both", transform=ccrs.PlateCarree(), zorder=2)
        c0 = ax.contour(lons, lats, t8, levels=[0], colors="white", linewidths=1.8, transform=ccrs.PlateCarree(), zorder=5)
        ax.contour(lons, lats, t8, levels=[-12, -8, -4, 4, 8, 12, 16, 20], colors="#111111", linewidths=0.5, alpha=0.55, transform=ccrs.PlateCarree(), zorder=4)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, lons, lats, t8, tam_sayi=True)
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, list(range(-24, 30, 4)), "850 hPa Sıcaklık (°C) — Beyaz çizgi: 0°C",
                         f"{run_str} — 850 hPa Sıcaklık", valid_str, cikti("t850"), extend="both")

        # 3. 500 hPa Sıcaklık
        fig, ax = bolge_ekseni(bolge)
        t5_lvl = list(range(-46, -4, 2))
        cmap = plt.get_cmap("nipy_spectral", len(t5_lvl) - 1)
        norm = mcolors.BoundaryNorm(t5_lvl, cmap.N)
        t5 = dilim("t500")
        h = ax.contourf(lons, lats, t5, levels=t5_lvl, cmap=cmap, norm=norm, extend="both", transform=ccrs.PlateCarree(), zorder=2)
        ax.contour(lons, lats, t5, levels=[-40, -35, -30, -25, -20, -15], colors="white", linewidths=0.8, alpha=0.8, transform=ccrs.PlateCarree(), zorder=4)
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, list(range(-46, -4, 4)), "500 hPa Sıcaklık (°C)",
                         f"{run_str} — 500 hPa Sıcaklık", valid_str, cikti("t500"), extend="both")

        # 4. 2m Sıcaklık
        fig, ax = bolge_ekseni(bolge)
        t2_lvl = list(range(-20, 42, 2))
        cmap = plt.get_cmap("turbo", len(t2_lvl) - 1)
        norm = mcolors.BoundaryNorm(t2_lvl, cmap.N)
        t2 = dilim("t2m")
        h = ax.contourf(lons, lats, t2, levels=t2_lvl, cmap=cmap, norm=norm, extend="both", transform=ccrs.PlateCarree(), zorder=2)
        ax.contour(lons, lats, t2, levels=[0], colors="white", linewidths=1.6, transform=ccrs.PlateCarree(), zorder=5)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, lons, lats, t2, tam_sayi=True)
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, list(range(-20, 42, 4)), "2m Yer Sıcaklığı (°C) — Beyaz çizgi: 0°C",
                         f"{run_str} — 2m Sıcaklık", valid_str, cikti("t2m"), extend="both")

        # 5. 6 Saatlik Yağış + Kar Riski (Meteociel tarzı)
        fig, ax = bolge_ekseni(bolge)
        p6_lvl = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 25, 30, 40, 55]
        p6_cols = ["#cceeff", "#80d4ff", "#33adff", "#0080ff", "#00cc88", "#00b359",
                   "#33cc33", "#80e600", "#cce600", "#e6c300", "#ff9900", "#ff5500"]
        cmap, norm = skala_olustur(p6_lvl, p6_cols, over="#cc0033")
        ap6 = dilim("apcp6")
        sm = dilim("snow_mask")
        h = ax.contourf(lons, lats, ap6, levels=p6_lvl, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2)
        kar_risk = ((ap6 >= 0.2) & (sm >= 0.5)).astype(np.float32)
        if np.any(kar_risk > 0.5):
            plt.rcParams["hatch.color"] = "white"
            plt.rcParams["hatch.linewidth"] = 0.85
            ax.contourf(lons, lats, kar_risk, levels=[0.5, 1.5], colors="none", hatches=["////"], transform=ccrs.PlateCarree(), zorder=4)
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, p6_lvl, "6 Saatlik Yağış (mm) • Beyaz tarama: Kar riski",
                         f"{run_str} — 6 Saatlik Yağış & Kar Riski", valid_str, cikti("yagis_6s"), extend="max")

        # 6. Toplam Yağış (Cumul précip. — 0h'den itibaren)
        fig, ax = bolge_ekseni(bolge)
        pc_lvl = [0.5, 1, 2, 5, 10, 20, 30, 40, 50, 70, 100, 150, 200, 300]
        pc_cols = ["#ccf2ff", "#80dfff", "#33b5ff", "#0080ff", "#00d98c", "#00b359",
                   "#33cc33", "#8ce600", "#d9e600", "#ffaa00", "#ff6600", "#e62e00", "#a30029"]
        cmap, norm = skala_olustur(pc_lvl, pc_cols, over="#800080")
        tot_p = dilim("toplam_yagis")
        h = ax.contourf(lons, lats, tot_p, levels=pc_lvl, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, lons, lats, tot_p, esik=1.0, tam_sayi=True)
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, pc_lvl, "0. Saatten İtibaren Toplam Birikmiş Yağış (mm)",
                         f"{run_str} — Toplam Yağış", valid_str, cikti("toplam_yagis"), extend="max")

        # 7. Kar Örtüsü / Kalınlığı (Hauteur de neige — SNOD cm)
        fig, ax = bolge_ekseni(bolge)
        sn_lvl = [0.2, 1, 2, 4, 6, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200]
        sn_cols = ["#ccf2ff", "#80d4ff", "#1a9cff", "#00cc88", "#33cc33", "#8ce600",
                   "#d9e600", "#ffaa00", "#ff6633", "#e61a00", "#990026", "#800080", "#cc00cc", "#ff66ff"]
        cmap, norm = skala_olustur(sn_lvl, sn_cols, over="#cccccc")
        snod = dilim("snod")
        h = ax.contourf(lons, lats, snod, levels=sn_lvl, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=3)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, lons, lats, snod, esik=0.5, tam_sayi=False)
        sinirlari_ekle(ax, bolge, deniz_gri=True)
        baslik_ve_kaydet(fig, h, sn_lvl, "Yerdeki Kar Örtüsü / Kalınlığı (cm)",
                         f"{run_str} — Kar Kalınlığı", valid_str, cikti("kar_ortusu"), extend="max")

        # 8. Toplam Kar Yağışı (10:1 Oranı — WeatherBELL tarzı)
        fig, ax = bolge_ekseni(bolge)
        tot_k = dilim("toplam_kar")
        h = ax.contourf(lons, lats, np.clip(tot_k, 0, 110), levels=wb_levels, cmap=wb_cmap, norm=wb_norm, extend="max", transform=ccrs.PlateCarree(), zorder=2)
        if bolge == "turkiye":
            sehir_degeri_yaz(ax, lons, lats, tot_k, esik=0.5, tam_sayi=False)
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, wb_ticks, "0. Saatten İtibaren Toplam Kar Yağışı (10:1 Oranı, cm)",
                         f"{run_str} — Toplam Kar (10:1)", valid_str, cikti("toplam_kar"), extend="max")

        # 9. 10m Rüzgar (km/sa)
        fig, ax = bolge_ekseni(bolge)
        w_lvl = [10, 20, 30, 40, 50, 60, 70, 85, 100, 120]
        w_cols = ["#ccf2ff", "#80d4ff", "#33adff", "#00cc88", "#66e600",
                  "#e6e600", "#ff9900", "#ff3300", "#cc0066"]
        cmap, norm = skala_olustur(w_lvl, w_cols, over="#660099")
        wspd = dilim("wspd10")
        h = ax.contourf(lons, lats, wspd, levels=w_lvl, cmap=cmap, norm=norm, extend="max", transform=ccrs.PlateCarree(), zorder=2)
        atlama = 4 if bolge == "turkiye" else 12
        u_d, v_d = dilim("u10")[::atlama, ::atlama], dilim("v10")[::atlama, ::atlama]
        mag = np.hypot(u_d, v_d)
        mag_safe = np.where(mag < 1e-3, 1.0, mag)
        ax.quiver(
            lons[::atlama], lats[::atlama], u_d / mag_safe, v_d / mag_safe,
            transform=ccrs.PlateCarree(), color="#111111", alpha=0.55,
            scale=38 if bolge == "turkiye" else 48, width=0.0022, zorder=5
        )
        sinirlari_ekle(ax, bolge)
        baslik_ve_kaydet(fig, h, w_lvl, "10m Rüzgar Hızı (km/sa) ve Yönü",
                         f"{run_str} — 10m Rüzgar", valid_str, cikti("ruzgar10m"), extend="max")

    return step


def main():
    oturum = requests.Session()
    oturum.headers.update({"User-Agent": "HavaTakipBot/1.0"})

    # Cartopy harita sınırlarını tek seferde önbelleğe al (paralel çizimde çakışma olmasın)
    for sc in ("50m", "10m"):
        list(cfeature.COASTLINE.with_scale(sc).geometries())
        list(cfeature.BORDERS.with_scale(sc).geometries())
    list(cfeature.OCEAN.with_scale("50m").geometries())
    list(cfeature.LAND.with_scale("50m").geometries())
    list(cfeature.OCEAN.with_scale("10m").geometries())
    list(cfeature.LAND.with_scale("10m").geometries())
    list(cfeature.LAKES.with_scale("10m").geometries())
    list(cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "10m", facecolor="none").geometries())

    run_dt = en_son_gfs_calistirmasini_bul(oturum)
    print(f"Aktif GFS güncellemesi: {run_dt.strftime('%Y-%m-%d %HZ')}")

    bolgeler = ["turkiye", "avrupa_lcc", "avrupa"]
    birikmis_yagis = None
    birikmis_kar = None
    gorevler = []
    basarili_adimlar = []

    with ProcessPoolExecutor(max_workers=4) as havuz:
        for step in ADIMLAR:
            print(f"İndiriliyor: +{step}h...")
            v = adim_verisi_indir(oturum, run_dt, step)
            if v is None:
                print(f"+{step}h henüz hazır değil, atlanıyor.")
                continue

            if birikmis_yagis is None:
                birikmis_yagis = v["apcp6"].copy()
                birikmis_kar = (v["apcp6"] * v["snow_mask"]).copy()
            else:
                birikmis_yagis = birikmis_yagis + v["apcp6"]
                birikmis_kar = birikmis_kar + (v["apcp6"] * v["snow_mask"])

            v["toplam_yagis"] = birikmis_yagis.copy()
            v["toplam_kar"] = birikmis_kar.copy()

            gorevler.append(havuz.submit(adim_haritalarini_ciz, (step, run_dt.isoformat(), v, bolgeler)))

        for g in gorevler:
            basarili_adimlar.append(g.result())

    basarili_adimlar.sort()
    simdi_tsi = datetime.now(timezone.utc) + timedelta(hours=3)
    meta = {
        "model": "gfs",
        "run_etiket": f"{run_dt.hour:02d}Z • {run_dt.day} {AYLAR[run_dt.month]} {run_dt.year}",
        "run_iso": run_dt.isoformat(),
        "guncellenme_tsi": simdi_tsi.strftime("%d.%m.%Y %H:%M TSİ"),
        "adimlar": basarili_adimlar,
        "bolgeler": bolgeler,
    }
    meta_yol = os.path.join(CIKTI_KOK, "data", "gfs_meta.json")
    os.makedirs(os.path.dirname(meta_yol), exist_ok=True)
    with open(meta_yol, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Tamamlandı! {len(basarili_adimlar)} tahmin adımı üretildi.")


if __name__ == "__main__":
    main()
