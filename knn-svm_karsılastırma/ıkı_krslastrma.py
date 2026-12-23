"""k-NN ve SVM sınıflandırıcılarını aynı veri bölmesinde eğitir ve karşılaştırır.

Çalıştırma:  python knn_svm_karsilastirma.py
Gerekli:     pip install pandas numpy scikit-learn joblib matplotlib openpyxl scipy
Girdi:       veri.xlsx (kodla aynı klasörde)
Çıktılar:    ciktilar_karsilastirma/ klasörü (tablolar .csv, grafikler .png),
             knn_model.pkl ve svm_model.pkl
"""
import os
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             precision_recall_fscore_support)

DOSYA = "veri.xlsx"
CIKTI = "ciktilar_karsilastirma"
os.makedirs(CIKTI, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

ORAN_EGITIM = 0.70          # eğitim %70, doğrulama %15, test %15 (kalan)
ORAN_DOGRULAMA = 0.15

# ------------------------------------------------------------------
# 1) Veriyi oku ve temizle (knn_egit.py ile aynı)
# ------------------------------------------------------------------
df = pd.read_excel(DOSYA, header=0)
df = df.dropna(axis=1, how="all")
df.columns = ["zaman", "ham", "filtreli", "zarf", "kalman", "knn", "durum", "etiket"]
ham_satir = len(df)
df = df[df["etiket"] != "etiket"].copy()
for c in ["zaman", "ham", "filtreli", "zarf", "kalman"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["zarf", "kalman", "etiket"]).reset_index(drop=True)
df["etiket"] = df["etiket"].str.strip().str.lower()
print(f"Okunan satır: {ham_satir}, temizlenen satır sonrası: {len(df)}")

SIRA = ["serbest", "kalem", "işaret", "yumruk", "sılındır"]
SIRA = [s for s in SIRA if s in df["etiket"].unique()]

# ------------------------------------------------------------------
# 2) Özellikler ve zamansal bölme (her hareketin ilk %70'i eğitim...)
# ------------------------------------------------------------------
df["egim"] = df.groupby("etiket")["kalman"].diff().fillna(0)
OZELLIKLER = ["kalman", "zarf", "egim"]
X, y = df[OZELLIKLER], df["etiket"]

sira = df.groupby("etiket").cumcount()
boyut = df.groupby("etiket")["etiket"].transform("size")
oran = sira / boyut
egitim_m = oran < ORAN_EGITIM
dogrulama_m = (oran >= ORAN_EGITIM) & (oran < ORAN_EGITIM + ORAN_DOGRULAMA)
test_m = oran >= ORAN_EGITIM + ORAN_DOGRULAMA
X_train, y_train = X[egitim_m], y[egitim_m]
X_val, y_val = X[dogrulama_m], y[dogrulama_m]
X_test, y_test = X[test_m], y[test_m]
print(f"Eğitim: {len(X_train)}  Doğrulama: {len(X_val)}  Test: {len(X_test)}\n")

def olc_fit(model, Xa, ya):
    t0 = time.perf_counter(); model.fit(Xa, ya); return time.perf_counter() - t0

# ------------------------------------------------------------------
# 3) k-NN: en iyi k'yı doğrulama kümesinde seç
# ------------------------------------------------------------------
k_listesi = list(range(1, 22, 2))
knn_kayit = []
for k in k_listesi:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    s = olc_fit(m, X_train, y_train)
    knn_kayit.append({"k": k,
                      "egitim_dogruluk": accuracy_score(y_train, m.predict(X_train)),
                      "dogrulama_dogruluk": accuracy_score(y_val, m.predict(X_val)),
                      "egitim_suresi_ms": s * 1000})
knn_tablo = pd.DataFrame(knn_kayit).round(4)
print("k-NN k taraması:\n", knn_tablo, "\n")
en_iyi_k = int(knn_tablo.loc[knn_tablo["dogrulama_dogruluk"].idxmax(), "k"])
print(f"k-NN: seçilen k = {en_iyi_k}\n")
knn_tablo.to_csv(os.path.join(CIKTI, "knn_k_taramasi.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------
# 4) SVM: çekirdek, C ve gamma'yı doğrulama kümesinde seç
# ------------------------------------------------------------------
C_listesi = [0.1, 1, 10, 100, 1000]
gamma_listesi = [0.01, 0.1, 1, 10]
svm_kayit = []
for C in C_listesi:                       # doğrusal çekirdek (gamma yok)
    m = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C))
    s = olc_fit(m, X_train, y_train)
    svm_kayit.append({"cekirdek": "linear", "C": C, "gamma": np.nan,
                      "egitim_dogruluk": accuracy_score(y_train, m.predict(X_train)),
                      "dogrulama_dogruluk": accuracy_score(y_val, m.predict(X_val)),
                      "egitim_suresi_ms": s * 1000})
for C in C_listesi:                       # RBF çekirdek
    for g in gamma_listesi:
        m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma=g))
        s = olc_fit(m, X_train, y_train)
        svm_kayit.append({"cekirdek": "rbf", "C": C, "gamma": g,
                          "egitim_dogruluk": accuracy_score(y_train, m.predict(X_train)),
                          "dogrulama_dogruluk": accuracy_score(y_val, m.predict(X_val)),
                          "egitim_suresi_ms": s * 1000})
svm_tablo = pd.DataFrame(svm_kayit).round(4)
print("SVM hiperparametre taraması (doğrulamaya göre ilk 10):\n",
      svm_tablo.sort_values("dogrulama_dogruluk", ascending=False).head(10), "\n")
svm_tablo.to_csv(os.path.join(CIKTI, "svm_tarama.csv"), index=False, encoding="utf-8-sig")
en = svm_tablo.loc[svm_tablo["dogrulama_dogruluk"].idxmax()]
svm_param = {"kernel": en["cekirdek"], "C": float(en["C"])}
if en["cekirdek"] == "rbf":
    svm_param["gamma"] = float(en["gamma"])
print("SVM: seçilen parametreler =", svm_param, "\n")

# ------------------------------------------------------------------
# 5) Test: eğitim+doğrulama birleştirilir, test kümesine bir kez bakılır
# ------------------------------------------------------------------
X_tum = pd.concat([X_train, X_val]); y_tum = pd.concat([y_train, y_val])
modeller = {
    f"k-NN (k={en_iyi_k})": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=en_iyi_k)),
    "SVM (" + ", ".join(f"{a}={b}" for a, b in svm_param.items()) + ")":
        make_pipeline(StandardScaler(), SVC(**svm_param)),
}
etiketler = [s for s in SIRA if s in set(y_test)]
tahminler, ozet, sinif_f1, cmler = {}, [], {}, {}
for ad, m in modeller.items():
    egitim_s = olc_fit(m, X_tum, y_tum)
    t0 = time.perf_counter(); tah = m.predict(X_test); tahmin_s = time.perf_counter() - t0
    tahminler[ad] = tah
    p, r, f, _ = precision_recall_fscore_support(y_test, tah, labels=etiketler, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_test, tah, labels=etiketler, average="weighted", zero_division=0)
    ozet.append({"Model": ad,
                 "Test doğruluk": accuracy_score(y_test, tah),
                 "Makro kesinlik": p, "Makro duyarlılık": r, "Makro F1": f,
                 "Ağırlıklı F1": fw,
                 "Eğitim süresi (ms)": egitim_s * 1000,
                 "Tahmin süresi (ms)": tahmin_s * 1000,
                 "Tahmin/örnek (µs)": tahmin_s / len(X_test) * 1e6})
    cmler[ad] = confusion_matrix(y_test, tah, labels=etiketler)
    rap = pd.DataFrame(classification_report(y_test, tah, labels=etiketler,
                                             output_dict=True, zero_division=0)).T.round(3)
    sinif_f1[ad] = rap.loc[etiketler, ["precision", "recall", "f1-score", "support"]]
    rap.to_csv(os.path.join(CIKTI, "metrikler_" + ad.split()[0].lower() + ".csv"), encoding="utf-8-sig")
    print(f"=== {ad} ===")
    print("Karışıklık matrisi:\n", pd.DataFrame(cmler[ad], index=etiketler, columns=etiketler))
    print(classification_report(y_test, tah, labels=etiketler, zero_division=0))

ozet_tablo = pd.DataFrame(ozet).round(4)
print("KARŞILAŞTIRMA ÖZETİ:\n", ozet_tablo.to_string(index=False), "\n")
ozet_tablo.to_csv(os.path.join(CIKTI, "karsilastirma_ozet.csv"), index=False, encoding="utf-8-sig")

# Sınıf bazlı F1 karşılaştırma tablosu
adlar = list(modeller)
sinif_tablo = pd.DataFrame({"destek": sinif_f1[adlar[0]]["support"].astype(int)})
for ad in adlar:
    sinif_tablo[ad + " kesinlik"] = sinif_f1[ad]["precision"]
    sinif_tablo[ad + " duyarlılık"] = sinif_f1[ad]["recall"]
    sinif_tablo[ad + " F1"] = sinif_f1[ad]["f1-score"]
print("Sınıf bazlı karşılaştırma:\n", sinif_tablo, "\n")
sinif_tablo.to_csv(os.path.join(CIKTI, "karsilastirma_sinif_bazli.csv"), encoding="utf-8-sig")

# İki modelin aynı test örneklerinde doğru/yanlış dağılımı + McNemar (kesin iki yönlü)
d1 = tahminler[adlar[0]] == y_test.values
d2 = tahminler[adlar[1]] == y_test.values
b = int((d1 & ~d2).sum())      # yalnız k-NN doğru
c = int((~d1 & d2).sum())      # yalnız SVM doğru
print(f"İkisi de doğru: {int((d1 & d2).sum())}, ikisi de yanlış: {int((~d1 & ~d2).sum())}, "
      f"yalnız k-NN doğru: {b}, yalnız SVM doğru: {c}")
try:
    from scipy.stats import binomtest
    n = b + c
    p_deger = binomtest(min(b, c), n, 0.5).pvalue if n > 0 else 1.0
    print(f"McNemar (kesin) p-değeri = {p_deger:.4f}  (p < 0.05 ise fark anlamlı)\n")
except Exception:
    p_deger = float("nan"); print("scipy yok: McNemar testi atlandı\n")
pd.DataFrame([{"ikisi_dogru": int((d1 & d2).sum()), "ikisi_yanlis": int((~d1 & ~d2).sum()),
               "sadece_knn_dogru": b, "sadece_svm_dogru": c, "mcnemar_p": p_deger}]
             ).to_csv(os.path.join(CIKTI, "mcnemar.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------
# 6) Grafikler
# ------------------------------------------------------------------
# (a) k-NN: k grafiği
plt.figure(figsize=(7, 4.5))
plt.plot(knn_tablo["k"], knn_tablo["egitim_dogruluk"], marker="o", label="Eğitim")
plt.plot(knn_tablo["k"], knn_tablo["dogrulama_dogruluk"], marker="s", label="Doğrulama")
plt.axvline(en_iyi_k, color="gray", linestyle="--", label=f"Seçilen k = {en_iyi_k}")
plt.xlabel("k (komşu sayısı)"); plt.ylabel("Doğruluk"); plt.xticks(k_listesi)
plt.title("k-NN: k değerine göre doğruluk"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "knn_k_grafigi.png"), dpi=150); plt.close()

# (b) SVM: RBF için C-gamma doğrulama doğruluğu ısı haritası
rbf = svm_tablo[svm_tablo["cekirdek"] == "rbf"].pivot(index="C", columns="gamma", values="dogrulama_dogruluk")
fig, ax = plt.subplots(figsize=(6.2, 4.8))
im = ax.imshow(rbf.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(rbf.columns))); ax.set_xticklabels(rbf.columns)
ax.set_yticks(range(len(rbf.index))); ax.set_yticklabels(rbf.index)
ax.set_xlabel("gamma"); ax.set_ylabel("C"); ax.set_title("SVM (RBF): doğrulama doğruluğu")
for i in range(rbf.shape[0]):
    for j in range(rbf.shape[1]):
        ax.text(j, i, f"{rbf.values[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
fig.colorbar(im); plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "svm_isi_haritasi.png"), dpi=150); plt.close()

# (c) Yan yana karışıklık matrisleri
fig, eks = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, ad in zip(eks, adlar):
    cm = cmler[ad]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(etiketler))); ax.set_yticks(range(len(etiketler)))
    ax.set_xticklabels(etiketler, rotation=30); ax.set_yticklabels(etiketler)
    ax.set_xlabel("Tahmin edilen"); ax.set_ylabel("Gerçek")
    acc = accuracy_score(y_test, tahminler[ad])
    ax.set_title(f"{ad}\ntest doğruluk = {acc:.3f}", fontsize=10)
    for i in range(len(etiketler)):
        for j in range(len(etiketler)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "karisiklik_matrisleri.png"), dpi=150); plt.close()

# (d) Sınıf bazlı F1 çubuk grafiği
x = np.arange(len(etiketler)); w = 0.38
plt.figure(figsize=(8, 4.5))
for i, ad in enumerate(adlar):
    plt.bar(x + (i - 0.5) * w, sinif_f1[ad]["f1-score"].values, w, label=ad)
plt.xticks(x, etiketler); plt.ylim(0, 1.05); plt.ylabel("F1-skor")
plt.title("Sınıf bazlı F1-skor karşılaştırması (test)")
plt.legend(fontsize=8); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "sinif_f1_karsilastirma.png"), dpi=150); plt.close()

# (e) Genel metrik çubuk grafiği
metrikler = ["Test doğruluk", "Makro kesinlik", "Makro duyarlılık", "Makro F1"]
plt.figure(figsize=(8, 4.5))
for i, ad in enumerate(adlar):
    degerler = ozet_tablo.loc[ozet_tablo["Model"] == ad, metrikler].values[0]
    plt.bar(np.arange(len(metrikler)) + (i - 0.5) * w, degerler, w, label=ad)
plt.xticks(range(len(metrikler)), metrikler); plt.ylim(0, 1.05)
plt.title("Genel metrik karşılaştırması (test)"); plt.legend(fontsize=8)
plt.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "genel_metrik_karsilastirma.png"), dpi=150); plt.close()

# ------------------------------------------------------------------
# 7) Son modelleri tüm veriyle eğit ve kaydet
# ------------------------------------------------------------------
for ad, m in modeller.items():
    m.fit(X, y)
    dosya = "knn_model.pkl" if ad.startswith("k-NN") else "svm_model.pkl"
    joblib.dump(m, dosya)
    print("Model kaydedildi:", dosya)
print(f"Tablolar ve grafikler '{CIKTI}' klasörüne kaydedildi.")