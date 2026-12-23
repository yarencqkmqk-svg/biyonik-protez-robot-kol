// EMG kontrollu biyonik el protezi - Deneyap Kart 1A V2 + AD8232 + PCA9685
// 500 Hz ornekleme, medyan filtre, 20 Hz HPF, 50 Hz Notch, 8 Hz LPF zarf, Kalman (~50 ms)
// + KNN (k en yakin komsu) siniflandirici: seviye karari artik ogrenilmis orneklerle verilir.

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <Preferences.h>

// ===== Pinler =====
const int EMG_PIN  = A0;   // AD8232 OUT
const int LO_PLUS  = A1;   // AD8232 LO+
const int LO_MINUS = A2;   // AD8232 LO-

const float FS = 500.0;               // ornekleme frekansi (Hz)
const unsigned long TS_US = 2000;     // 1/500 s = 2000 mikrosaniye

// ===== Filtre ayarlari =====
const float KALMAN_TAU_MS = 50.0;
const float ZARF_LPF_HZ   = 8.0;
const int   YAZ_ARALIK_MS = 100;
const int   YAZ_ESIK      = YAZ_ARALIK_MS * 1000 / TS_US;   // 50 ornek

const int MEDYAN_N = 5;               // tek sayi: 3, 5, 7

// =====================================================================
//                              KNN AYARLARI
// =====================================================================
const int   KNN_K            = 5;      // komsu sayisi (tek sayi sec)
const int   SINIF_SAYISI     = 4;      // 0 serbest, 1 dusuk, 2 yumruk, 3 silindir
const int   OZELLIK_SAYISI   = 3;      // [kalman, ortalama zarf (100 ms), kalman egimi (100 ms)]
const int   ORNEK_SINIR      = 40;     // sinif basina en fazla ornek
const int   MAX_ORNEK        = SINIF_SAYISI * ORNEK_SINIR;
const int   PENCERE_N        = 5;      // 5 adim x 20 ms = 100 ms ozellik penceresi
const unsigned long KAYIT_BEKLEME_MS = 500;   // kayit baslayinca kasilmak icin taninan sure
const unsigned long KAYIT_SURE_MS    = 2000;  // gercek kayit suresi
const int   KAYIT_ADIM_ARALIK = 3;     // her 3 karar adiminda (60 ms) 1 ornek -> ~33 ornek

// =====================================================================
//                      PROTEZ EL AYARLARI (BURADAN KALIBRE ET)
// =====================================================================

// ---- PCA9685 ----
const uint8_t PCA_ADRES = 0x40;
const int KANAL_SAYISI  = 5;
// Kanal: 0 = Serce+Yuzuk, 1 = Orta, 2 = Isaret, 3 = Basparmak bukme, 4 = Basparmak avuc (opozisyon)

const int MG996R_MIN = 130;
const int MG996R_MAX = 540;
const int MG90S_MIN  = 130;
const int MG90S_MAX  = 540;

const int SERVOMIN[KANAL_SAYISI] = {MG996R_MIN, MG996R_MIN, MG996R_MIN, MG996R_MIN, MG90S_MIN};
const int SERVOMAX[KANAL_SAYISI] = {MG996R_MAX, MG996R_MAX, MG996R_MAX, MG996R_MAX, MG90S_MAX};

const bool TERS[KANAL_SAYISI] = {false, false, false, false, false};
const float ACI_MAX[KANAL_SAYISI] = {180, 180, 180, 180, 45};

// ---- Yumusak gecis ----
const bool  RAMPA_AKTIF = true;
const float HIZ_DERECE_SN[KANAL_SAYISI] = {500.0, 500.0, 500.0, 500.0, 300.0};

// ---- Zamanlama ----
const unsigned long SERVO_ARALIK_MS = 20;
const unsigned long DEBOUNCE_YUKARI_MS[3] = {      100,       80,        400 };
const unsigned long DEBOUNCE_ASAGI_MS[3]  = {      150,       150,       250 };
const unsigned long MIN_DURUM_MS    = 120;
const unsigned long ISINMA_MS       = 1500;
const unsigned long BASPARMAK_ZAMAN_ASIMI_MS = 500;

// ---- Yedek esikler (KNN icin yeterli veri yokken kullanilir) ----
const float ESIK_YUKARI[3] = {15.0, 75.0, 175.0};
const float ESIK_ASAGI[3]  = {10.0, 65.0, 140.0};

// ---- Pozlar ----
const float SILINDIR_ORAN = 0.78;

enum PozIndex { POZ_SERBEST, POZ_ISARET, POZ_KALEM, POZ_YUMRUK, POZ_SILINDIR, POZ_SAYISI };

const float POZ[POZ_SAYISI][KANAL_SAYISI] = {
  /* SERBEST  */ {  0,     0,     0,     0,     0 },
  /* ISARET   */ { 180,   180,    0,    150,    45 },
  /* KALEM    */ {  0,     0,    100,    90,    35 },
  /* YUMRUK   */ { 180,   180,   180,   180,    45 },
  /* SILINDIR */ { 180 * SILINDIR_ORAN, 180 * SILINDIR_ORAN, 180 * SILINDIR_ORAN, 180 * SILINDIR_ORAN, 25 }
};

enum DusukMod { MOD_ISARET, MOD_KALEM };
DusukMod dusukMod = MOD_ISARET;

#define MOD_BUTON_KULLAN 0
#if MOD_BUTON_KULLAN
const int MOD_BUTON_PIN = D0;
bool butonOnceki = HIGH;
#endif

// =====================================================================

// ===================== Medyan filtre =====================
struct Medyan {
  float buf[MEDYAN_N];
  int idx = 0;
  bool hazir = false;

  void sifirla() { hazir = false; idx = 0; }

  float process(float x) {
    if (!hazir) {
      for (int i = 0; i < MEDYAN_N; i++) buf[i] = x;
      hazir = true;
      idx = 0;
    } else {
      buf[idx] = x;
      idx = (idx + 1) % MEDYAN_N;
    }
    float s[MEDYAN_N];
    for (int i = 0; i < MEDYAN_N; i++) s[i] = buf[i];
    for (int i = 1; i < MEDYAN_N; i++) {
      float v = s[i];
      int j = i - 1;
      while (j >= 0 && s[j] > v) { s[j + 1] = s[j]; j--; }
      s[j + 1] = v;
    }
    return s[MEDYAN_N / 2];
  }
};

// ===================== Biquad filtre =====================
struct Biquad {
  float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
  float process(float x) {
    float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
};

enum FiltreTipi { TIP_LPF, TIP_HPF, TIP_NOTCH };

void tasarla(Biquad &f, FiltreTipi tip, float f0, float Q) {
  float w0 = 2.0 * PI * f0 / FS;
  float c = cos(w0), al = sin(w0) / (2.0 * Q), a0 = 1.0 + al;
  float b0, b1, b2;
  if (tip == TIP_LPF)      { b0 = (1 - c) / 2; b1 = 1 - c;    b2 = b0; }
  else if (tip == TIP_HPF) { b0 = (1 + c) / 2; b1 = -(1 + c); b2 = b0; }
  else                     { b0 = 1;           b1 = -2 * c;   b2 = 1;  }
  f.b0 = b0 / a0; f.b1 = b1 / a0; f.b2 = b2 / a0;
  f.a1 = -2 * c / a0; f.a2 = (1 - al) / a0;
  f.z1 = f.z2 = 0;
}

// ===================== Kalman filtresi (1 boyutlu) =====================
struct Kalman {
  float x = 0, P = 1, Q = 0.0004, R = 1.0;
  bool hazir = false;

  void ayarla(float tauMs) {
    float K = (TS_US / 1000.0) / tauMs;
    R = 1.0;
    Q = R * K * K / (1.0 - K);
  }

  void sifirla() { hazir = false; }

  float process(float z) {
    if (!hazir) { x = z; P = R; hazir = true; return x; }
    P += Q;
    float K = P / (P + R);
    x += K * (z - x);
    P *= (1.0 - K);
    return x;
  }
};

Medyan medyan;
Biquad hpf, notch, envLpf;
Kalman kalman;

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(PCA_ADRES);
Preferences prefs;

unsigned long sonraki;
int yazSayac   = 0;
int uyariSayac = 0;

// ===================== Servo / durum degiskenleri =====================
float aciSimdi[KANAL_SAYISI];
float aciHedef[KANAL_SAYISI];
int   sonTick[KANAL_SAYISI];

int  seviye = 0;
int  adaySeviye = 0;
bool adayVar = false;
unsigned long adayBaslangic = 0;
unsigned long sonDegisim = 0;
unsigned long sonServoZaman = 0;
unsigned long isinmaBitis = 0;

bool basparmakBekle = false;
unsigned long bekleBasla = 0;

bool elektrotKopukOnceki = false;
float sonKal = 0;
float sonZarf = 0;

// ===================== KNN veri yapilari =====================
struct Ornek {
  float f[OZELLIK_SAYISI];
  uint8_t s;
};

Ornek ornek[MAX_ORNEK];
int ornekSayisi = 0;

float ozStd[OZELLIK_SAYISI] = {1, 1, 1};   // standartlastirma icin std
bool  istatGuncel = false;

float zarfPencere[PENCERE_N];
float kalPencere[PENCERE_N];
int   pencereIdx = 0;
int   pencereDolu = 0;

int   knnSonuc = -1;               // son KNN cikisi (-1: veri yetersiz)

bool  egitimModu = false;
int   kayitSinif = -1;
unsigned long kayitBasla = 0;
unsigned long kayitBitis = 0;
int   kayitAdim = 0;

// ===================== Servo fonksiyonlari =====================
int aciToTick(int kanal, float aci) {
  if (aci < 0) aci = 0;
  if (aci > ACI_MAX[kanal]) aci = ACI_MAX[kanal];
  float oran = aci / 180.0;
  if (TERS[kanal]) oran = 1.0 - oran;
  return (int)(SERVOMIN[kanal] + oran * (SERVOMAX[kanal] - SERVOMIN[kanal]) + 0.5);
}

void servoYaz(int kanal) {
  int t = aciToTick(kanal, aciSimdi[kanal]);
  if (t != sonTick[kanal]) {
    pwm.setPWM(kanal, 0, t);
    sonTick[kanal] = t;
  }
}

void hedefleriAyarla() {
  int poz;
  if (seviye == 0)      poz = POZ_SERBEST;
  else if (seviye == 1) poz = (dusukMod == MOD_KALEM) ? POZ_KALEM : POZ_ISARET;
  else if (seviye == 2) poz = POZ_YUMRUK;
  else                  poz = POZ_SILINDIR;

  for (int k = 0; k < KANAL_SAYISI; k++) {
    float a = POZ[poz][k];
    if (a > ACI_MAX[k]) a = ACI_MAX[k];
    aciHedef[k] = a;
  }
}

void seviyeDegistir(int yeni, unsigned long simdi) {
  int eski = seviye;
  seviye = yeni;
  sonDegisim = simdi;
  hedefleriAyarla();
  Serial.print("seviye: "); Serial.print(eski);
  Serial.print(" -> ");     Serial.print(yeni);
  Serial.print("  kalman="); Serial.println(sonKal);
  if (yeni >= 2 && yeni > eski) {
    basparmakBekle = true;
    bekleBasla = simdi;
  }
  if (yeni < 2) basparmakBekle = false;
}

void modAyarla(DusukMod m) {
  if (m == dusukMod) return;
  dusukMod = m;
  if (seviye == 1) hedefleriAyarla();
  Serial.println(m == MOD_KALEM ? "mod: KALEM" : "mod: ISARET");
}

// ===================== KNN =====================

// Her karar adiminda (20 ms) pencereyi guncelle
void ozellikGuncelle(float zarf, float kal) {
  zarfPencere[pencereIdx] = zarf;
  kalPencere[pencereIdx]  = kal;
  pencereIdx = (pencereIdx + 1) % PENCERE_N;
  if (pencereDolu < PENCERE_N) pencereDolu++;
}

void pencereSifirla() {
  pencereIdx = 0;
  pencereDolu = 0;
}

// Ozellik vektoru: [kalman, son 100 ms ortalama zarf, kalman egimi]
bool ozellikCikar(float f[OZELLIK_SAYISI]) {
  if (pencereDolu < PENCERE_N) return false;
  float toplam = 0;
  for (int i = 0; i < PENCERE_N; i++) toplam += zarfPencere[i];
  int enEski = pencereIdx;                         // halka tamponda en eski deger
  int enYeni = (pencereIdx + PENCERE_N - 1) % PENCERE_N;
  f[0] = kalPencere[enYeni];
  f[1] = toplam / PENCERE_N;
  f[2] = kalPencere[enYeni] - kalPencere[enEski];
  return true;
}

int sinifSayisiOrnek(int c) {
  int n = 0;
  for (int i = 0; i < ornekSayisi; i++) if (ornek[i].s == c) n++;
  return n;
}

void sinifiSil(int c) {
  int j = 0;
  for (int i = 0; i < ornekSayisi; i++) {
    if (ornek[i].s != c) ornek[j++] = ornek[i];
  }
  ornekSayisi = j;
  istatGuncel = false;
}

void ornekEkle(int c, const float f[OZELLIK_SAYISI]) {
  if (ornekSayisi >= MAX_ORNEK) return;
  if (sinifSayisiOrnek(c) >= ORNEK_SINIR) return;
  for (int k = 0; k < OZELLIK_SAYISI; k++) ornek[ornekSayisi].f[k] = f[k];
  ornek[ornekSayisi].s = c;
  ornekSayisi++;
  istatGuncel = false;
}

// Her ozelligin standart sapmasi (uzaklikta olcek farkini yok etmek icin)
void istatistikHesapla() {
  for (int k = 0; k < OZELLIK_SAYISI; k++) {
    float m = 0;
    for (int i = 0; i < ornekSayisi; i++) m += ornek[i].f[k];
    m /= max(ornekSayisi, 1);
    float v = 0;
    for (int i = 0; i < ornekSayisi; i++) {
      float d = ornek[i].f[k] - m;
      v += d * d;
    }
    v /= max(ornekSayisi, 1);
    float sd = sqrt(v);
    ozStd[k] = (sd < 1e-3) ? 1.0 : sd;
  }
  istatGuncel = true;
}

bool knnHazirMi() {
  if (ornekSayisi < KNN_K) return false;
  int sinifVar = 0;
  for (int c = 0; c < SINIF_SAYISI; c++) if (sinifSayisiOrnek(c) > 0) sinifVar++;
  return sinifVar >= 2;
}

// K en yakin komsuyu bul, cogunluk oyu ile sinifi dondur (-1: yapilamadi)
int knnSiniflandir(const float f[OZELLIK_SAYISI]) {
  if (!knnHazirMi()) return -1;
  if (!istatGuncel) istatistikHesapla();

  float enKucukD[KNN_K];
  int   enKucukS[KNN_K];
  int   bulunan = 0;

  for (int i = 0; i < ornekSayisi; i++) {
    float d = 0;
    for (int k = 0; k < OZELLIK_SAYISI; k++) {
      float fark = (f[k] - ornek[i].f[k]) / ozStd[k];
      d += fark * fark;                       // oklid uzakligi karesi
    }
    // d'yi K'lik sirali listeye ekle
    int pos;
    if (bulunan < KNN_K) { pos = bulunan++; }
    else if (d < enKucukD[KNN_K - 1]) { pos = KNN_K - 1; }
    else continue;
    while (pos > 0 && enKucukD[pos - 1] > d) {
      enKucukD[pos] = enKucukD[pos - 1];
      enKucukS[pos] = enKucukS[pos - 1];
      pos--;
    }
    enKucukD[pos] = d;
    enKucukS[pos] = ornek[i].s;
  }

  int   oy[SINIF_SAYISI]  = {0};
  float topD[SINIF_SAYISI] = {0};
  for (int i = 0; i < bulunan; i++) {
    oy[enKucukS[i]]++;
    topD[enKucukS[i]] += enKucukD[i];
  }
  int en = 0;
  for (int c = 1; c < SINIF_SAYISI; c++) {
    if (oy[c] > oy[en] || (oy[c] == oy[en] && oy[c] > 0 && topD[c] < topD[en])) en = c;
  }
  return en;
}

// ===================== Kalici hafiza =====================
void ornekleriKaydet() {
  prefs.begin("knn", false);
  prefs.putUInt("n", ornekSayisi);
  if (ornekSayisi > 0) prefs.putBytes("data", ornek, sizeof(Ornek) * ornekSayisi);
  prefs.end();
  Serial.print("KNN: kaydedildi, ornek = "); Serial.println(ornekSayisi);
}

void ornekleriYukle() {
  prefs.begin("knn", true);
  unsigned int n = prefs.getUInt("n", 0);
  if (n > 0 && n <= (unsigned int)MAX_ORNEK) {
    size_t okunan = prefs.getBytes("data", ornek, sizeof(Ornek) * n);
    ornekSayisi = (okunan == sizeof(Ornek) * n) ? n : 0;
  }
  prefs.end();
  istatGuncel = false;
  Serial.print("KNN: yuklendi, ornek = "); Serial.println(ornekSayisi);
}

void ornekDurumuYaz() {
  Serial.print("KNN ornekleri -> ");
  for (int c = 0; c < SINIF_SAYISI; c++) {
    Serial.print("sinif"); Serial.print(c); Serial.print(":"); Serial.print(sinifSayisiOrnek(c)); Serial.print(" ");
  }
  Serial.print("| hazir: "); Serial.println(knnHazirMi() ? "evet" : "hayir (yedek esik kullaniliyor)");
}

// Egitim sirasinda her karar adiminda cagrilir
void egitimAdimi(unsigned long simdi) {
  if (kayitSinif < 0) return;
  if (simdi >= kayitBitis) {
    Serial.print("kayit bitti, sinif "); Serial.print(kayitSinif);
    Serial.print(" ornek = "); Serial.println(sinifSayisiOrnek(kayitSinif));
    kayitSinif = -1;
    return;
  }
  if (simdi < kayitBasla) return;                 // kasilmak icin bekleme suresi
  if (++kayitAdim % KAYIT_ADIM_ARALIK != 0) return;
  float f[OZELLIK_SAYISI];
  if (ozellikCikar(f)) ornekEkle(kayitSinif, f);
}

void kayitBaslat(int c, unsigned long simdi) {
  sinifiSil(c);                                   // ayni sinifi yeniden kaydedince eskiyi degistir
  kayitSinif = c;
  kayitBasla = simdi + KAYIT_BEKLEME_MS;
  kayitBitis = kayitBasla + KAYIT_SURE_MS;
  kayitAdim = 0;
  Serial.print("sinif "); Serial.print(c);
  Serial.println(" icin kayit basliyor: kasilmaya hazirlan ve 2 sn tut");
}

// Karar: KNN (veri yoksa yedek esik), debounce + minimum bekleme ile
int adayHesapla(float kal, int s) {
  if (knnSonuc >= 0) return knnSonuc;
  // yedek: eski histerezisli esik mantigi
  while (s < 3 && kal >= ESIK_YUKARI[s]) s++;
  while (s > 0 && kal <  ESIK_ASAGI[s - 1]) s--;
  return s;
}

void kararVer(float kal, unsigned long simdi) {
  float f[OZELLIK_SAYISI];
  knnSonuc = ozellikCikar(f) ? knnSiniflandir(f) : -1;

  int aday = adayHesapla(kal, seviye);

  if (aday == seviye) {
    adayVar = false;
    return;
  }
  if (!adayVar || aday != adaySeviye) {
    adaySeviye = aday;
    adayBaslangic = simdi;
    adayVar = true;
    return;
  }
  unsigned long gerekli = (aday > seviye) ? DEBOUNCE_YUKARI_MS[aday - 1] : DEBOUNCE_ASAGI_MS[seviye - 1];
  if ((simdi - adayBaslangic >= gerekli) && (simdi - sonDegisim >= MIN_DURUM_MS)) {
    seviyeDegistir(aday, simdi);
    adayVar = false;
  }
}

// ===================== Servo guncelleme =====================
void servoGuncelle(unsigned long simdi) {
  static unsigned long sonRampaZaman = 0;
  float dt = (sonRampaZaman == 0) ? (SERVO_ARALIK_MS / 1000.0f) : (simdi - sonRampaZaman) / 1000.0f;
  if (dt > 0.1f) dt = 0.1f;
  sonRampaZaman = simdi;

  if (basparmakBekle) {
    bool basparmakTamam = fabs(aciSimdi[4] - aciHedef[4]) <= 2.0;
    if (basparmakTamam || (simdi - bekleBasla > BASPARMAK_ZAMAN_ASIMI_MS)) basparmakBekle = false;
  }

  for (int k = 0; k < KANAL_SAYISI; k++) {
    if (basparmakBekle && k < 4) continue;

    float fark = aciHedef[k] - aciSimdi[k];
    float adim = HIZ_DERECE_SN[k] * dt;
    if (!RAMPA_AKTIF || fabs(fark) <= adim) {
      aciSimdi[k] = aciHedef[k];
    } else {
      aciSimdi[k] += (fark > 0) ? adim : -adim;
    }
    servoYaz(k);
  }
}

// Seri komut / buton okuma
void kullaniciGirdisi(unsigned long simdi) {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'i' || c == 'I') modAyarla(MOD_ISARET);
    else if (c == 'k' || c == 'K') modAyarla(MOD_KALEM);
    else if (c == 'e' || c == 'E') {
      egitimModu = !egitimModu;
      kayitSinif = -1;
      adayVar = false;
      if (egitimModu) {
        seviyeDegistir(0, simdi);                  // el acik, karar kapali
        Serial.println("EGITIM MODU ACIK: 0-3 tuslariyla ornek topla, 'w' ile kaydet");
      } else {
        Serial.println("EGITIM MODU KAPALI");
        ornekDurumuYaz();
      }
    }
    else if (c >= '0' && c <= '3' && egitimModu) kayitBaslat(c - '0', simdi);
    else if (c == 'w' || c == 'W') ornekleriKaydet();
    else if (c == 'c' || c == 'C') {
      ornekSayisi = 0; istatGuncel = false;
      Serial.println("KNN: tum ornekler silindi (RAM). Kalici hafiza icin 'w' bas.");
    }
    else if (c == 'p' || c == 'P') ornekDurumuYaz();
  }
#if MOD_BUTON_KULLAN
  bool b = digitalRead(MOD_BUTON_PIN);
  if (butonOnceki == HIGH && b == LOW) {
    modAyarla(dusukMod == MOD_ISARET ? MOD_KALEM : MOD_ISARET);
  }
  butonOnceki = b;
#endif
}

void setup() {
  Serial.begin(115200);
  Serial.println("CLEARDATA");
  Serial.println("LABEL,Zaman,Ham,Filtreli,Zarf,Kalman,KNN,Durum");
  Serial.println("RESETTIMER");
  
  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);
#if MOD_BUTON_KULLAN
  pinMode(MOD_BUTON_PIN, INPUT_PULLUP);
#endif

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  tasarla(hpf,    TIP_HPF,   20.0, 0.7071);
  tasarla(notch,  TIP_NOTCH, 50.0, 5.0);
  tasarla(envLpf, TIP_LPF,   ZARF_LPF_HZ, 0.7071);
  kalman.ayarla(KALMAN_TAU_MS);

  Wire.begin();
  Wire.setClock(400000);
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);
  delay(10);

  seviye = 0;
  for (int k = 0; k < KANAL_SAYISI; k++) {
    sonTick[k] = -1;
    aciSimdi[k] = POZ[POZ_SERBEST][k];
    aciHedef[k] = aciSimdi[k];
    servoYaz(k);
  }

  ornekleriYukle();                          // daha once kaydedilmis KNN ornekleri
  ornekDurumuYaz();

  unsigned long simdi = millis();
  sonDegisim = simdi;
  sonServoZaman = simdi;
  isinmaBitis = simdi + ISINMA_MS;

  sonraki = micros();
}

void loop() {
  unsigned long us = micros();
  if ((long)(us - sonraki) < 0) return;
  if ((long)(us - sonraki) > 10 * (long)TS_US) sonraki = us;
  sonraki += TS_US;

  unsigned long simdi = millis();
  bool elektrotKopuk = (digitalRead(LO_PLUS) == HIGH || digitalRead(LO_MINUS) == HIGH);
  float kal = 0;

  if (elektrotKopuk) {
    medyan.sifirla();
    kalman.sifirla();
    pencereSifirla();
    kayitSinif = -1;
    knnSonuc = -1;
    if (!elektrotKopukOnceki) {
      seviye = 0;
      adayVar = false;
      basparmakBekle = false;
      sonDegisim = simdi;
      hedefleriAyarla();
    }
    if (++uyariSayac >= 100) {
      uyariSayac = 0;
      Serial.println("elektrot bagli degil");
    }
  } else {
    if (elektrotKopukOnceki) isinmaBitis = simdi + ISINMA_MS;
    uyariSayac = 0;

    float ham      = analogRead(EMG_PIN);
    float temiz    = medyan.process(ham);
    float filtreli = hpf.process(temiz);
    filtreli       = notch.process(filtreli);
    float zarf     = envLpf.process(fabs(filtreli));
    kal            = kalman.process(zarf);
    sonKal         = kal;
    sonZarf        = zarf;

    if (++yazSayac >= YAZ_ESIK) {
      yazSayac = 0;
      Serial.print("DATA,TIMER,");
      Serial.print(ham);
      Serial.print(",");
      Serial.print(filtreli);
      Serial.print(",");
      Serial.print(zarf);
      Serial.print(",");
      Serial.print(kal);
      Serial.print(",");
      Serial.print(knnSonuc * 50);   // -50 = veri yetersiz
      Serial.print(",");
      Serial.println(seviye * 50);
    }
  }
  elektrotKopukOnceki = elektrotKopuk;

  if (simdi - sonServoZaman >= SERVO_ARALIK_MS) {
    sonServoZaman = simdi;
    kullaniciGirdisi(simdi);
    if (!elektrotKopuk) {
      ozellikGuncelle(sonZarf, kal);             // 100 ms'lik ozellik penceresi
      if ((long)(simdi - isinmaBitis) >= 0) {
        if (egitimModu) egitimAdimi(simdi);      // egitimde ornek topla, karar verme
        else            kararVer(kal, simdi);    // normalde KNN ile karar ver
      }
    }
    servoGuncelle(simdi);
  }
}