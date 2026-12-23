# biyonik-protez-robot-kol
> Kendi topladığımız EMG verisiyle biyomedikal protez el hareket sınıflandırma (k-NN vs. SVM), istatistiksel analizler (EDA, McNemar), seri port arayüzü ve gömülü kontrol kodları.


# EMG Kontrollü Biyonik El: Sıfırdan Yapım Rehberi

Bu rehberde kas sinyaliyle (EMG) çalışan bir protez eli adım adım yapacaksınız. AD8232 modülü kastaki sinyali okur, Deneyap Kart sinyali filtreleyip hareketi k-NN yöntemiyle tanır, PCA9685 sürücüsü de beş servoyu hareket ettirir. Bilgisayarda ise k-NN ile SVM'i karşılaştıracak ve eli bir simülasyonda izleyeceksiniz.

Donanımınız yoksa önce simülasyonu deneyebilirsiniz. Python 3 kurulu bir bilgisayarda, proje klasöründe şunu çalıştırmanız yeterlidir (Linux'ta tkinter eksikse `sudo apt install python3-tk`):

```bash
python arayüz.py
```

Gerçek eli yapmak için Deneyap Kart 1A v2 ve USB kablosu, AD8232 modülü ile elektrot pedleri, PCA9685 sürücü kartı, dört MG996R ve bir MG90S servo, 7,4 V 2S LiPo batarya, LM2596 voltaj düşürücü, 3B baskı el parçaları, misina, parmakları geri getiren elemanlar ve bağlantı kabloları gerekir.

## Eli monte edin

El parçalarını 3B yazıcıda basın (STL dosyaları bu depoda yer almaz). Parmak eklemlerini birleştirin, misinaları kanallardan geçirip servo kollarına bağlayın. Her parmağın serbest bırakıldığında açık konuma döndüğünü kontrol edin.

## Devreyi kurun

AD8232'nin `OUTPUT` ucunu kartın `A0`, `LO+` ucunu `A1`, `LO-` ucunu `A2` pinine bağlayın. Modülün `3.3V` ve `GND` uçları karttan beslenir. PCA9685'in `SDA`, `SCL`, `VCC` ve `GND` uçlarını kartın `SDA`, `SCL`, `3V3` ve `GND` uçlarına bağlayın.

Servoların gücü ayrı bir hattan gelir: bataryayı LM2596'ya, regülatörün çıkışını da PCA9685'in `V+` ve `GND` uçlarına bağlayın. **Servoları takmadan önce çıkışı multimetreyle 5–6 V'a ayarlayın.** Kart, sürücü ve regülatörün `GND` uçları ortak olmalıdır. Kart, servolar çalışırken resetleniyorsa daha yüksek akım verebilen bir regülatör kullanın.

Servoları sürücüye şu sırayla takın: kanal 0 serçe ve yüzük, kanal 1 orta, kanal 2 işaret, kanal 3 başparmak bükme, kanal 4 başparmak avuç (MG90S).

## Kartı programlayın

[Arduino IDE](https://www.arduino.cc/en/software) kurun. **Dosya → Tercihler → Ek Devre Kartları Yöneticisi URL'leri** alanına şu adresi ekleyin:

```
https://raw.githubusercontent.com/deneyapkart/deneyapkart-arduino-core/master/package_deneyapkart_index.json
```

Kart Yöneticisi'nden *Deneyap Geliştirme Kartları* paketini, Kütüphane Yöneticisi'nden *Adafruit PWM Servo Driver Library* kütüphanesini kurun. Ardından `kolun_çalıştıran_kod/deneme_seti_1.ino` dosyasını açın (IDE dosyayı aynı adlı klasöre taşımayı önerirse kabul edin), kart olarak **Deneyap Kart 1A v2** ve doğru portu seçip **Yükle**'ye basın.

## Elektrotları yerleştirin

Ön kol derisini temizleyip kurulayın. İki ölçüm elektrodunu kas liflerine paralel, referans elektrodunu ise dirsek gibi kemikli bir noktaya yapıştırın. Kabloların hareket etmemesine dikkat edin. **Elektrotlar vücudunuzdayken bilgisayarı şarj aletinden çıkarın ve şebekeye bağlı cihaz kullanmayın.**

## Eli kendi kasınıza göre eğitin

Seri Port Ekranı'nı 115200 hızında açın ve `e` göndererek eğitim moduna geçin. Sonra sırayla `0` (el serbest), `1` (hafif kasılma), `2` (yumruk) ve `3` (silindir kavrama) gönderin. Her rakamdan sonra yarım saniye içinde kasılıp 2 saniye sabit tutun. Bitince `w` ile örnekleri karta kaydedin ve `e` ile eğitim modundan çıkın.

Artık el kasınıza göre hareket eder. Hafif kasılmada `i` işaret, `k` kalem pozunu seçer. `p` kayıtlı örnek sayısını gösterir, `c` örnekleri siler (kalıcı olması için ardından `w` gönderin). Yeterli örnek yoksa kart sabit eşik değerlerini kullanır. Bir servo ters dönüyorsa koddaki `TERS` dizisini, hareket aralığı uygun değilse `SERVOMIN` ve `SERVOMAX` değerlerini değiştirin.

## Kendi verinizi toplayın (isteğe bağlı)

Depodaki `veri.xlsx` ile devam edebilirsiniz. Kendi verinizi toplamak isterseniz Windows ve Excel'de PLX-DAQ kurun, Seri Port Ekranı'nı kapatın ve PLX-DAQ'dan 115200 hızında bağlanın. `serbest`, `kalem`, `işaret`, `yumruk` ve `sılındır` hareketlerini ayrı ayrı yapın. Sütunların sağına `etiket` sütunu ekleyip her satıra hareketin adını aynen bu yazımla girin ve dosyayı, örnekteki sütun düzenini koruyarak `veri.xlsx` adıyla kaydedin.

## Python modellerini eğitin

`veri.xlsx` dosyasının bulunduğu klasörde bir sanal ortam oluşturun:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS (yalnızca size uyan satırı çalıştırın)

pip install pandas numpy scikit-learn joblib matplotlib openpyxl scipy
python ıkı_krslastrma.py
```

Program `knn_model.pkl` ve `svm_model.pkl` dosyalarını, tabloları ve grafikleri yeniden üretir. Sonuçlar `ciktilar_karsilastirma/` klasöründedir. Mevcut veriyle k-NN (k=17) %82,6, SVM (RBF, C=10, gamma=10) %82,9 test doğruluğu verir; aradaki fark istatistiksel olarak anlamlı değildir (McNemar p = 1,00).

## Bilmeniz gerekenler

Karttaki k-NN, bilgisayarda üretilen `.pkl` dosyalarını kullanmaz; kendi topladığı örneklerle 4 sınıf ve k=17 ile çalışır. Python modelleri ise kalem ve işareti ayırarak 5 sınıf kullanır. `arayüz.py` verisini kendi içinde taşıdığı için yeniden eğitim arayüzü değiştirmez. Sonuçlar elektrot yerine, yorgunluğa ve kullanıcıya göre değişebilir. Bu proje bir eğitim prototipidir, tıbbi cihaz değildir.
