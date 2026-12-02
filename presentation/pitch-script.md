# Pitch mətni — Intelligent Credit Risk Assessment Platform

Ümumi müddət: **~10 dəqiqə** · 6 spiker · danışıq sürəti ~115 söz/dəqiqə.
Hər blokda: kim danışır, nə qədər vaxt, ekranda nə olmalıdır, və danışılacaq mətn.
Ekrandakı rəqəmlərin hamısını oxumaq lazım deyil — mətn əsas rəqəmləri deyir, qrafik qalanını göstərir.
Model statusu: yeni model `xgb-frozenv2-20261202-c0b4bb4` **validasiyadan keçmiş namizəddir, təsdiqlənməyib**. Canlı bundle `xgb-20261125-e5bb45f`-dir.

| # | Bölmə | Spiker | Vaxt | Başlama |
|---|---|---|---|---|
| — | Giriş | Üzv 1 | 0:20 | 0:00 |
| 01 | Platforma vizyonu | Üzv 1 | 0:45 | 0:20 |
| 02 | Relyasion data | Üzv 2 | 0:50 | 1:05 |
| 03 | Drift və PSI | Üzv 2 | 0:50 | 1:55 |
| 04 | Sinif disbalansı | Üzv 3 | 0:40 | 2:45 |
| 05 | Feature engineering | Üzv 3 | 0:45 | 3:25 |
| 06 | Benchmark | Üzv 4 | 0:45 | 4:10 |
| 07 | XGBoost | Üzv 4 | 0:45 | 4:55 |
| 08 | Qiymətləndirmə | Üzv 5 | 0:50 | 5:40 |
| 09 | SHAP və fairness | Üzv 5 | 0:50 | 6:30 |
| 10 | FastAPI servisi | Üzv 6 | 0:45 | 7:20 |
| 11 | Mütəxəssis UI | Üzv 6 | 0:40 | 8:05 |
| 12 | İdarəetmə | Üzv 1 | 0:45 | 8:45 |
| — | Yekun | Üzv 1 | 0:10 | 9:30 |

Spikerlərin ümumi vaxtı: Üzv 1 ≈ 2:00 · Üzv 2 ≈ 1:40 · Üzv 3 ≈ 1:25 · Üzv 4 ≈ 1:30 · Üzv 5 ≈ 1:40 · Üzv 6 ≈ 1:25 (cəmi 9:40 + keçidlər ≈ 10 dəq).

---

## Giriş — Üzv 1 (0:20)
*Ekran: başlıq səhifəsi, 3D nüvə. Danışarkən scroll etmə.*

> Salam. Biz kredit müraciətinin defolt riskini qiymətləndirən platforma qurmuşuq. Bu sistem kredit mütəxəssisinə kömək edir — onun yerinə qərar vermir. Altı nəfər datadan interfeysə qədər bütün yolu və son təkmilləşdirmə işimizi göstərəcəyik.

---

## 01 · Platforma vizyonu — Üzv 1 (0:45)
*Ekran: 01-ə scroll. Pipeline paneli açılanda danış.*

> Kredit skorinqinin sualı sadədir: bu müraciətçinin borcunu qaytarmama ehtimalı nə qədərdir? Amma səhvlərin qiyməti eyni deyil. Defolt edəni təsdiqləsək, bank pul itirir. Etibarlı müştərini rədd etsək, gəlir və etimad itir.
>
> Ona görə sistem "bəli" və ya "xeyr" demir. O, kalibrasiya olunmuş ehtimal, Low, Medium və ya High bandı və səbəbləri verir. Qərarı insan verir.
>
> Arxitektura beş mərhələdir: data, feature-lar, kalibrasiya olunmuş model, izahlı skorinq, API və panel. Bu gün göstərdiyimiz yeni model validasiyadan keçib, amma hələ təsdiqlənməyib — canlı sistemdə köhnə model işləyir.

---

## 02 · Relyasion data — Üzv 2 (0:50)
*Ekran: 02. Cədvəl barları dolanda danış.*

> Home Credit dataseti yeddi cədvəldir. Əsas cədvəldə 307 min müraciət var, qalan altısı müştərinin keçmişidir: kredit bürosu, əvvəlki kreditlər, aylıq balanslar, taksit ödənişləri. Cəmi təxminən 58 milyon sətir.
>
> Hamısı one-to-many əlaqədədir, ona görə hər cədvəli əvvəlcə `SK_ID_CURR` səviyyəsinə aqreqasiya edir və hər join-dən sonra sətir sayını yoxlayırıq. Yalnız müraciət anına qədər məlum olan tarixçə qalır.
>
> Təkmilləşdirmədə 116 yeni sütun yaratdıq, modeldə 114-ü işləyir: son 3, 6 və 12 aylıq pəncərələr, gecikmə trendi, təsdiqlənmiş və rədd edilmiş müraciətlər, aktiv və bağlı büro kreditləri. Hamısı tək DuckDB faylındadır.

---

## 03 · Drift və PSI — Üzv 2 (0:50)
*Ekran: 03. PSI barları; ortadan sonra çıxarılan sütunlar sönür. Altda adversarial validasiya barları.*

> Sonra yoxladıq: train ilə test datası eyni paylanmadadırmı? Bunun üçün Population Stability Index istifadə etdik. 229 sütundan 13-ü ciddi sürüşmə göstərdi, və onların çoxu büro cədvəlindən gəlir.
>
> Səbəbi tapdıq: büro datası müştəri üzrə ya tam var, ya heç yoxdur — "nazik" və "tam" rejim. Train-də büro müştərilərinin 35%-i tam rejimdədir, test-də 99.98%-i. Ona görə 9 `bureau_balance` sütununu, sonra eyni siqnalı daşıyan büro annuitet sütunlarını çıxardıq.
>
> Düzünü deyək: train ilə test-i ayıran model hələ də 0.92 AUC alır. Qalan sürüşmənin mənbəyi tapılmayıb. Test datasını yalnız diaqnostika üçün istifadə edirik. Davamı Üzv 3-dədir.

---

## 04 · Sinif disbalansı — Üzv 3 (0:40)
*Ekran: 04. Donut və yaş barları.*

> Datada ən vacib fakt: müraciətlərin yalnız 8%-i defolt edir. Hamıya "problem yoxdur" deyən model 92% accuracy göstərir — və bir dənə də riskli müştəri tapmır.
>
> Buna görə accuracy-yə baxmırıq. ROC-AUC riskliləri sıralamağı, PR-AUC nadir defoltları tapmağı, kalibrasiya isə ehtimalın düzgünlüyünü ölçür. Təsadüfi modelin PR-AUC-u 0.081-dir — bu, müqayisə bazamızdır.
>
> Yaş artdıqca defolt dərəcəsi azalır: 30 yaşdan kiçiklərdə 11.3%, 60-dan yuxarılarda 5%. Bu, fairness auditində yenidən qarşımıza çıxacaq.

---

## 05 · Feature engineering — Üzv 3 (0:45)
*Ekran: 05. 3D divarda 23 mavi kub irəli çıxır, 114 sarı v2 kubu aşağıda.*

> Xam sütunlara 23 domen feature-ı və 114 tarixçə aqreqatı əlavə etdik — cəmi 354 feature, əvvəl 242 idi. Ən güclüləri xarici kredit skorlarının ortası, minimumu və hasilidir. Digərləri ödəniş yükünü ölçür — məsələn, kreditin müddəti və kreditin mal qiymətinə nisbəti.
>
> Daha 6 namizəd qrup və 11 çıxarma variantı sınadıq — qazanc vermədi, rədd etdik.
>
> Leakage yoxlanılıb: target matrisdə yoxdur, müraciətdən sonrakı məlumat yoxdur, cins sütunu modelə girmir. SHAP-a görə yeni qruplar əhəmiyyətin 19.5%-ini verir, heç bir feature dominant deyil. Modelləri Üzv 4 təqdim edəcək.

---

## 06 · Benchmark — Üzv 4 (0:45)
*Ekran: 06. Yuxarıda ilkin benchmark (242 feature), altda təkmilləşdirmə cədvəli (354 feature).*

> Bütün modelləri eyni şəraitdə sınadıq: eyni split, eyni beş fold, eyni feature-lar. İlkin benchmark-da, 242 feature ilə, logistic regression 0.767, random forest 0.763 verdi. Gradient boosting ailəsi önə keçdi: CatBoost 0.781, XGBoost 0.784, LightGBM 0.785, tuning-dən sonra XGBoost 0.787.
>
> Təkmilləşdirmədə 354 feature və beş seed ilə yenidən müqayisə etdik: XGBoost 0.7911, LightGBM 0.7908, CatBoost 0.7846. Ən yaxşı ansambl cəmi 0.0003 qazandırdı, bizim qəbul həddimiz isə 0.001-dir. Ona görə daha sadə, izahı və saxlanması asan olan tək modeli saxladıq.

---

## 07 · XGBoost — Üzv 4 (0:45)
*Ekran: 07. Hiperparametr cədvəli və təkmilləşdirmə addımları.*

> XGBoost ağacları ardıcıl qurur: hər yeni ağac əvvəlkilərin səhvini düzəldir. Boş dəyərləri özü idarə edir, regulyarizasiya isə overfitting-i məhdudlaşdırır.
>
> Optuna ilə GPU-da 96 konfiqurasiya sınadıq. Seçilən: dərinlik 6, learning rate 0.0103, 3178 ağac. Dörd seed ilə yenidən ölçəndə +0.0017 AUC verdi. Sinif çəkisi və monotone məhdudiyyətlər xeyir vermədi.
>
> Addımlar ekrandadır: köhnə baseline 0.7869, yeni aqreqatlarla 0.7895, tuning-dən sonra 0.7911. Bunlar train hissəsində cross-validation nəticələridir; GPU və CPU proqnozu arasındakı fərq milyonda birdən azdır. İndi isə əsas sual: holdout-da model nə qədər yaxşıdır? Üzv 5.

---

## 08 · Qiymətləndirmə — Üzv 5 (0:50)
*Ekran: 08. Metrik sayğacları, kalibrasiya xətti, risk bandları.*

> Datanın 20%-ini — 61 min müraciəti — əvvəldən ayırdıq. Model, feature, parametr və hədlərin hamısı yalnız train hissəsində seçildi. Bu holdout köhnə model üçün açılmışdı; yeni namizəd üçün hədləri dondurduqdan sonra yalnız bir dəfə açdıq.
>
> ROC-AUC 0.7946, əvvəl 0.7900 idi. PR-AUC 0.2995, əvvəl 0.2904. Güvən intervalları üst-üstə düşür və cütləşmiş test aparmamışıq, ona görə bunu kiçik, amma ardıcıl irəliləyiş adlandırırıq.
>
> Ehtimalın özü də düzgün olmalıdır. Platt scaling-dən sonra model 10% deyəndə, təxminən 10% defolt edir: ECE 0.0022, qrafikdəki xətt diaqonalın üstündən keçir. Bandlar: Low müraciətlərin 30%-i, defolt 1.5%. High 10%, defolt 31.7% — orta səviyyədən təxminən 4 dəfə çox. Hədlər fərziyyədir, biznes təsdiqi yoxdur.

---

## 09 · SHAP və fairness — Üzv 5 (0:50)
*Ekran: 09. SHAP barları və fairness cütləri.*

> Hər proqnozu SHAP ilə izah edirik. Ən güclü amillər xarici kredit skorları, kreditin müddəti və annuitet məbləğidir. Kredit mütəxəssisi hər müraciət üçün riski nəyin artırdığını və nəyin azaltdığını görür. Amma SHAP modelin davranışını izah edir, səbəb-nəticəni sübut etmir.
>
> Fairness-i açıq göstəririk. Cins, region və peşə üzrə fərqlər yeni modeldə daralıb. Yaşda isə bir az genişlənib: 30 yaşdan kiçiklərin 17.8%-i High banddadır, 60-dan yuxarılarda 2.8%. Bu, real defolt fərqini izləyir, amma hüquqi baxış tələb edir.
>
> Ədalətliliyi sübut etmirik — ona görə Medium və High hallara insan baxır. Üzv 6.

---

## 10 · FastAPI servisi — Üzv 6 (0:45)
*Ekran: 10. Paketlər darvazalardan keçir, addımlar növbə ilə işıqlanır.*

> Model FastAPI servisi kimi işləyir. Sorğunun yolu belədir: əvvəl Pydantic daxil olan datanı yoxlayır, səhv sorğu 422 xətası ilə rədd olunur. Feature-lar train-dəki eyni kodla hesablanır, sonra model, kalibrasiya və risk siyasəti işləyir. Cavabda ehtimal, band, SHAP faktorları və xəbərdarlıq gəlir. Servis yalnız validasiyadan keçmiş modeli yükləyir, loglarda müraciətçinin məlumatı saxlanılmır.
>
> Yeni model üçün ansambl bundle dəstəyi və tarixçəsi olmayan müraciətçilər üçün default-lar əlavə etdik — say sütunları sıfır, nisbətlər boş, eynilə train-dəki kimi. Qiyməti var: 3178 ağac səbəbindən median cavab vaxtı 178-dən 236 millisaniyəyə qalxıb. Sistemi 228 avtomatik test yoxlayır.

---

## 11 · Mütəxəssis UI — Üzv 6 (0:40)
*Ekran: 11. Dörd səhifə kartı.*

> Kredit mütəxəssisi Streamlit paneli ilə işləyir. Dörd səhifə var: Overview modelin versiyasını və metrikalarını göstərir; Single Applicant-də bir müraciət daxil edib ehtimal və band alırsan; Risk Explanation SHAP faktorlarını göstərir; Batch səhifəsində CSV ilə bütöv portfel qiymətləndirilir. Hər səhifədə qərar dəstəyi xəbərdarlığı var.
>
> Hamısı Docker Compose ilə bir əmrlə qalxır: API 8000-də, UI 8501-də. Model faylı image-ə yığılmır, yalnız oxumaq üçün qoşulur. Python 3.13 image-i yeni modeli yükləyir; CPU və GPU nəticəsi arasındakı fərq milyonda birdən azdır. Sonu Üzv 1 bağlayacaq.

---

## 12 · İdarəetmə — Üzv 1 (0:45)
*Ekran: 12. Dörd sütun: İmkanlar, Təkmilləşdirmə run-u, Məhdudiyyətlər, Yol xəritəsi.*

> Təkmilləşdirmənin xülasəsi: yeni aqreqatlar və tuning birlikdə OOF-da +0.0042 AUC verdi. Sinif çəkisi, monotone məhdudiyyətlər, əlavə feature qrupları və ansambllar işləmədi.
>
> Məhdudiyyətlərimizi də açıq deyirik. Datada zaman sütunu yoxdur, ona görə modeli gələcək dövrdə yoxlaya bilmirik. Xərc nisbəti və band hədləri kredit komitəsinin təsdiqini gözləyir. Fairness fərqləri sənədləşib, amma həll olunmayıb, train-test sürüşməsi də qalır. Avropa çərçivəsində kredit skorinqi AI Act-ə görə yüksək riskli sistemdir.
>
> Növbəti addımlar: bundle-ı təsdiqləyib keçirmək, bank demo bazasını yeni sütunlara köçürmək, daha çox feature engineering — ən böyük rıçaq budur — və yaş fərqi ilə hədlərin hüquqi baxışı.

---

## Yekun — Üzv 1 (0:10)
*Ekran: yekun səhifə. Sonra sükut, suallara keç.*

> Bir cümlə ilə: model məlumat verir, insan qərar verir. Dinlədiyiniz üçün təşəkkür edirik — suallarınızı gözləyirik.

---

## Hazırlıq qeydləri
- **Klikləyən şəxs:** bir nəfər (məsələn Üzv 1) bütün təqdimat boyu scroll etsin. Spikerlər "növbəti" deyəndə o, sağdakı naviqasiyadan növbəti bölməyə keçir.
- **Gözləmə:** hər bölməyə keçəndə 1–2 saniyə animasiyanın bitməsini gözləyin, sonra danışın.
- **Ehtiyat sual cavabları** (hamısı repoda var):
  - *Yeni model istifadədədirmi?* — Xeyr. `xgb-frozenv2-20261202-c0b4bb4` validasiyadan keçib, təsdiqlənməyib. Canlı bundle `xgb-20261125-e5bb45f`-dir.
  - *Niyə LightGBM və ya ansambl yox?* — 354 feature-da LightGBM 0.7908, tuned XGBoost 0.7911. Ən yaxşı ansambl +0.0003 AUC verdi, qəbul həddi +0.001-dir → sadə tək model.
  - *0.7946 statistik əhəmiyyətlidirmi?* — Yoxlanmayıb. CI-lər üst-üstə düşür (0.7882–0.8012 vs 0.7832–0.7969), cütləşmiş test aparılmayıb.
  - *Niyə SMOTE yox?* — `scale_pos_weight` sınanıb: AUC pisləşib, ECE 0.11–0.27-yə qalxıb. Resampling kalibrasiyanı pozacaqdı.
  - *Test datası haradadır?* — Target-sizdir. Yalnız drift diaqnostikası (PSI, adversarial validasiya) üçün istifadə olunub.
  - *Yaş fərqi nə qədər dəyişdi?* — High payı fərqi 14.1 → 15.0 faiz bəndi; yaş qruplarında kalibrasiya fərqi ≤ 0.002.
  - *Yaş niyə modeldə qalır?* — Baseline modeldə yoxlanılıb: çıxarılsa da yaşa görə fərq azalmır (proksilər), AUC −0.0018 düşür. Qərar hüquqi baxışa saxlanılıb.
  - *Latency niyə artıb?* — 900 → 3178 ağac. CPU-da p50 178 → 236 ms, p95 199 → 305 ms (yük altında ölçülüb).
- **Demeyin:** "model kredit verir/rədd edir", "production-a hazırdır", "yeni model deploy olunub", "SHAP səbəbi göstərir", "model ədalətlidir", "hədlər təsdiqlənib", "nəticə statistik əhəmiyyətlidir".
