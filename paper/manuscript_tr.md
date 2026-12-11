# CogMem-MCDM: Büyük Dil Modelleri İçin Bilişsel Esinli Çok Kriterli Karar Verme (ÇKKV) Tabanlı Bellek Mimarisi

**Yazar:** Cem Yıldız — Eskişehir Osmangazi Üniversitesi, Matematik ve Bilgisayar Bilimleri Bölümü  
**Destek:** TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı  

---

## Özet

Uzun oturumlu Büyük Dil Modeli (BDM) diyaloglarında sınırlı bağlam penceresi, token bütçesi kısıtları ve zaman içinde değişen kullanıcı kurallarına uyum önemli bir mühendislik problemidir. Düz en-yakın-$k$ anlamsal geri çağırma (semantic retrieval) zamansal unutma dinamiklerini ve kavramlar arası yapısal ilişkileri ihmal etmektedir. Bu çalışmada, üç katmanlı bilişsel bellek deposu (`EPISODIC`, `SEMANTIC`, `RULE`), yoğun çok dilli `BAAI/bge-m3` HNSW anlamsal benzerliği ($C_{\text{sem}}$), Ebbinghaus/ACT-R zamansal koruma eğrisi ($C_{\text{temp}}$) ve nedensel kavram grafı Kişiselleştirilmiş PageRank ($C_{\text{graph}}$) ölçütlerini açıklanabilir bir Çok Kriterli Karar Verme (ÇKKV) simpleksi altında birleştiren **CogMem-MCDM** mimarisi sunulmaktadır. Sistem ayrıca katı token bütçesi ($L_{\text{used}} \le B$), kural sabitleme bütçesi ($B_{\text{rule}} \le 250$) ve deterministik tek geçişli çelişki kapısı içermektedir. Tüm hiperparametreler yalnızca %20 doğrulama (val) ayrımında Optuna TPE ile kalibre edilmiş; değerlendirme ise `dialogue_id` bazında tamamen ayrık %80 test ayrımında (464 diyalog, 3.257 nedensel sorgu; MSC, LoCoMo ve Türkçe `tr_rules`) ve iki donuk yerel GPU BDM'si (`llama3:8b`, `qwen2.5:7b`; 2.558 gerçek GPU üretimi) üzerinde yürütülmüştür. Diyalog düzeyinde eşleştirilmiş Wilcoxon işaretli-sıra ve Holm-Bonferroni testleri, Tam Bilişsel ÇKKV'nin (Arm 4) Yalnız Anlamsal geri çağırmaya (Arm 2) kıyasla MRR'de $+0.1876$ ($p_{\text{holm}} = 3.08\times 10^{-55}$, sıra-iki-serili etki büyüklüğü $r_{\text{rb}} = +0.896$) ve Recall@5'te $+0.1064$ ($p_{\text{holm}} = 2.19\times 10^{-27}$) anlamlı iyileşme sağladığını, uzun ufuklu LoCoMo'da %94.77 ve sıkı $B=500$ bütçesinde genel %46.28 Token Sıkıştırma Oranı (TCR) elde ettiğini göstermektedir. Bağımsız dış hakem değerlendirmesinde Arm 5 çelişki kapısı, `tr_rules` üzerinde her iki modelde tutarlı çelişki düşüşü sağlamış (`llama3:8b`: %68.75 → %62.64, $-6.11$ puan; `qwen2.5:7b`: %76.94 → %71.25, $-5.69$ puan; birleşik $-5.90$ puan), ancak $N=40$ test diyaloğunda istatistiksel anlamlılık eşiğine ulaşmamıştır ($p_{\text{raw}}=0.2352$, $p_{\text{holm}}=0.7055$).

## Abstract

Long-horizon Large Language Model (LLM) conversations face competing constraints of strict token budgets, multi-session recall, and adherence to evolving user rules. We present **CogMem-MCDM**, a strictly causal, explainable Multi-Criteria Decision Making (MCDM) memory architecture unifying dense `BAAI/bge-m3` HNSW semantic relevance ($C_{\text{sem}}$), Ebbinghaus/ACT-R temporal retention ($C_{\text{temp}}$), and causal concept-graph Personalized PageRank ($C_{\text{graph}}$) with a dedicated rule-pinning budget and a deterministic single-pass contradiction gate. Calibrated exclusively on a 20% validation split via Optuna TPE and evaluated on a strict `dialogue_id`-disjoint 80% hold-out test split (464 dialogues, 3,257 queries across MSC, LoCoMo, and Turkish `tr_rules`; 2,558 real frozen-GPU generations on `llama3:8b` and `qwen2.5:7b`), Full Cognitive MCDM (Arm 4) significantly outperforms Semantic-Only retrieval (Arm 2) by $\Delta\text{MRR} = +0.1876$ ($p_{\text{holm}} = 3.08\times 10^{-55}$, $r_{\text{rb}} = +0.896$) while achieving 94.77% TCR on LoCoMo and 46.28% pooled TCR at $B=500$ tokens. Under an independent non-circular external judge on `tr_rules`, Arm 5 consistently reduces external Contradiction Rate across both models ($-6.11$ pp on `llama3:8b`, $-5.69$ pp on `qwen2.5:7b`; pooled $-5.90$ pp, $p_{\text{holm}}=0.7055$).

**Anahtar Kelimeler:** Uzun Süreli BDM Belleği, Çok Kriterli Karar Verme, Ebbinghaus Unutma Eğrisi, Kişiselleştirilmiş PageRank, Nedensel Geri Çağırma, Kural Çelişki Kapısı.

---

## 1. Giriş

Büyük Dil Modelleri (BDM) çok oturumlu diyaloglarda hem uzun geçmişi hatırlamak hem de kullanıcının sonradan güncellediği kurallara sadık kalmak zorundadır. Generative Agents, MemGPT, MemoryBank ve HippoRAG gibi yaklaşımlar bellek yönetimi için çeşitli mekanizmalar önermiş olsa da; (i) veri sızıntısız doğrulama kalibrasyonu, (ii) diyalog düzeyinde sahte-tekrarsız (pseudo-replication-free) istatistiksel doğrulama ve (iii) Türkçe gibi eklemeli dillerde döngüsel olmayan bağımsız dış hakemle kural çelişki denetimi literatürde yeterince ele alınmamıştır.

Bu çalışma kapsamında geliştirilen **CogMem-MCDM** mimarisi, tam nedensel zaman damgası kısıtı ($t_i < t_q$ ve $\text{turn}_i < \text{turn}_q$) altında çalışan açıklanabilir bir ÇKKV bellek kapısı sunmakta ve tüm deneysel sonuçları tek komutla yeniden üretilebilir biçimde açık kaynak olarak paylaşmaktadır.

---

## 2. Yöntem

### 2.1 Üç Katmanlı Bilişsel Bellek Deposu
Her konuşma turu ayrık önem katsayısına ($\omega \in \{1.0, 2.0, 3.0, 5.0\}$) göre üç katmandan birine atanır: `EPISODIC` ($\omega \in \{1.0, 2.0\}$), `SEMANTIC` ($\omega = 3.0$) ve yalnızca kullanıcı kısıtlarına ayrılan `RULE` ($\omega = 5.0$). Asistan onay turları $\omega \le 2.0$ ile sınırlandırılarak kural katmanını kirletmesi engellenir. Bellek kartları Markdown, SQLite FTS5, nedensel HNSW (`BAAI/bge-m3`, 1024 boyutlu L2-normalize vektörler) ve yönlü nedensel kavram grafında indekslenir.

### 2.2 Nedensel ÇKKV Skorlama ve Açıklanabilirlik
Sorgu zamanı $t_q$'da yalnızca geçmiş kartlar ($t_i < t_q$) aday havuzuna alınır ve şu dışbükey bileşimle puanlanır:

$$
S(c_i, q) = w_1^{\text{eff}} C_{\text{sem}}(c_i, q) + w_2^{\text{eff}} C_{\text{temp}}(c_i, t_q) + w_3^{\text{eff}} C_{\text{graph}}(c_i, q), \qquad \sum_{j=1}^{3} w_j^{\text{eff}} = 1
$$

Zamansal koruma ölçütü Ebbinghaus/ACT-R modeliyle $C_{\text{temp}}(c_i, t_q) = \exp(-\Delta t / [S_0 \cdot \omega_i \cdot (1 + \beta \ln(1+n_i))])$ şeklinde hesaplanır. Grafik ölçütü $C_{\text{graph}}$, sorgu varlıklarından tohumlanan seyrek Kişiselleştirilmiş PageRank (PPR, $\alpha_{\text{ppr}}=0.85$) skorudur. Her seçilen kart için açıklanabilir kriter katkıları $\eta_j = w_j^{\text{eff}} C_j / (S + \varepsilon)$ olarak loglanır.

### 2.3 Token Bütçesi ve Çelişki Kapısı
Toplam token bütçesi $B$ (varsayılan $B=1000$) içinde aktif kullanıcı kuralları $B_{\text{rule}} \le 250$ token ile sabitlenir; kalan dinamik bütçe $B_{\text{dyn}} = B - B_{\text{rule}}$ en yüksek $S(c_i,q)$ skorlu kartlarla doldurularak tüm sorgularda $L_{\text{used}} \le B$ garanti edilir. Arm 5'te ilk BDM yanıtı aktif kurallara karşı deterministik olarak denetlenir ve ihlal varsa sorgu dilinde tek geçişli kısıtlı yeniden üretim yapılır. Raporlanan tüm Çelişki Oranları (CR%), iç kapıdan tamamen bağımsız `ExternalRuleJudge` modülüyle ölçülmüştür.

---

## 3. Deneysel Kurulum

- **Veri Kümeleri (%20 Val / %80 Test, `dialogue_id` ayrık, `seed=42`):** MSC (520 diyalog, 2.080 sorgu), LoCoMo (10 uzun diyalog, 1.981 sorgu), `tr_rules` (50 Türkçe kural diyaloğu, 137 sorgu). Toplam: 580 diyalog, 38.094 tur, 4.198 nedensel sorgu (0 sızıntı).
- **Yalnız Doğrulama Kalibrasyonu (Optuna TPE, 50 deneme, 116 val diyaloğu / 941 sorgu):** Arm 4/5 için $(w_1,w_2,w_3)=(0.50, 0.05, 0.45)$, $S_0=450.49$ saat, $\beta=0.6928$ (Val MRR $=0.8626$); Arm 3 için $(0.55, 0.00, 0.45)$ (Val MRR $=0.8640$).
- **Donanım ve İstatistiksel Protokol:** NVIDIA GeForce RTX 5060 (8 GB VRAM), `BAAI/bge-m3` FP16 (43.083 önbellekli vektör), donuk 4-bit `llama3:8b` ve `qwen2.5:7b` (`temperature=0.1, max_tokens=96`). Tüm testler bağımsız `dialogue_id` ortalamaları üzerinden eşleştirilmiş Wilcoxon ($\alpha=0.05$), Holm-Bonferroni düzeltmesi, sıra-iki-serili $r_{\text{rb}}$ ve 1.000 tekrarlı Bootstrap %95 güven aralığı ile yapılmıştır.

---

## 4. Deneysel Bulgular

### 4.1 5 Kollu Geri Çağırma Ablasyonu ($B=1000$, $N=464$ Test Diyaloğu, 48.855 Satır)

| Kol (Arm) | Genel MRR [%95 GA] | Recall@5 [%95 GA] | LoCoMo MRR | LoCoMo TCR% | Gecikme (ms) |
| --- | --- | --- | --- | --- | --- |
| Arm 1 (Kayan Pencere) | 0.0650 [0.0614, 0.0689] | 0.0297 [0.0205, 0.0392] | 0.0045 | %94.75 | 0.01 |
| Arm 2 (Yalnız Anlamsal) | 0.6708 [0.6519, 0.6873] | 0.8463 [0.8288, 0.8634] | 0.3263 | %94.77 | 1.25 |
| Arm 3 (Anlamsal + Graf) | 0.8575 [0.8431, 0.8724] | **0.9532 [0.9408, 0.9651]** | **0.4078** | %94.76 | 19.80 |
| **Arm 4 (Tam Bilişsel ÇKKV)** | **0.8584 [0.8442, 0.8729]** | 0.9527 [0.9403, 0.9642] | 0.4073 | **%94.77** | 19.83 |
| Arm 5 (ÇKKV + Çelişki Kapısı) | 0.8291 [0.8121, 0.8457] | 0.9159 [0.8999, 0.9312] | 0.3460 | %94.76 | 19.80 |

- **Arm 4 vs. Arm 2:** $\Delta\text{MRR} = +0.1876\;[+0.1698, +0.2033]$, $p_{\text{holm}} = 3.08 \times 10^{-55}$, $r_{\text{rb}} = +0.896$ (**istatistiksel olarak güçlü anlamlı**); Recall@5 farkı $+0.1064$ ($p_{\text{holm}} = 2.19 \times 10^{-27}$).
- **Arm 4 vs. Arm 3:** $\Delta\text{MRR} = +0.0009\;[-0.0018, +0.0034]$, $p_{\text{holm}} = 0.2788$, $r_{\text{rb}} = +0.162$ (**anlamlı değil**). Bu bulgu, çok oturumlu geri çağırma kazanımının ana sürükleyicisinin nedensel kavram grafı ($C_{\text{graph}}$) olduğunu şeffaf biçimde göstermektedir.
- **Açıklanabilir Kriter Payları (Arm 4 Genel):** $\eta_{\text{sem}} = \%57.89$, $\eta_{\text{temp}} = \%16.18$, $\eta_{\text{graph}} = \%25.92$.

### 4.2 Bağımsız Dış Hakem Çelişki Oranı (`tr_rules`, $N=40$ Test Diyaloğu, 1.998 GPU Üretimi)

- `llama3:8b`: Arm 4 `%68.75 [60.83, 76.67]` → Arm 5 **`%62.64 [52.78, 71.94]`** (**$-6.11$ puan**, 5 kolun en düşüğü; yeniden üretim `%47.36`, $p_{\text{raw}}=0.2868$, $p_{\text{holm}}=0.7055$).
- `qwen2.5:7b`: Arm 4 `%76.94 [68.47, 84.59]` → Arm 5 **`%71.25 [62.50, 79.86]`** (**$-5.69$ puan**; yeniden üretim `%59.72`, $p_{\text{raw}}=0.3200$, $p_{\text{holm}}=0.7055$).
- **Birleşik ($N=40$):** Arm 4 `%72.85` → Arm 5 `%66.94` (**$-5.90$ puan**, $p_{\text{raw}}=0.2352$, $p_{\text{holm}}=0.7055$, $r_{\text{rb}}=-0.218$, karar: `FAIL_TO_REJECT_H0b`). Her iki bağımsız modelde tutarlı düşüş gözlenmekle birlikte, 4-bit 7B–8B modellerin Türkçe kısıt uyumu ve $N=40$ örneklem büyüklüğü anlamlılık gücünü sınırlandırmaktadır.

### 4.3 RQ3 Token Bütçesi Duyarlılığı ve Risk R2/R3/R4 B-Planı Bulguları
- **RQ3 Bütçe Duyarlılığı (65.140 satır):** $B=2000$'den $B=500$'e inildiğinde Arm 4 MRR'si neredeyse sabit kalmakta (`0.8584 -> 0.8567`), genel TCR ise `%1.95`'ten **`%46.28`**'e çıkmaktadır (Arm 1 ise `0.0658 -> 0.0313` düzeyine çökmektedir).
- **Risk R2 (PPR Budama, LoCoMo):** Tam seyrek CSR PPR (`1073.3 ms`, `MRR=0.3965`), NetworkX 2-hop ego-graf budamasından (`1572.5 ms`, `MRR=0.3498`, `0.68x` hızlanma) hem daha hızlı hem daha doğrudur.
- **Risk R3 (MSC → LoCoMo Sıfır-Atış Transfer):** MSC kalibreli ağırlıklar `(0.50, 0.10, 0.40)` LoCoMo testinde `MRR=0.3514` (`TCR=%94.76`) ile ortak-val (`0.3460`), Entropy (`0.3171`) ve CRITIC (`0.2672`) yöntemlerini geride bırakmıştır.
- **Risk R4 (NLI İkincil Filtre):** `cross-encoder/nli-deberta-v3-small` ($P>0.85$, `210.44 ms`) yanlış pozitifleri **%86.84** azaltmış (`FPR: 0.4551 -> 0.0599`), ancak İngilizce odaklı modelin Türkçe kısıtlarda duyarlılığı (`Recall: 0.5411 -> 0.0862`) düşürdüğü deneysel olarak kanıtlanmıştır.

---

## 5. Sonuç ve Gelecek Çalışmalar

CogMem-MCDM, çok dilli anlamsal geri çağırmayı nedensel kavram grafı ve açıklanabilir ÇKKV ağırlıklandırmasıyla birleştirerek standart vektör aramasına kıyasla büyük ve istatistiksel olarak güçlü bir doğruluk artışı ($+0.1876$ MRR) ve yüksek token sıkıştırma (%94.77 LoCoMo, %46.28 $B=500$) sağlamıştır. Gelecek çalışmalarda çok dilli NLI (`mDeBERTa-v3-xnli`) ile Türkçe çelişki kapısının güçlendirilmesi ve bulut GPU üzerinde tam 75K-üretim matrisinin (`scripts/run_full_cloud_matrix.sh`) koşturulması hedeflenmektedir.
