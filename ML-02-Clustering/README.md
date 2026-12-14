# ML-02 Clustering: การจัดกลุ่มจังหวะหัวใจ ECG ด้วย K-Means

โปรเจกต์นี้ใช้ K-Means จัดกลุ่มสัญญาณไฟฟ้าหัวใจ (ECG) แบบไม่มีการสอน (unsupervised)
โดยโหลดสัญญาณจังหวะหัวใจ กรองสัญญาณ สกัดฟีเจอร์ทั้งโดเมนเวลาและโดเมนความถี่
จัดกลุ่ม แล้วเทียบกลุ่มที่ได้กับชนิดจังหวะหัวใจจริง

> ป้ายกำกับจริง (label) **ไม่ได้ใช้ในการเรียนรู้** ใช้เฉพาะหลังจัดกลุ่มเสร็จเพื่อตรวจว่ากลุ่มที่ได้ตรงกับของจริงแค่ไหน

## ชุดข้อมูล

| รายการ | รายละเอียด |
|---|---|
| แหล่งที่มา | Kaggle: [shayanfazeli/heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (ส่วน MIT-BIH Arrhythmia) |
| ไฟล์ที่ใช้ | `mitbih_train.csv` |
| รูปแบบ | ไม่มีหัวคอลัมน์ 1 แถว = 1 จังหวะหัวใจ = ค่าสัญญาณ 187 ค่า + คลาสในคอลัมน์สุดท้าย |
| Sampling rate | 125 Hz |
| แอมพลิจูด | ถูก normalize เป็น 0-1 มาแล้ว |
| คลาส | 0 = N (ปกติ), 1 = S (supraventricular ectopic), 2 = V (ventricular ectopic), 3 = F (fusion), 4 = Q (ไม่ทราบชนิด) |
| ข้อมูลที่สุ่มใช้ | คลาสละ 500 จังหวะ รวม 2,500 จังหวะ (seed 42) เพื่อไม่ให้คลาส N มีมากเกินไป |

ไฟล์อื่นที่โหลดมาจาก Kaggle (`mitbih_test.csv`, `ptbdb_*.csv`) ไม่ได้ใช้
ชุดข้อมูลที่สองในโจทย์ (akki2703/ecg-of-cardiac-ailments-dataset) ไม่ได้ใช้ในเวอร์ชันนี้

## วิธีการ

| ขั้นตอน | รายละเอียด |
|---|---|
| กรองสัญญาณ | Butterworth low-pass ที่ 40 Hz, order 4 (`filtfilt` ไม่เลื่อนเฟส) |
| ฟีเจอร์ | 17 ฟีเจอร์ต่อจังหวะ (ดูด้านล่าง) |
| ปรับสเกล | StandardScaler (ค่าเฉลี่ย 0, ส่วนเบี่ยงเบนมาตรฐาน 1) |
| อัลกอริทึม | K-Means, `n_init=10`, `random_state=42` |
| โมเดล | k = 5 (5 คลาสจริง) และ k = 2 (ปกติ N กับ ผิดปกติ S, V, F, Q) |
| เลือกค่า k | Elbow method (inertia) และ silhouette score สำหรับ k = 2..10 |
| แสดงภาพ | PCA ลดเหลือ 2 มิติ (PC1 + PC2 อธิบายความแปรปรวนได้ 56.2%) |

**ฟีเจอร์ทั้ง 17 ตัว**

- โดเมนเวลา (9): mean, std, min, max, range, skewness, kurtosis, line length, zero crossing
- โดเมนความถี่ (8): log power และ relative power ของ 4 ย่านความถี่ คำนวณด้วย Welch PSD (`nperseg=128`)
  - low 0.5-5 Hz, qrs 5-15 Hz, mid 15-25 Hz, high 25-40 Hz

## โครงสร้างโปรเจกต์

```text
ML-02-Clustering/
├── k_cluster_run.py    # รันทุกขั้นตอนตามลำดับ
├── load_data.py        # ขั้น 1: csv -> results/ecg_raw.csv
├── preprocess.py       # ขั้น 2: กรองสัญญาณ + ฟีเจอร์ -> results/ecg_features.csv
├── k_mean.py           # ขั้น 3: elbow + K-Means + PCA -> results/cluster_result.csv, ...
├── evaluation.py       # ขั้น 4: วัดผล -> results/evaluation.csv, crosstab_*.csv
├── tune_kmean.py       # ขั้น 5: จูนพารามิเตอร์ -> results/tuning_*.csv
├── plot_result.py      # ขั้น 6: สร้างกราฟทั้งหมด -> figures/*.png
├── requirements.txt
├── ECG-Dataset/        # วาง mitbih_train.csv ที่นี่ (ไม่ได้แนบมา ให้โหลดจาก Kaggle)
├── results/            # ผลลัพธ์ csv
└── figures/            # ผลลัพธ์รูปภาพ png
```

## วิธีใช้งาน

**1. ดาวน์โหลดโค้ด**

```bash
git clone <ลิงก์-repository-ของคุณ>
cd <ชื่อ-repository>/ML-02-Clustering
```

**2. ดาวน์โหลดข้อมูล**

โหลดชุดข้อมูลจาก Kaggle (ต้องล็อกอิน) แตกไฟล์ แล้วคัดลอก `mitbih_train.csv`
ไปไว้ในโฟลเดอร์ `ECG-Dataset/`

**3. สร้าง virtual environment และติดตั้งไลบรารี (Windows PowerShell)**

```powershell
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

ถ้า PowerShell ไม่ยอมให้รัน `activate` ให้รันคำสั่งนี้ครั้งเดียวก่อน:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

**4. รันทั้งหมด**

```powershell
python k_cluster_run.py
```

หรือรันทีละไฟล์ตามลำดับ: `load_data.py`, `preprocess.py`, `k_mean.py`, `evaluation.py`, `tune_kmean.py`, `plot_result.py`
ผลลัพธ์จะอยู่ใน `results/` (csv) และ `figures/` (png)
ขั้น grid search ใน `tune_kmean.py` ทดลอง 540 รอบ ใช้เวลาสักครู่

## แผนผังขั้นตอน

ลำดับด้านล่างแสดงการประมวลผลตั้งแต่โหลดข้อมูลจนถึงการวิเคราะห์ผล

```text
Kaggle CSV -> load_data (สุ่มคลาสละ 500) -> preprocess (low-pass 40 Hz, 17 ฟีเจอร์)
-> StandardScaler -> K-Means (k=5, k=2) + elbow/silhouette -> PCA 2 มิติ
-> evaluation (เกณฑ์ภายในและภายนอก) -> tuning -> กราฟ
```

## ผลการทดลอง

### ภาพประกอบ

<div align="center">
  <img src="figures/1_raw_signal.png" alt="ตัวอย่างสัญญาณ ECG ของ 5 คลาส" width="49%">
  <img src="figures/4_cluster_pca_k5.png" alt="เปรียบเทียบคลาสจริงกับผล K-Means k เท่ากับ 5 บน PCA" width="49%">
  <br>
  <sub>ตัวอย่างสัญญาณ ECG ของคลาส N, S, V, F และ Q · ผลจัดกลุ่ม k = 5 เทียบกับคลาสจริง</sub>
</div>

<div align="center">
  <img src="figures/12_crosstab_tuned.png" alt="ตารางไขว้คลาสจริงกับคลัสเตอร์ของโมเดลที่จูนแล้ว" width="65%">
  <br>
  <sub>ผลของโมเดลที่จูนแล้ว (k = 5) เทียบคลาสจริง</sub>
</div>

**Elbow / silhouette (k = 2..10):** ค่า silhouette ต่ำตลอด (0.23-0.29) และไม่มีจุดหักศอกที่ชัดเจน
silhouette สูงสุดที่ k = 10 ดังนั้นเกณฑ์เหล่านี้ไม่ได้ชี้ไปที่ k = 5 อย่างชัดเจน
ที่เลือก k = 5 เพราะต้องการเทียบกับ 5 คลาสจริง

**การประเมินผล**

| โมเดล | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI | Purity |
|---|---|---|---|---|---|---|
| K-Means k=5 เทียบ N,S,V,F,Q | 0.2643 | 1.2886 | 665.44 | 0.1803 | 0.2215 | 0.4828 |
| K-Means k=2 เทียบ ปกติ/ผิดปกติ | 0.2439 | 1.6401 | 780.73 | 0.0140 | 0.0190 | 0.8000 |

**ขนาดคลัสเตอร์ (k=5):** 923, 548, 333, 128, 568

**ข้อสังเกตเรื่อง k = 2:** Purity 0.80 ดูดีแต่ทำให้เข้าใจผิดได้ เพราะข้อมูลมีจังหวะปกติ 500 และผิดปกติ 2,000
ถ้าทายว่าทุกจังหวะผิดปกติก็ได้ 0.80 เท่ากัน ส่วน ARI และ NMI ใกล้ศูนย์
แปลว่า K-Means ที่ k=2 แยกจังหวะปกติออกจากผิดปกติในข้อมูลนี้ไม่ได้

**การจูนพารามิเตอร์ (`tune_kmean.py`)**

- Grid search: scaler 3 แบบ x k (2-6) x init x n_init x max_iter x algorithm รวม 540 รอบ
- ARI ที่ดีที่สุดสำหรับ k=5 คือ 0.1855 (standard scaler) ดีกว่าค่าเริ่มต้น 0.1803 เพียงเล็กน้อย
  แสดงว่าการจูนพารามิเตอร์ของ K-Means ช่วยได้น้อย
- Robust scaler ที่ k=2 ได้ silhouette 0.5884 แต่ ARI ประมาณ 0.006 ค่า silhouette ที่สูงมาจากการแยกค่าผิดปกติ
  (outlier) จำนวนน้อยออกไป ไม่ได้แปลว่าแยกคลาสได้ดี
- ความเสถียรเมื่อใช้ 10 seed: `n_init >= 10` ให้ผลนิ่ง (ส่วนเบี่ยงเบนมาตรฐานของ inertia ต่ำกว่า 1 เมื่อใช้ k-means++)
  ส่วน `n_init = 1` ไม่นิ่ง และเมื่อ `n_init = 10` k-means++ นิ่งกว่า random

**คลัสเตอร์เทียบกับคลาสจริง (โมเดลที่จูนแล้ว, k=5)**

| คลาสจริง | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 | Cluster 4 |
|---|---|---|---|---|---|
| F | 444 | 28 | 12 | 16 | 0 |
| N | 163 | 186 | 85 | 62 | 4 |
| Q | 122 | 35 | 5 | 248 | 90 |
| S | 57 | 287 | 79 | 40 | 37 |
| V | 143 | 24 | 146 | 183 | 4 |

คลาส F แยกได้ดีที่สุด คลาส Q รวมกลุ่มได้บางส่วน ส่วนคลาส N, S, V กระจายอยู่หลายคลัสเตอร์

## อภิปรายผล

กลุ่มที่ได้ตรงกับคลาสจริงเพียงบางส่วน เพราะฟีเจอร์ที่ใช้เป็นสถิติสรุปของทั้งจังหวะ
(ความกว้างของสัญญาณ ความยาวเส้น กำลังงานรายย่านความถี่) จึงจับตำแหน่งและรูปร่างของคลื่น QRS ไม่ได้
ซึ่งเป็นสิ่งที่ต่างกันเป็นหลักระหว่างชนิดของจังหวะ นอกจากนี้ K-Means ยังสมมติว่ากลุ่มมีรูปร่างค่อนข้างกลม
และขนาดใกล้เคียงกัน ซึ่งไม่เหมาะกับข้อมูลนี้นัก

แนวทางปรับปรุง: ใช้ค่าสัญญาณดิบ 187 จุดโดยตรง (ร่วมกับ PCA), เพิ่มฟีเจอร์ตำแหน่งพีคและความกว้างของคลื่น
หรือลองอัลกอริทึมอื่น เช่น Gaussian Mixture, DBSCAN

## ความแตกต่างจากเวอร์ชัน EEG เดิม

- ข้อมูล: จาก Bonn EEG (4,097 จุด, 173.61 Hz) เป็น MIT-BIH ECG (187 จุด, 125 Hz)
- ย่านความถี่: จากย่าน EEG (delta ถึง gamma) เป็น 4 ย่านที่เหมาะกับ ECG จึงมี 17 ฟีเจอร์ (เดิม 18)
- k = 2 ตอนนี้แยก ปกติ กับ ผิดปกติ (เดิมคือ ชัก กับ ไม่ชัก)
- ชื่อคอลัมน์ `ARI_seizure` และ `purity_seizure` ในไฟล์ tuning คงไว้เพื่อให้ทำงานร่วมกันได้
  ตอนนี้หมายถึง ปกติ เทียบ ผิดปกติ

## สิ่งที่ต้องติดตั้ง

Python 3 และไลบรารีใน `requirements.txt` (numpy, pandas, scipy, scikit-learn, matplotlib)

## กิตติกรรมประกาศ

โครงสร้างโค้ดดัดแปลงจากโปรเจกต์ ML-02-Clustering (EEG) ใน
[aproot-en/Machine-Learning](https://github.com/aproot-en/Machine-Learning)
ข้อมูลจากฐานข้อมูล MIT-BIH Arrhythmia ผ่านชุดข้อมูล Kaggle ของ Shayan Fazeli
