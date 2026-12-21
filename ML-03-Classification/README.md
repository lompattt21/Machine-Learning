=============================================================
โปรเจกต์ MACHINE LEARNING: ML-03-classification
=============================================================

1. ภาพรวมของโปรเจกต์ (PROJECT OVERVIEW)
-------------------------------------------------------------

โปรเจกต์นี้เป็นการนำเทคนิค Machine Learning มาใช้วิเคราะห์
และจำแนกระดับการใช้พลังงานไฟฟ้าภายในครัวเรือน โดยใช้ข้อมูล
Individual Household Electric Power Consumption จาก UCI

วัตถุประสงค์ของโปรเจกต์
- ศึกษาและวิเคราะห์ข้อมูลการใช้พลังงานไฟฟ้าเบื้องต้น
- ทำความสะอาดและเตรียมข้อมูลสำหรับ Machine Learning
- สร้างคุณลักษณะ (Features) สำหรับการเรียนรู้ของโมเดล
- จำแนกระดับการใช้พลังงานไฟฟ้าเป็น 3 ระดับ
- สร้างโมเดล Decision Tree
- ปรับแต่งค่าพารามิเตอร์ของโมเดลด้วย GridSearchCV
- ประเมินและเปรียบเทียบประสิทธิภาพของโมเดล

โปรเจกต์นี้ใช้ชุดข้อมูลเพียง 1 ชุด


2. ข้อมูลชุดข้อมูล (DATASET INFORMATION)
-------------------------------------------------------------

ชื่อชุดข้อมูล:
Individual Household Electric Power Consumption

แหล่งที่มาของข้อมูล:
UCI Machine Learning Repository

ลิงก์ดาวน์โหลดชุดข้อมูล:
https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set

ชื่อไฟล์ข้อมูลต้นฉบับ:
household_power_consumption.txt

ความถี่ของข้อมูล:
บันทึกข้อมูลทุก 1 นาที

ตัวแปรเป้าหมาย (Target Variable):
Power_Level

การแบ่งประเภทระดับการใช้พลังงานไฟฟ้า:
0 = Low (ระดับต่ำ)
1 = Medium (ระดับปานกลาง)
2 = High (ระดับสูง)


3. โครงสร้างโปรเจกต์ (PROJECT STRUCTURE)
-------------------------------------------------------------

Machine-Learning/
|
|-- data_/
|   |-- household_power_consumption.txt
|
|-- result_csv/
|   |-- 01_data_head.csv
|   |-- 01_data_summary.csv
|   |-- 03_class_count.csv
|   |-- 03_class_thresholds.csv
|   |-- 03_hourly_data.csv
|   |-- 04_baseline_result.csv
|   |-- 04_baseline_feature_importance.csv
|   |-- 05_best_feature_importance.csv
|   |-- 05_best_params.csv
|   |-- 05_depth_curve.csv
|   |-- 05_grid_search_result.csv
|   |-- 05_compare_result.csv
|   |-- 06_compare_models.csv
|   |-- 06_prediction_baseline.csv
|   |-- 06_prediction_tuned.csv
|   |-- 06_report_baseline.csv
|   |-- 06_report_tuned.csv
|   |-- train_data.csv
|   |-- test_data.csv
|
|-- result_plot/
|   |-- กราฟวิเคราะห์ข้อมูลเบื้องต้น
|   |-- กราฟวิเคราะห์ Decision Tree
|   |-- กราฟเปรียบเทียบประสิทธิภาพโมเดล
|
|-- model/
|   |-- dt_base.pkl
|   |-- dt_best.pkl
|
|-- load_data.py
|-- plot_data.py
|-- preprocess.py
|-- decision_tree.py
|-- fine_tune.py
|-- dt_test.py
|
|-- README.txt


4. เครื่องมือและไลบรารีที่ใช้ (REQUIREMENTS)
-------------------------------------------------------------

ภาษาโปรแกรม:
Python 3.x

คำสั่งติดตั้งไลบรารีที่จำเป็น:

pip install pandas numpy matplotlib seaborn scikit-learn joblib kagglehub

รายละเอียดไลบรารีที่ใช้:

- pandas       : ใช้โหลด จัดการ และประมวลผลข้อมูล
- numpy        : ใช้คำนวณและจัดการข้อมูลเชิงตัวเลข
- matplotlib   : ใช้สร้างกราฟและแสดงผลข้อมูล
- seaborn      : ใช้สร้างกราฟวิเคราะห์ข้อมูลทางสถิติ
- scikit-learn : ใช้สร้างและประเมินโมเดล Machine Learning
- joblib       : ใช้บันทึกและโหลดโมเดลที่ผ่านการฝึก
- kagglehub    : ใช้ดาวน์โหลดชุดข้อมูลจาก Kaggle


5. ขั้นตอนการดำเนินงาน (IMPLEMENTATION STEPS)
-------------------------------------------------------------

ขั้นตอนที่ 1: โหลดข้อมูล (load_data.py)

- ดาวน์โหลดชุดข้อมูลจาก Kaggle หากยังไม่มีไฟล์ข้อมูล
- โหลดไฟล์ household_power_consumption.txt
- จัดการค่าข้อมูลที่สูญหาย ซึ่งแสดงด้วยเครื่องหมาย ?
- รวมคอลัมน์ Date และ Time เป็น Datetime
- กำหนด Datetime เป็นดัชนีของข้อมูล
- สร้างตารางสรุปข้อมูลเบื้องต้น
- บันทึกข้อมูล 20 แถวแรกและตารางสรุปเป็นไฟล์ CSV


ขั้นตอนที่ 2: วิเคราะห์ข้อมูลเบื้องต้น (plot_data.py)

- สร้าง Histogram เพื่อดูการกระจายตัวของข้อมูลแต่ละ Feature
- สร้าง Correlation Heatmap เพื่อวิเคราะห์ความสัมพันธ์ระหว่างตัวแปร
- วิเคราะห์แนวโน้มการใช้พลังงานไฟฟ้ารายวัน
- วิเคราะห์การใช้พลังงานไฟฟ้าตามวันและชั่วโมง
- วิเคราะห์การใช้พลังงานไฟฟ้าตามเดือน
- แสดงจำนวนข้อมูลในแต่ละระดับการใช้พลังงาน
- สร้าง Boxplot เพื่อเปรียบเทียบ Feature ของแต่ละ Class


ขั้นตอนที่ 3: เตรียมข้อมูล (preprocess.py)

- ลบแถวที่มีค่าข้อมูลสูญหาย
- แปลงข้อมูลจากความถี่ 1 นาทีเป็นค่าเฉลี่ยรายชั่วโมง
- สร้างคุณลักษณะด้านเวลา ได้แก่

  - Hour       : ชั่วโมง
  - DayOfWeek  : วันในสัปดาห์
  - Month      : เดือน
  - IsWeekend  : ระบุว่าเป็นวันหยุดสุดสัปดาห์หรือไม่

- สร้างตัวแปรเป้าหมาย Power_Level จำนวน 3 ระดับ
  ได้แก่ Low, Medium และ High
- แบ่งข้อมูลออกเป็นชุดฝึกสอนและชุดทดสอบ

สัดส่วนการแบ่งข้อมูล:
- Training Set : 80%
- Testing Set  : 20%

ค่า Random State: 42

ใช้ Stratified Sampling เพื่อรักษาสัดส่วนของแต่ละ Class
ให้ใกล้เคียงกันระหว่างชุดฝึกสอนและชุดทดสอบ


ขั้นตอนที่ 4: สร้างโมเดลพื้นฐาน (decision_tree.py)

- สร้างโมเดล Decision Tree Classifier โดยใช้ค่าพารามิเตอร์เริ่มต้น
- ฝึกโมเดลด้วยชุดข้อมูล Training Set
- ประเมินผลโมเดลด้วย Training Set และ Testing Set
- คำนวณ Accuracy และ Macro F1-score
- แสดง Classification Report
- วิเคราะห์ความสำคัญของคุณลักษณะ (Feature Importance)
- แสดงโครงสร้าง Decision Tree ใน 3 ระดับแรก
- สร้าง Confusion Matrix
- บันทึกโมเดลพื้นฐานเป็นไฟล์ dt_base.pkl


ขั้นตอนที่ 5: ปรับแต่งโมเดล (fine_tune.py)

- ใช้ GridSearchCV เพื่อค้นหาค่าพารามิเตอร์ที่เหมาะสมที่สุด
- ใช้ Stratified 5-Fold Cross Validation
- ทดลองค่าพารามิเตอร์ทั้งหมด 256 รูปแบบ
- วิเคราะห์ผลของค่า max_depth ต่อ Accuracy
- แสดง 15 ชุดค่าพารามิเตอร์ที่ให้ผลดีที่สุด
- เปรียบเทียบโมเดลพื้นฐานกับโมเดลที่ผ่านการปรับแต่ง
- ประเมินผลด้วย Accuracy และ Macro F1-score
- บันทึกโมเดลที่ดีที่สุดเป็นไฟล์ dt_best.pkl

พารามิเตอร์ที่ใช้ในการค้นหา ได้แก่
- criterion
- max_depth
- min_samples_split
- min_samples_leaf


ขั้นตอนที่ 6: ทดสอบโมเดล (dt_test.py)

- โหลดโมเดล Decision Tree ทั้งแบบพื้นฐานและแบบปรับแต่งแล้ว
- ทดสอบโมเดลด้วยชุดข้อมูล Testing Set
- คำนวณค่าประเมินประสิทธิภาพ ได้แก่

  - Accuracy   : ความถูกต้อง
  - Precision  : ความแม่นยำ
  - Recall     : ความสามารถในการตรวจจับข้อมูล
  - F1-score   : ค่าเฉลี่ยเชิงฮาร์มอนิกของ Precision และ Recall

- แสดง Classification Report
- สร้าง Confusion Matrix ของแต่ละโมเดล
- บันทึกผลการทำนายของข้อมูลทดสอบแต่ละรายการ
- เปรียบเทียบประสิทธิภาพระหว่างโมเดลพื้นฐานและโมเดลที่ปรับแต่งแล้ว


6. วิธีการเรียกใช้งานโปรเจกต์ (HOW TO RUN)
-------------------------------------------------------------

เปิด Terminal ในโฟลเดอร์โปรเจกต์ และเรียกใช้คำสั่งตามลำดับดังนี้

ขั้นตอนที่ 1:
python load_data.py

ขั้นตอนที่ 2:
python plot_data.py

ขั้นตอนที่ 3:
python preprocess.py

ขั้นตอนที่ 4:
python decision_tree.py

ขั้นตอนที่ 5:
python fine_tune.py

ขั้นตอนที่ 6:
python dt_test.py

หมายเหตุ:
ควรเรียกใช้งานไฟล์ตามลำดับ เนื่องจากแต่ละขั้นตอนต้องใช้
ข้อมูลหรือโมเดลที่สร้างจากขั้นตอนก่อนหน้า


7. ไฟล์ผลลัพธ์ (OUTPUT FILES)
-------------------------------------------------------------

โฟลเดอร์ result_csv/

ใช้จัดเก็บผลลัพธ์ในรูปแบบ CSV เช่น

- ข้อมูลตัวอย่างและตารางสรุปข้อมูล
- ข้อมูลที่ผ่านการเตรียมและประมวลผล
- ข้อมูลชุดฝึกสอนและชุดทดสอบ
- ผลการฝึกโมเดล
- ค่าพารามิเตอร์ที่ดีที่สุด
- ผลการเปรียบเทียบโมเดล
- ผลการทำนายและรายงานประเมินประสิทธิภาพ


โฟลเดอร์ result_plot/

ใช้จัดเก็บกราฟที่สร้างจากการวิเคราะห์ข้อมูลและการประเมินโมเดล เช่น

- Histogram
- Correlation Heatmap
- Daily Power Consumption
- Weekly Power Heatmap
- Monthly Power Profile
- Class Distribution
- Feature Importance
- Decision Tree Visualization
- Depth Curve
- Confusion Matrix
- กราฟเปรียบเทียบโมเดล


โฟลเดอร์ model/

ใช้จัดเก็บโมเดลที่ผ่านการฝึกสอนแล้ว

- dt_base.pkl : โมเดล Decision Tree พื้นฐาน
- dt_best.pkl : โมเดล Decision Tree ที่ผ่านการปรับแต่งพารามิเตอร์แล้ว


8. การประเมินประสิทธิภาพโมเดล (MODEL EVALUATION)
-------------------------------------------------------------

โปรเจกต์นี้ใช้โมเดล Decision Tree จำนวน 2 รูปแบบ
เพื่อเปรียบเทียบประสิทธิภาพ ได้แก่

1. Baseline Decision Tree
   โมเดลพื้นฐานที่ใช้ค่าพารามิเตอร์เริ่มต้น

2. Tuned Decision Tree
   โมเดลที่ผ่านการค้นหาและปรับแต่งค่าพารามิเตอร์
   ด้วย GridSearchCV

ตัวชี้วัดที่ใช้ในการประเมิน ได้แก่

- Accuracy
- Precision (Macro)
- Recall (Macro)
- F1-score (Macro)

จุดประสงค์คือเพื่อศึกษาว่าการปรับแต่งค่าพารามิเตอร์
สามารถช่วยเพิ่มประสิทธิภาพในการจำแนกระดับการใช้พลังงาน
ไฟฟ้าได้หรือไม่


9. หมายเหตุเพิ่มเติม (NOTES)
-------------------------------------------------------------

- ใช้ชุดข้อมูล Individual Household Electric Power Consumption
  เพียง 1 ชุด
- ข้อมูลที่มีค่าสูญหายจะถูกลบออกก่อนการหาค่าเฉลี่ยรายชั่วโมง
- ไม่ใช้ Global_intensity เป็น Feature ในการฝึกโมเดล
- แบ่ง Power_Level ด้วยวิธี Quantile Discretization (pd.qcut)
- กำหนด Random State เป็น 42 เพื่อให้สามารถทำซ้ำการทดลองได้
- บันทึกโมเดลด้วยไลบรารี Joblib
- ไฟล์ผลลัพธ์จะถูกสร้างโดยอัตโนมัติเมื่อเรียกใช้โปรแกรม
