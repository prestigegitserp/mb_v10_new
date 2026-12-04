# راهنمای اجرای MBMF ۱۰.۰.۴

## طراحی اجرای سه آزمایش آرشیوی

سلول اجراشدهٔ هر سه نوت‌بوک، `V10_RECIPE.json` و فرمان‌های ثبت‌شده پروفایل `paper` و پروتکل `aemc-paper` را نشان می‌دهند. مطالعهٔ Validation روی `4101` با seed مدل `11` انجام شد و ۱۱۶ کار به ۱۴۰ آموزش رسید. TEST برای ۱۵ روش روی splitهای `4101` تا `4120` با seed مدل `11` اجرا شد.

| آرشیو | TEST | Refit |
|---|---:|---:|
| ۱۰.۰.۰ · ML‑100K | ۳۰۰/۳۰۰ | ۳۰۰/۳۰۰ |
| ۱۰.۰.۰ · ML‑1M | ۳۰۰/۳۰۰ | ۳۰۰/۳۰۰ |
| ۱۰.۰.۳ · ML‑100K | ۳۰۰/۳۰۰ | ۸۷/۳۰۰ |

در ML‑1M آرشیوی، مرحلهٔ `kstudy` برای Method5 در `K=50` به سقف کش SSD رسید. ۱۰.۰.۴ طراحی ۲۰ split، سقف ۱۰ کار جست‌وجو، ۲۵۰ epoch با سه گام برای Methods 1–7، Kهای `10,20,50` و شبکهٔ کامل loss و sparsity را در `paper` نگه می‌دارد. نامزدهای تازه می‌توانند تعداد واقعی آموزش‌های جست‌وجو را تغییر دهند. `light` برای آزمون سریع تنظیم شده است و در ML‑1M مطالعهٔ K روی ۱۰ و ۲۰ انجام می‌شود. [نوت‌بوک ژوپیتر ۱۰.۰.۴](../notebooks/V10_Workflow_FA.ipynb)

## شروع مطالعه

پس از نصب `requirements.txt`، برای هر ترکیب دیتاست و پروتکل یک پوشهٔ تازه بسازید. `develop` جست‌وجوی Validation و اجرای قفل‌شدهٔ TEST را انجام می‌دهد. `--include-refit` همان برنده‌ها را با بودجهٔ متناظر روی دادهٔ بیشتر دوباره آموزش می‌دهد.

```bash
python paper_v10.py --stage develop --profile paper --protocol aemc-paper \
  --datasets ml-1m --data-root ./datasets --output ./results_v104/aemc_1m \
  --device cuda --include-refit

python paper_v10.py --stage develop --profile paper --protocol common \
  --datasets ml-100k --data-root ./datasets --output ./results_v104/common_100k \
  --device cuda --include-refit
```

برای جابه‌جایی دیتاست، `--datasets` و مسیر خروجی را عوض کنید. `--profile light` و `--methods Method1,Method6,Method7,AEMC-NE,AutoRec,BiasMF` حجم اجرای اولیه را کم می‌کنند. `--stage plan` تنظیمات و تعداد کارها را بدون آموزش نشان می‌دهد. ترکیب splitها، seedها و بودجه را قبل از اجرا در همان `plan` بررسی کنید. سقف‌های `--max-epochs` و `--baseline-max-epochs` مستقل‌اند. بودجهٔ SSD به‌طور پیش‌فرض ۶۴ گیگابایت سقف دارد و فضای آزاد فعلی نیز هنگام offload بررسی می‌شود.

| هدف | دستور با همان `--output` |
|---|---|
| جست‌وجوی مستقل و سریع‌تر روی عوامل معماری و loss | `python paper_v10.py --stage optimize --output OUT --optimize-level light` |
| ورود نتایج `optimize` به جست‌وجوی اصلی | `python paper_v10.py --stage scan --output OUT --optimized-configs OUT/ml-1m/optimize/OPTIMIZED_CONFIGS.json` |
| جست‌وجوی Validation | `python paper_v10.py --stage scan --output OUT` |
| آزمون قفل‌شده | `python paper_v10.py --stage test --output OUT` |
| Refit | `python paper_v10.py --stage refit --output OUT` |
| ضرایب loss | `python paper_v10.py --stage lossweights --output OUT` |
| Ablation | `python paper_v10.py --stage ablation --output OUT` |
| مقایسه در K ثابت | `python paper_v10.py --stage kstudy --output OUT` |
| کاهش دادهٔ TRAIN | `python paper_v10.py --stage sparsity --output OUT` |
| کالیبراسیون احتمالات Method7 در `common` | `python paper_v10.py --stage calibration --output OUT` |
| اکسل و شکل‌های مطالعه از خروجی موجود | `python paper_v10.py --stage report --output OUT` |
| اکسل و شکل‌های Refit از خروجی موجود | `python paper_v10.py --stage report-refit --output OUT` |
| بررسی منشأ و کامل‌بودن اجراها | `python paper_v10.py --stage audit --output OUT` |

`optimize` روی Validation همان split غربال‌گری پیشنهاد تولید می‌کند و پیش از اولین `scan` از تنظیمات آغازین هر روش شروع می‌کند. مسیر `--optimized-configs` را در اولین `scan` ثبت کنید تا گزینه در اجراهای بعدی بازیابی شود. اگر از `plan` یا `optimize` روی همین خروجی شروع کردید، اضافه کردن این گزینه تا قبل از ایجاد برنامهٔ `scan` مجاز است. دستور `--stage all --include-refit` مسیر اصلی و آزمایش‌های جانبی را اجرا می‌کند. برای ادامهٔ اجرای نیمه‌تمام همان مرحله و همان `--output` را بدهید. Recipe بودجهٔ مؤثر هر دیتاست را نگه می‌دارد. در ادامهٔ اجرا، کارهای کامل و گزارش‌های اصلی با ورودی یکسان بازاستفاده می‌شوند.

## نامزدهایی که وارد Validation می‌شوند

کنترل‌های ۱۰۰K از برندگان Validation آرشیو ۱۰.۰.۳ و کنترل‌های ۱M از آرشیو ۱۰.۰.۰ آمده‌اند. فایل `configs/v100x_validation_controls.json` فقط تنظیمات و نام منشأ را دارد. مقدار آغازین و ترکیب نامزدهای هر دیتاست در اجرای تازه قابل مشاهده است.

| روش | آزمایش‌های اولویت‌دار برای ML‑1M |
|---|---|
| Method1 | شعاع ثابت، decoder-only، هندسه با وزن کمتر و انتخاب checkpoint پس از کالیبراسیون |
| Method2 | دروازهٔ ثابت، دروازهٔ مبتنی بر فراوانی و اصلاح خوانش با دروازهٔ ثابت |
| Method3 | شعاع سراسری، decoder-only و خوانش residual با عرض ۱۲۸ |
| Method4 | حفظ سرهای مثبت و منفی، خوانش residual و اصلاح وزن مؤلفه‌های ممان |
| Method5 | پسین مستقل، صبر کمتر برای توقف و خوانش منظم‌شده |
| Method6 | تقاطع وزن loss و وجود transport با عرض و خوانش یکسان |
| Method7 | حفظ تاریخچه، مقایسهٔ خوانش bounded، decoder-only، وزن میانگین ensemble و dropout |
| Method8 | آزمون عرض decoder، نرخ یادگیری، کاهش وزن و دمای شعاع روی منبع پیوست‌شده |

خوانش جدید Methods 1–7 یک اصلاح محدود به دامنهٔ امتیاز از روی پیش‌بینی و آمار تاریخچه است. در آغاز، خروجی مدل پایه را بازمی‌گرداند. در هزینهٔ ماسک‌شده، امتیازهای هدف از تاریخچه‌ای که وارد خوانش می‌شود حذف می‌شوند. در بودجهٔ محدود، نامزدهای ثبت‌شده بررسی می‌شوند و تنظیمات نامزد برنده در `search/best_configurations.json` می‌آید. برای بررسی جداگانهٔ هر نامزد، `--search-jobs-per-method` را در یک خروجی تازه افزایش دهید.

پیش‌فرض اجرای Paper مطابق آرشیو، برندهٔ split غربال‌گری را منتقل می‌کند. برای جست‌وجوی جدا روی Validation هر split، `--search-all-splits` را پیش از شروع مطالعه اضافه کنید. شمار تکرارهای TEST در هر دو حالت ۲۰ است و هزینهٔ جست‌وجو در حالت دوم بیشتر می‌شود. ردیف‌های خروجی دامنهٔ انتخاب را در `selection_scope` ثبت می‌کنند.

## بررسی گلوگاه ML‑1M

`conditional_errors.csv` خطا را بر اساس تعداد امتیازهای TRAIN آیتم نشان می‌دهد. بخش عمدهٔ امتیازها در ML‑1M به آیتم‌های با بیش از ۱۰۰ مشاهده تعلق دارد. اختلاف در همین گروه کنار RMSE و MAE کل بررسی شود. Method1 با خوانش decoder-only کنترل مستقیم سهم هندسه است. نامزد `damped_geometry` هندسه را با وزن کمتر در آموزش نگه می‌دارد. نامزد `calibrated_checkpoint` برای Methods 1–7 توقف و انتخاب epoch را با پیش‌بینی کالیبره‌شده روی Validation انجام می‌دهد و RMSE خام همان epoch را هم ثبت می‌کند. Refit epoch انتخاب‌شده را ثابت نگه می‌دارد و پاسخ‌خوانی را روی بخش پایش Refit تنظیم می‌کند.

پایلوت Validation روی هر دو دیتاست به نفع کنترل آرشیوی Method7 تمام شد. دروازهٔ دو خوانش و بازسازی leave-one-out در نامزدهای اختیاری باقی ماندند. برای دیدن آن‌ها در آزمایش مستقل، سقف جست‌وجو را با `--search-jobs-per-method 0` بردارید و `--methods Method7` بدهید. leave-one-out همهٔ نسخه‌های یک زوج را پیش از نرمال‌سازی از ورودی بازسازی حذف می‌کند. `full_history_weight` مسیر بازسازی با امتیازهای مشاهده‌شدهٔ TRAIN را فعال می‌کند. `prediction_weight` سهم پیش‌بینی ماسک‌شده و سهم هر بازسازی را با هم مقیاس می‌دهد.

```bash
python paper_v10.py --stage scan --profile paper --protocol aemc-paper \
  --datasets ml-1m --methods Method1,Method7,AEMC-NE,AutoRec --search-all-splits \
  --data-root ./datasets --output ./results_v104/aemc_1m_audit --device cuda
```

با همین خروجی مراحل `test` و `refit` را اجرا کنید. برای ML‑100K و `common` یک خروجی جدا با پروتکل و دیتاست متناظر بسازید. `PAIRED_BASELINES.csv` تعداد اجراهای هر روش و تعداد زوج‌های مشترک را می‌دهد. `PUBLISHED_TARGET_GAPS.csv` فاصله تا عدد مقاله را همراه نام پروتکل نشان می‌دهد. مقایسه در `common` به صورت توصیفی خوانده شود. بیست split تصادفی روی یک دیتاست می‌توانند امتیازهای مشترک داشته باشند.

## بازتولید مقاله‌های رقیب

در جست‌وجوی رقابتی، AEMC‑NE نرخ‌های جداگانهٔ شبکهٔ اصلی و element-wise، مقداردهی اولیه و جریمه‌های مستقل را امتحان می‌کند. AutoRec گزینه‌های Rprop و Adam دارد. MF و BiasMF جریمهٔ عوامل و بایاس روی زوج‌های مشاهده‌شده را با بودجهٔ minibatch امتحان می‌کنند. کنترل‌های قدیمی رقبا نیز در جست‌وجو حضور دارند.

```bash
python paper_v10.py --stage develop --profile paper --protocol aemc-paper \
  --datasets ml-100k,ml-1m --output ./results_v104/aemc_replay \
  --device cuda --baseline-paper-replay --include-refit

python paper_v10.py --stage develop --profile paper --protocol autorec-paper \
  --datasets ml-1m --output ./results_v104/autorec_replay \
  --device cuda --baseline-paper-replay --include-refit
```

مسیر `aemc-paper` روی هر یک از ۲۰ split، ۶۴ ترکیب مستقل AEMC‑NE و شش جریمهٔ AutoRec را بررسی می‌کند. مسیر `autorec-paper` پنج split و I‑AutoRec با عرض ۵۰۰ و Rprop را اجرا می‌کند. برای کنترل هزینهٔ آزمایش کوتاه، `--methods AEMC-NE --split-seeds 4101` را به فرمان اول اضافه کنید. نرخ یادگیری، شیوهٔ مقداردهی، seed و اندازهٔ دادهٔ آموزش پس از تنظیم AEMC‑NE در `BASELINE_FIDELITY.json` با وضعیتشان ثبت می‌شوند. مقایسهٔ عدد مرجع با گزارش اجرای واقعی در `PAPER_REFERENCE_COMPARISON.csv`، فاصلهٔ همهٔ روش‌ها تا عدد AEMC‑NE در `PUBLISHED_TARGET_GAPS.csv` و بردهای جفت‌شده نسبت به خط مبنا در `PAIRED_BASELINES.csv` می‌آید. اعداد مرجع در انتخاب نامزد دخالت ندارند.

- [AEMC‑NE، بخش ۵٫۲ و جدول ۲](https://proceedings.iclr.cc/paper_files/paper/2024/file/6cd3ac24cdb789beeaa9f7145670fcae-Paper-Conference.pdf)
- [I‑AutoRec، آزمایش‌های MovieLens](https://users.cecs.anu.edu.au/~ssanner/Papers/www15.pdf)
- [MBMF، پروتکل تاریخی و جدول III](https://arxiv.org/pdf/1807.05515)

## Refit و بستهٔ بازبینی

Refit به‌طور پیش‌فرض ۱۰٪ از Validation را با کف ۳۰ امتیاز برای پایش و کالیبراسیون لازم مدل نگه می‌دارد. در پروتکل مقالهٔ AEMC‑NE این تقسیم نزدیک به ۸۹٫۵۵٪ آموزش، ۰٫۴۵٪ پایش و ۱۰٪ TEST است. برنده، تعداد epoch و TEST از اجرای اصلی می‌آیند. وزن‌های آخرین epoch ثابت ثبت می‌شوند. `REFIT_PROTOCOL.json` مشخصات اجرا و هش فایل نتایج اصلی را نگه می‌دارد. `REFIT_REPORT_STATUS.json` میزان پوشش و وضعیت تطبیق TEST را گزارش می‌کند. میانگین تغییرها نخست روی seedهای مشترک در هر split و سپس روی splitها حساب می‌شود.

Refit در Methods 1–7 نرخ weight decay هر گام را از بودجهٔ آموزش اولیه حفظ می‌کند. اگر در کنترل گرم‌آغاز AEMC‑NE، checkpoint مرحلهٔ خطی برنده شود، Refit با همان بودجهٔ گرم‌آغاز و صفر epoch از Adam اجرا می‌شود.

- `refit/REFIT_PAIRED_RUNS.csv` برای اختلاف هر split و seed، به همراه نوع تأیید TEST
- `refit/REFIT_VS_PRIMARY.csv` برای خلاصهٔ جفت‌شدهٔ RMSE، MAE، تعداد بردها و پوشش
- `refit/publication/research_tables.xlsx` برای اکسل و `refit/figures/refit_vs_primary.png` برای شکل جفت‌شده
- `refit/PAPER_TABLE.md` برای جدول Refit با نمایش پوشش ناقص در صورت توقف میانهٔ کار

برای گزارش‌گیری از خروجی‌های قدیمی، مسیر والد دیتاست را به `--stage report-refit --output` بدهید و `--datasets` و `--protocol` متناظر را انتخاب کنید. اگر جدول نهایی Refit ساخته نشده باشد، گزارش از کارهای کامل و موجود بازسازی می‌شود. در آرشیو قدیمی که هش امتیازهای TEST ندارد، وضعیت `pairs_only` مقدار اطلاعات موجود را نشان می‌دهد.

```bash
python collect_v10_outputs.py --v1004 ./results_v104/aemc_1m \
  --v1003 /path/to/archived/study --output ./v104_review_copy
```

بسته شامل تنظیمات، جدول‌های اصلی و جانبی، نمودارها، اکسل، لاگ‌های منتخب و وضعیت پوشش است. `--tables-only` نسخهٔ سبک‌تر را می‌سازد. `COLLECTION_MANIFEST.json` اندازه و فهرست فایل‌ها را برای انتخاب بستهٔ ارسالی ثبت می‌کند.
