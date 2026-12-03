# راهنمای اجرای MBMF ۱۰.۰.۴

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

`optimize` پیشنهاد تولید می‌کند. مسیر `--optimized-configs` را در اولین `scan` ثبت کنید تا همان گزینه در اجراهای بعدی بازیابی شود. اگر از `plan` یا `optimize` روی همین خروجی شروع کردید، اضافه کردن این گزینه تا قبل از ایجاد برنامهٔ `scan` مجاز است. دستور `--stage all --include-refit` مسیر اصلی و آزمایش‌های جانبی را پشت‌سرهم اجرا می‌کند. برای ادامهٔ اجرای نیمه‌تمام همان مرحله و همان `--output` را بدهید.

## نامزدهایی که وارد Validation می‌شوند

کنترل‌های ۱۰۰K از برندگان Validation آرشیو ۱۰.۰.۳ و کنترل‌های ۱M از آرشیو ۱۰.۰.۰ آمده‌اند. فایل `configs/v100x_validation_controls.json` فقط تنظیمات و نام منشأ را دارد. مقدار آغازین و ترکیب نامزدهای هر دیتاست در اجرای تازه قابل مشاهده است.

| روش | آزمایش‌های اولویت‌دار برای ML‑1M |
|---|---|
| Method1 | شعاع ثابت، decoder-only و ترکیب وزن‌های ۰٫۰۵/۰٫۹۵ با شعاع ثابت |
| Method2 | دروازهٔ ثابت، دروازهٔ مبتنی بر فراوانی و اصلاح خوانش با دروازهٔ ثابت |
| Method3 | شعاع سراسری، decoder-only و خوانش residual با عرض ۱۲۸ |
| Method4 | حفظ سرهای مثبت و منفی، خوانش residual و اصلاح وزن مؤلفه‌های ممان |
| Method5 | پسین مستقل، صبر کمتر برای توقف و خوانش منظم‌شده |
| Method6 | تقاطع وزن loss و وجود transport با عرض و خوانش یکسان |
| Method7 | حفظ تاریخچه، مقایسهٔ خوانش bounded، decoder-only، وزن میانگین ensemble و dropout |
| Method8 | آزمون عرض decoder، نرخ یادگیری، کاهش وزن و دمای شعاع روی منبع پیوست‌شده |

خوانش جدید Methods 1–7 یک اصلاح محدود به دامنهٔ امتیاز از روی پیش‌بینی و آمار تاریخچه است. در آغاز، خروجی مدل پایه را بازمی‌گرداند. در آموزش، امتیازهای هدف از تاریخچه‌ای که وارد خوانش می‌شود حذف شده‌اند. در بودجهٔ محدود، نامزدهای ثبت‌شده بررسی می‌شوند و تنظیمات نامزد برنده در `search/best_configurations.json` می‌آید. برای بررسی جداگانهٔ هر نامزد، `--search-jobs-per-method` را در یک خروجی تازه افزایش دهید.

پیش‌فرض بودجهٔ سبک و معمولی برندهٔ split غربال‌گری را منتقل می‌کند. به‌علت هم‌پوشانی splitهای تصادفی، این حالت برای توسعه مناسب است. برای ارزیابی اصلی، `--search-all-splits` را به فرمان نخست اضافه کنید تا انتخاب هر split فقط با Validation همان split انجام شود. تعداد تکرارهای مقالهٔ AEMC‑NE را با `--split-seeds "$(seq -s, 4101 4120)" --model-seeds 11` بازتاب دهید. ردیف‌های خروجی دامنهٔ انتخاب را در `selection_scope` ثبت می‌کنند.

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
