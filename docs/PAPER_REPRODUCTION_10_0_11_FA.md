# راهنمای بازتولید مقالهٔ BHE-CF

## شروع سریع

فرمان‌ها را از ریشهٔ مخزن اجرا کنید. در تمام نمونه‌ها `results_paper_revision` پوشهٔ اجرای مقاله است. آن را برای ادامهٔ همان مطالعه نگه دارید.

```bash
git clone --branch 10.0.11 --single-branch https://github.com/prestigegitserp/mb_v10_new.git
cd mb_v10_new
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r paper_reproduction/requirements.txt
python reproduce_paper_v10.py --stage smoke --threads 1
python reproduce_paper_v10.py --stage download --data-root ./datasets
python reproduce_paper_v10.py --stage plan --profile paper
```

تنظیمات مرجع مقاله روی CPU هستند. انتخاب مدل یا تعداد epoch از برچسب‌های Test استفاده نمی‌کند. برای دو کنترل کرنلیِ تازه، نصب PyTorch سازگار با CUDA و دادن `--kernel-device cuda` اختیاری است. آموزش سایر روش‌های مسیر مقاله همچنان طبق تنظیمات مرجع CPU است. برای نوت‌بوک می‌توانید همین فرمان‌های Python را با سلول ترمینال اجرا کنید. [نوت‌بوک مقاله](../notebooks/V10_Paper_Reproduction_FA.ipynb)

## کدام مسیر را اجرا کنم؟

| وضعیت | فرمان یا مسیر مناسب |
|---|---|
| بررسی نصب و پروتکل | `--stage smoke` و `--stage plan` |
| آزمون واقعی ارزان پیش از اجارهٔ سرور | `--stage all --profile lean --datasets ml-100k --first-split` |
| اجرای کامل مقاله و درخواست‌های داور از صفر | `--stage complete --profile paper` |
| خروجی خام کامل اجرای قبلی موجود است | `--stage review`، سپس `--stage supplement` و در پایان `--stage report` روی همان پوشه |
| فقط پنج Split تازه لازم است | `--stage supplement --study confirm` در پوشهٔ مستقل یا همان پوشهٔ مقاله |
| فقط یک بررسی تکمیلی لازم است | `--stage supplement --study kernels`، `time-free`، `temporal` یا `runtime` |
| آرشیو Fit/Hold/Test موجود است | `--stage report` یا `--stage report-followup` با `--replay-work` |
| فقط CSVهای تحویلی مقاله را دارید | `--stage revised-figures --numerical-data PATH` |

آزمون واقعی ارزان فقط یک Primary دارد. برای ساخت نتیجهٔ گزارش‌شدنی، پروفایل کامل را **بدون** `--first-split` اجرا کنید.

```bash
python reproduce_paper_v10.py --stage all --profile lean --datasets ml-100k --first-split --data-root ./datasets --output ./results_pilot --threads 4
python reproduce_paper_v10.py --stage complete --profile paper --data-root ./datasets --historical-evidence ./paper_history_evidence --output ./results_paper_revision --threads 4
```

مسیر `./paper_history_evidence` باید پوشهٔ CSVهای استخراج‌شده از `BHE_CF_Archived_Evidence.zip` باشد. این داده‌ها مستقیماً جدول‌ها و شکل‌های توسعه‌ای و HPO را تغذیه می‌کنند. نبود آن‌ها مانع اجرای آزمایش‌های تازه نیست و شکل مربوط به حساسیت تاریخی در manifest غایب اعلام می‌شود. در صورت داشتن آرشیو معتبر، برای بازسازی این بخش از نتایج نیازی به بازآموزی بیست Split تاریخی نیست.

## اجرای کامل در چند نوبت

برای محدودیت زمانی، اول 100K را اجرا کنید. سپس 1M و Book-Crossing را به‌ترتیب روی **همان** مسیر `--output` ادامه دهید. مسیر `revision_work/` را بین نوبت‌ها جابه‌جا یا خالی نکنید. بانک TRAIN، checkpointها و نتایج معتبر هر تکرار از همان پوشه خوانده می‌شوند.

```bash
python reproduce_paper_v10.py --stage complete --profile paper --datasets ml-100k --data-root ./datasets --output ./results_paper_revision --threads 4
python reproduce_paper_v10.py --stage complete --profile paper --datasets ml-1m --data-root ./datasets --output ./results_paper_revision --threads 4
python reproduce_paper_v10.py --stage complete --profile paper --datasets bookcrossing_case --data-root ./datasets --output ./results_paper_revision --threads 4
python reproduce_paper_v10.py --stage report --profile paper --historical-evidence ./paper_history_evidence --output ./results_paper_revision --threads 4
python reproduce_paper_v10.py --stage verify --output ./results_paper_revision
```

برای استفاده از اجرای کامل قبلی، کنترل‌ها و گزارش را مستقیماً روی همان مسیر اجرا کنید.

```bash
python reproduce_paper_v10.py --stage review --data-root ./datasets --output ./results_paper_revision --threads 4
python reproduce_paper_v10.py --stage supplement --data-root ./datasets --output ./results_paper_revision --threads 4
python reproduce_paper_v10.py --stage report --profile paper --historical-evidence ./paper_history_evidence --output ./results_paper_revision --threads 4
```

اگر بودجه برای چند نوبت کافی نیست، اول `--study confirm` را اجرا کنید. پنج Split تازه با AutoRec و AEMC‑NE بند اصلی داور دربارهٔ شواهد تأییدی را هدف می‌گیرد. سپس آزمون‌های زمان و کرنل و اندازه‌گیری هزینه را جدا اجرا کنید. مجموعه‌فرمان `--stage complete` همین مراحل را به‌صورت ترتیبی اجرا می‌کند.

## دامنهٔ آزمایش‌ها و هزینه

| مطالعه | ML‑100K | ML‑1M | Book‑Crossing |
|---|---|---|---|
| Primary مرجع | ۵ Split، 9101 تا 9105 | ۵ Split، 9101 تا 9105 | ۳ Split، 9301 تا 9303 |
| Refit مرجع | 9101، با Test و Fit/Hold ثابت | 9101، با Test و Fit/Hold ثابت | خارج از طراحی مقاله |
| تأیید قبلی و زمان مرجع | 9201 | 9201 | خارج از طراحی |
| تأیید تازه | ۵ Split، 9511 تا 9515 | ۵ Split، 9511 تا 9515 | خارج از درخواست تأیید MovieLens |
| SparseFC و GLocal‑K محلی | Split 9511 | Split 9511 | مدل‌های مرجع این آزمایش روی MovieLens‌اند |
| حذف زمان از مسیر کامل | جفت همسان با 9101 | جفت همسان با 9101 | دادهٔ مطالعه زمان ندارد |
| تقسیم زمانی واقعی | یک تقسیم ترتیب زمانی | یک تقسیم ترتیب زمانی | دادهٔ مطالعه زمان ندارد |
| latency و اوج RSS ایزوله | مدل‌ها و جفت‌های آمادهٔ 9201 | مدل‌ها و جفت‌های آمادهٔ 9201 | خارج از مقایسهٔ CPU مرجع |
| هزینهٔ آموزش ایزوله | بانک و اجرای ضروری هر روش روی 9511 | بانک و اجرای ضروری هر روش روی 9511 | خارج از مقایسهٔ تأییدی |

در پنج Split تازه، Lean، Complete، Ridge، Bank MLP، Bank Boosting، Residual ALS، AutoRec و AEMC‑NE روی همان جفت‌ها در Base، Shared‑SL و Shared‑Full اجرا می‌شوند. آموزش از تنظیمات ثابت و توقف روی Selection استفاده می‌کند. کنترل‌های ابلیشن، HPO توسعه‌ای، Seed دوم و CF‑NADE/OrdRec همان دامنهٔ گزارش‌شده در مطالعهٔ اصلی را دارند. Refit و نتایج تأییدی در جدول‌های جداگانه می‌آیند. بازپخش گزارش از روی خروجی‌های خام نیازی به آموزش این مدل‌ها ندارد.

SparseFC و GLocal‑K کنترل‌های ساختاریِ کم‌هزینهٔ PyTorch با عرض ۱۲۸، epoch سقف‌دار و توقف روی Selection هستند. اولی بازپارامتردهی وزن با کرنل محدود و دومی پیش‌آموزش کرنل محلی و تنظیم با کانولوشن سراسری دارد. برای اجرای آن‌ها روی همهٔ پنج Split، `--stage supplement --study kernels --kernel-all-splits` را بعد از تأیید اجرا کنید تا checkpointهای رقبا و بانک‌ها دوباره استفاده شوند. خروجی این کنترل‌های محلی باید با همین قید گزارش شود. [SparseFC](https://proceedings.mlr.press/v80/muller18a.html) · [GLocal‑K](https://arxiv.org/abs/2108.12184)

در حذف زمان، Split و نقش‌های 9101 ثابت می‌مانند. زمان از ورودی TRAIN پیش از ساخت بانک، ویژگی‌ها و سر احتمال حذف می‌شود. اگر checkpoint و هش مناسب موجود باشند، Base دو بازساز مستقل که از زمان استفاده نمی‌کنند دوباره آموزش داده نمی‌شود. در تقسیم زمانی، ترتیب TRAIN، Selection، Fit، Hold و Test سخت‌گیرانه است و timestampهای برابر در یک بخش می‌مانند. خروجی هم کل Test و هم خطای زیرگروه‌های دارای سابقه و بدون سابقه در TRAIN را دارد. تفاوت این دو زیرگروه در MovieLens مهم است.

بنچمارک CPU در یک پردازش جدا برای هر ترکیب Lean، Complete یا Ridge با Base، Shared‑SL و Shared‑Full اجرا می‌شود. ساخت ویژگی Query در latency لحاظ می‌شود و cold، warm و اوج RSS پردازش جدا ثبت می‌شوند. مقدار پیش‌فرض حداکثر ۸٬۱۹۲ جفت ثابت و پنج تکرار گرم است. `--benchmark-pairs 0` کل Test را می‌سنجد. اوج RSS شامل بارگذاری مدل و داده در همان پردازش است. برای اندازه‌گیری جدید، checkpointهای 9201 و بانک یا دادهٔ TRAIN لازم‌اند.

روی 9511، اجرای یک‌بارهٔ بانک و آموزش ضروری هر روش در پردازش جدا انجام می‌شوند. همان checkpointها برای تأیید استفاده می‌شوند. هزینهٔ کامل Base برای روش‌های وابسته به بانک از جمع دو اندازه‌گیری بانک و آموزش به دست می‌آید. اوج RSS هر پردازش جدا گزارش می‌شود. اگر checkpointها از قبل موجود باشند، برای ساخت عدد هزینه دوباره آموزش داده نمی‌شوند.

زمان اجرای کد CPU مقاله از اجرای قدیمی CUDA روی RTX 5090 قابل استنتاج نیست. برای برآورد روی ماشین خودتان، ابتدا Pilot 100K را برای بررسی مسیر و سپس یک تکرار تأییدی روی دیتاست پرهزینه در پوشهٔ Pilot زمان بگیرید. زمان هر تکرار تکمیلی در `FOLLOWUP_WALL_TIME.json` ثبت می‌شود. زمان‌های آزمایشی که از cache استفاده کرده‌اند هزینهٔ یک اجرای سرد را نشان نمی‌دهند. کامل‌کردن ML‑1M بیشترین هزینه را دارد. تقسیم کار به چند نوبت از دوباره‌کاری جلوگیری می‌کند.

در آزمون این شاخه، Split تازهٔ 9511 روی ML‑100K با ۴ thread CPU و PyTorch 2.7.1، شامل دو رقیب کرنلی و سه حالت پاسخ، حدود ۲ دقیقه و ۲۷ ثانیه طول کشید. این اندازه‌گیری به همان Split و ماشین آزمون مربوط است.

## خروجی‌ها و بازسازی شکل‌ها

| مسیر | کاربرد |
|---|---|
| `numerical_data/study_coverage.csv` | پوشش مطالعات مرجع |
| `numerical_data/referee_study_coverage.csv` | وضعیت تأیید، کنترل کرنل، حذف زمان، تقسیم زمانی و بنچمارک |
| `numerical_data/referee_*_point.csv` و `referee_confirmation_paired.csv` | خطای Base/Shared، اختلاف جفت‌شده، بازهٔ عدم قطعیت و تعداد برد |
| `numerical_data/referee_ordinal_coverage.csv` و `referee_decision_errors.csv` | پوشش، عرض بازه و MAE میانگین، گردکردن و دو میانه روی جفت‌های یکسان |
| `numerical_data/referee_shared_acceptance_summary.csv` و `referee_point_proposals.csv` | پذیرش واقعی Hold، تعداد فرصت‌ها و خطای پیشنهاد خام |
| `numerical_data/referee_complete_correction.csv` | توزیع جزء اصلاحی (C) و فاصلهٔ خروجی Complete از Anchor در checkpointهایی که آن جزء را صادر کرده‌اند |
| `numerical_data/referee_time_free_paired.csv` و `referee_temporal_support_errors.csv` | اثر حذف زمان روی جفت‌های ثابت و مقایسهٔ زمانی برحسب سابقه |
| `numerical_data/referee_isolated_query.csv` | cold/warm، تعداد جفت، تعداد thread و اوج RSS |
| `numerical_data/referee_isolated_training.csv` | زمان و RSS بانک و هر آموزش ضروریِ 9511 در پردازش‌های جدا |
| `publication/figures/` و `publication/tables/` | شکل‌های PDF و PNG و قطعه‌های LaTeX |
| `paper_results.xlsx` | یکجا برای بازبینی خروجی‌های CSV ساخت گزارش |
| `paper_integrity.json` و `integrity_*.json` | بازمحاسبه از پیش‌بینی‌های قفل‌شده و بررسی انطباق |

گزارش کامل سه شکل بازطراحی‌شدهٔ مقاله را با نام‌های `gate_groups_revision`، `decision_actions_revision` و `point_cost_revision` در قالب PDF و PNG تولید می‌کند. با CSVهای آخرین بستهٔ LaTeX هم می‌توانید بدون آموزش آن‌ها را بازسازی کنید.

```bash
python reproduce_paper_v10.py --stage revised-figures --numerical-data ./BHE_CF_Submission/numerical_data --output ./review_figures
```

جدول‌ها و نمودارهای بازتولید تازه را از مسیرهای بالا وارد پروژهٔ LaTeX مقاله کنید. متن و ادعاهای مقاله را بر اساس خروجی واقعی به‌روزرسانی کنید. تفاوت کوچک RMSE ممکن است ترتیب رقبا را عوض کند.
جدول‌های چندصفحه‌ای `referee_*.tex` از `longtable` استفاده می‌کنند.
شکل‌های `referee_confirmation`، `referee_temporal_support` و `referee_isolated_query` با کامل شدن داده‌های مربوط به همان آزمایش ساخته می‌شوند.

## ZIP قابل‌ارسال و آرشیو قابل‌ادامه

```bash
python collect_v10_outputs.py --paper-repro ./results_paper_revision --paper-history ./paper_history_evidence --paper-archive replay --output ./paper_delivery --zip
```

| حالت | محتوا |
|---|---|
| `--paper-archive summary` | جدول، شکل، Excel، گزارش و تنظیمات |
| `--paper-archive replay` | موارد بالا و آرایه‌های جفت‌شده، PMFها، لاگ Fit/Hold، تاریخچهٔ Selection و ورودی‌های خام گزارش |
| `--paper-archive resume` | موارد Replay و checkpointها، بانک‌های cache و فایل‌های بازیابی |
| `--tables-only` | حذف شکل‌ها و Excel از بسته برای انتقال سریع |

اگر پوشهٔ تاریخی ندارید، گزینهٔ `--paper-history` را از فرمان حذف کنید. در ZIP، فایل `PAPER_COLLECTION.json` هش هر فایل و `replay_gaps` را نشان می‌دهد. پوشهٔ اصلی را تا زمان بررسی ZIP و خروجی Verify نگه دارید. ZIP حالت Replay به بازحل جدول‌ها کمک می‌کند. برای ادامهٔ آموزش پس از انتقال به ماشین دیگری، حالت Resume مناسب است.

```bash
python reproduce_paper_v10.py --stage report --profile paper --replay-work ./paper_delivery/paper_reproduction/results_paper_revision/revision_work --historical-evidence ./paper_delivery/paper_reproduction/results_paper_revision/historical_evidence --output ./replayed_paper
python reproduce_paper_v10.py --stage verify --replay-work ./paper_delivery/paper_reproduction/results_paper_revision/revision_work --output ./replayed_paper
```

اگر آرشیو فقط مطالعات تأییدی و تکمیلی را دارد، به‌جای `--stage report` از `--stage report-followup` استفاده کنید.

## سایر متدهای شاخه

برای خروجی مسیر قدیمی و همهٔ متدهای موجود در اجرای قفل‌شده، از گزینهٔ `--paired-response` هنگام اجرای اصلی استفاده کنید. در این صورت بازتحلیل Legacy به آرایه‌های واقعی Fit/Hold/Test تکیه می‌کند.

```bash
python -m pip install -r requirements.txt
python paper_v10.py --stage develop --profile light --protocol aemc-paper --datasets ml-100k --paired-response --include-refit --device cuda --output ./results_v10/AEMC100K
python reproduce_paper_v10.py --stage legacy --legacy-run ./results_v10/AEMC100K --output ./results_paper_revision
python collect_v10_outputs.py --v10011 ./results_v10/AEMC100K --include-predictions --paper-repro ./results_paper_revision --paper-archive replay --output ./joint_delivery --zip
```
