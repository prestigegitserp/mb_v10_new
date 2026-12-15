# راهنمای بازتولید آزمایش‌های BHE-CF

برای اجرای نسخهٔ کامل‌تر و آزمایش‌های تکمیلی داور، به [راهنمای ۱۰٫۰٫۱۱](PAPER_REPRODUCTION_10_0_11_FA.md) مراجعه کنید.

این راهنما برای شاخهٔ `10.0.10` است. مسیر آزمایش مقاله `reproduce_paper_v10.py` و نوت‌بوک `notebooks/V10_Paper_Reproduction_FA.ipynb` کنار برنامهٔ اصلی `paper_v10.py` قرار دارند. هر فرمان را از ریشهٔ مخزن اجرا کنید.

## ۱. آماده‌سازی

برای بازتولید مرجع از Python 3.11 یا 3.12 و ترجیحاً PyTorch 2.7.1 استفاده کنید. دستورهای Python زیر در PowerShell، ترمینال لینوکس و سلول نوت‌بوک قابل اجرا هستند.

```powershell
git switch 10.0.10
git pull --ff-only origin 10.0.10
python -m pip install -r requirements.txt -r paper_reproduction/requirements.txt
python reproduce_paper_v10.py --stage smoke --threads 1
python reproduce_paper_v10.py --stage download --data-root ./datasets
```

آزمون smoke سبک و بدون دادهٔ بیرونی است. دانلود داده برای ML‑100K، ML‑1M و زیرمجموعهٔ Book‑Crossing مقاله است. اگر فایل‌ها را داری، مسیر `--data-root` را بده. هش سه فایل قبل از آموزش کنترل می‌شود. Book‑Crossing این مطالعه زیرمجموعهٔ explicit پنج‌هسته‌ای با ۳۹٬۵۲۰ امتیاز و ده سطح اصلی است. commit منبع و هش ورودی در `paper_reproduction/config/bookcrossing_provenance.json` ثبت شده‌اند.

## ۲. انتخاب بودجه

| هدف | گزینه‌های اجرا | پوشش |
|---|---|---|
| بررسی تنظیمات و Splitها | `--stage plan` | نمایش تنظیمات، هش‌ها و برنامه بدون آموزش |
| آزمون واقعی ارزان | `--stage all --profile lean --datasets ml-100k --first-split` | یک Primary 100K با بانک، Lean، Shared و خروجی احتمالات |
| اجرای سبک روی سه دامنه | `--stage all --profile lean` | پنج Split هر MovieLens، سه Split کتاب، Refit منتخب MovieLens و کنترل‌های بانک |
| Lean با رقبا | به حالت Lean، `--include-reconstruction` اضافه کنید | AutoRec و AEMC‑NE روی جفت‌های همان اجرا |
| بازتولید آزمایش‌های مقاله | `--stage all --profile paper` | Lean، Complete، رقبا، ابلیشن‌ها، Seed دوم، تأیید، Primary و Refit |
| کنترل‌های آخرین داوری | `--stage review` روی خروجی موجود یا `--review-checks` هنگام اجرای کامل | سقف Lean، Linear/Tanh، حساسیت ریسک و کنترل‌های احتمال |
| ساخت مجدد خروجی از نتایج موجود | `--stage report --profile paper` | بررسی پیش‌بینی‌ها و ساخت CSV، Excel، شکل و LaTeX |

اجرای مناسب برای شروع روی یک Split:

```powershell
python reproduce_paper_v10.py --stage all --profile lean --datasets ml-100k --first-split --data-root ./datasets --output ./results_paper_pilot --threads 4
```

اجرای کامل مقاله:

```powershell
python reproduce_paper_v10.py --stage all --profile paper --data-root ./datasets --output ./results_paper_revision --threads 4
```

برای کنترل هزینه می‌توان `--datasets ml-100k`، سپس `--datasets ml-1m` و بعد `--datasets bookcrossing_case` را در سه نوبت روی **همان خروجی کامل** اجرا کرد. در انتها گزارش کل را بسازید. برای جلوگیری از دوباره‌کاری، مسیر خروجی، فایل‌های بانک و checkpointها را نگه دارید. برنامه از فایل‌های موجود و معتبر استفاده می‌کند. تغییر پروفایل یا ادامهٔ دیتاست‌های دیگر را در حالت ترتیبی انجام دهید.

اعداد زمان مقاله برای بانک+سر نقطه‌ای Complete و Lean روی CPU، حدود ۱۲۳٫۶۶ در برابر ۲۷٫۳۳ ثانیه برای 100K و ۷۳۹٫۲۵ در برابر ۲۹۹٫۵۰ ثانیه برای 1M در یک Split بودند. بازتولید کامل، هزینهٔ AutoRec، AEMC‑NE، ابلیشن و سرهای توزیع را هم دارد. زمان کامل روی RTX 5090 از این اندازه‌گیری قابل استنتاج نیست. مطالعهٔ مرجع مقاله با CPU اجرا می‌شود و اجرای معمول شاخه از `--device cuda` پشتیبانی می‌کند.

## ۳. طراحی آزمایش مقاله و ترتیب اجرا

- هر MovieLens پنج Split Primary با شناسه‌های 9101 تا 9105 دارد. Seedهای 11 و 29 برای Lean در مطالعهٔ کامل تکرار می‌شوند. Split 9201 برای تأیید جداگانه است.
- Refit مقاله روی 9101 هر MovieLens، epoch منتخب Primary و جفت‌های Test و Fit/Hold را حفظ می‌کند. این خروجی با Primary ادغام نمی‌شود.
- سناریوهای Base، Shared-SL و Shared-Full، کنترل clip، Risk-selective، equal-input ridge و MLP، خطای دنباله و بازهٔ جفت‌شدهٔ کاربران جداگانه صادر می‌شوند.
- سرهای Maximum Entropy و Hard-linear روی همان forecast و با Fit/Hold ساخته می‌شوند. Mean، Nearest و Median را جدا مقایسه کنید. RMSE و MAE، NLL، RPS، کالیبراسیون و پوشش جدا هستند.
- مطالعهٔ کامل، معماری هندسی Complete، کنترل‌های بانک، ablationهای retrained، AutoRec/AEMC‑NE، کنترل‌های مستقل BiasMF، SVD++، BMC و OrdRec و نسخهٔ محلی CF‑NADE‑S را دارد. طراحی شامل جست‌وجوی کامل بازتولید رسمی CF‑NADE، ReDa، DRPRA، GC‑MC یا آزمایش ML‑10M نیست.
- آزمایش‌های بودجه و Linear/Tanh از Selection استفاده می‌کنند. بررسی regularization و حذف ستون‌های زمان در سر احتمالات روی Hold انتخاب می‌شود. تغییر کران ریسک در فایل مستقل گزارش می‌شود.

اجرای کنترل‌های تازهٔ داوری پس از پایان اجرای اولیه:

```powershell
python reproduce_paper_v10.py --stage review --datasets ml-100k --data-root ./datasets --output ./results_paper_revision --threads 4
```

## ۴. اجرای سایر متدهای شاخه و افزودن تحلیل‌های مقاله

اگر اجرای قبلی NPZهای locked و نقش‌های مستقل Fit/Hold دارد، مرحلهٔ Legacy را مستقیم اجرا کن. در اجرای تازه گزینهٔ `--paired-response` را از اول اضافه کن تا فایل‌های لازم ذخیره شوند. نمونهٔ نسبتاً سبک:

```powershell
python paper_v10.py --stage develop --profile light --protocol aemc-paper --datasets ml-100k --paired-response --include-refit --device cuda --output ./results_v10/AEMC100K
python reproduce_paper_v10.py --stage legacy --legacy-run ./results_v10/AEMC100K --output ./results_paper_revision --threads 4
```

`--stage all` در فرمان اول همهٔ مراحل قدیمی از جمله مطالعات اضافی را اجرا می‌کند و سنگین‌تر است. تحلیل Legacy برای **تمام متدهای حاضر در فایل locked** همان اجرای MovieLens انجام می‌شود. Base و Native اصلی خوانده می‌شوند و Shared-SL، Shared-Full، سرهای احتمالات، Mean/Nearest/Median، P95AE/ES95 و CI جفت‌شده اضافه می‌شوند. قرارداد نقش‌های قبلی audit می‌شود. اگر Fit/Hold در Refit قدیمی کوچک‌تر شده‌اند، تفاوت در `refit_role_alignment.csv` می‌آید. اگر فقط CSV تجمعی داری، محاسبات جفت‌به‌جفت به NPZهای قبل از جمع‌آوری نیاز دارند.

## ۵. ساخت شکل‌ها، جدول و فایل نهایی

```powershell
python reproduce_paper_v10.py --stage report --profile paper --output ./results_paper_revision --historical-evidence ./paper_history_evidence --threads 4
```

دادهٔ تاریخی همراه گزارش جداگانه است. `--historical-evidence` را به پوشهٔ حاوی CSVهای آرشیوی بده. برنامه با آن پنل حساسیت قدیمی، HPO توسعه‌ای و جدول‌های مقایسه‌ای ضمیمه را از شواهد تاریخی می‌سازد. داده‌های تازه از پوشهٔ اجرای همین مطالعه خوانده می‌شوند. برای بازسازی از آرشیو موجود با چینش `revision_work` می‌توان `--replay-work PATH` را به `--stage report` اضافه کرد.

خروجی‌ها در `paper_results.xlsx`، `numerical_data/`، `publication/tables/` و `publication/figures/` قرار می‌گیرند. شکل‌ها PDF برداری و PNG هستند. با دادهٔ تاریخی کامل، هر ۱۹ شکل مقاله و شکل‌های تکمیلی Lean تولید می‌شوند. اگر آرشیو توسعه در دسترس نباشد، پنل حساسیت تاریخی در manifest به‌عنوان غایب مشخص می‌شود. وضعیت کامل‌بودن جفت‌های مقایسه در `study_coverage.csv` و بازمحاسبهٔ اعداد در `paper_integrity.json` ثبت می‌شوند.

## ۶. خروجی‌گیری با collect_v10_outputs

```powershell
python collect_v10_outputs.py --v10010 ./results_v10/AEMC100K --paper-repro ./results_paper_revision --output ./paper_delivery --zip
```

| گزینه | کاربرد |
|---|---|
| `--paper-repro` | خروجی تازهٔ مقاله، review و Legacy، شامل جداول، شکل‌ها، Workbook و manifest |
| `--include-paper-pairs` | فایل‌های NPZ هر جفت و PMF برای تحلیل بعدی |
| `--include-paper-checkpoints` | checkpointهای نهایی با حجم بیشتر |
| `--include-predictions` | NPZهای locked شاخهٔ اصلی برای Legacy |
| `--paper-work` | مسیر آرشیو `revision_work` هنگام بسته‌بندی خروجی replay |
| `--tables-only` | جمع‌آوری سبک جداول و فراداده |
| `--zip` | ساخت ZIP کل جمع‌آوری |

فرمان قابل ارسال برای تحلیل دوباره، با پیش‌بینی‌ها:

```powershell
python collect_v10_outputs.py --paper-repro ./results_paper_revision --include-paper-pairs --output ./paper_delivery_with_pairs --zip
```

پس از اجرا، مسیر ZIP و `COLLECTION_MANIFEST.json` را چک کن. `--paper-repro` اسکن و آموزش راه نمی‌اندازد.
