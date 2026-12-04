# MBMF ۱۰.۰.۶

خطای باقی‌ماندهٔ Method7 در ۱۰.۰.۵ بین کاربرانی با تاریخچهٔ مشابه و بین آیتم‌هایی با الگوی مشابه همبستگی داشت. خوانش جدید رگرسیون‌های طیفی کاربر و آیتم را با تخمین محلی این خطا ترکیب می‌کند. کد همسایه برای هر ستون بعد از حذف سهم زوج هدف محاسبه می‌شود. جست‌وجوی وزن اصلاح از پیش‌بینی خارج‌از‌فولد در Validation استفاده می‌کند و اگر آن امتیاز بهتر نشود، خروجی مدل پایه حفظ می‌شود.

| تنظیم خوانش محلی | ML‑100K | ML‑1M |
|---|---:|---:|
| رتبهٔ زیرفضای طیفی | ۶۴ | ۱۹۲ |
| وزن کانال مشاهده | ۰٫۷۵ | ۰٫۵ |
| وزن کانال امتیاز درجه‌دوم | ۰٫۵ | ۰ |
| جریمهٔ رگرسیون طیفی | ۱٫۲۵ | ۱ |
| توان تعدیل جریمه با تعداد مشاهده | ۰٫۲۵ | ۰ |
| سهم پیش‌فرض Validation در پایش Refit | ۴۵٪ | ۱۰٪ |

این خوانش به‌عنوان نامزد مستقل هر یک از Method1 تا Method7 در MovieLens بررسی می‌شود. Method7 دو نامزد آموزش مشترک هم دارد. اولی خطای مربع را همراه با امتیاز احتمالی روی زوج‌های ماسک‌شدهٔ TRAIN بهینه می‌کند. دومی همان آموزش را با ورودی طیفی خارج‌از‌فولد ترکیب می‌کند. نسخه‌های بدون مؤلفهٔ محلی، بدون وزن احتمالی و بدون ورودی طیفی حین آموزش در Ablation قابل اجرا هستند.

در دادهٔ ترتیبی، هر مؤلفهٔ توزیع روی دو سطح امتیاز قرار دارد که میانگین پیش‌بینی را در بر می‌گیرند. امید ریاضی توزیع ترکیبی برابر خوانش نهایی است. برای امتیاز پیوسته از مخلوط بتا با میانگین مشترک استفاده می‌شود. ستون‌های NLL، RPS و Brier برای خروجی‌های احتمالی مناسب در دسترس‌اند. انتخاب نامزد اصلی بر اساس RMSE در Validation انجام می‌شود.

## آزمون روی MovieLens

اعداد زیر آزمایش‌های هدفمند CPU با تقسیم سراسری ۸۵٫۵/۴٫۵/۱۰، seed مدل ۱۱ و K=20 هستند. TEST بعد از تثبیت تنظیمات، checkpoint و کالیبراسیون باز شد. کنترل ۱۰.۰.۵ همان وزن‌های یادگرفته‌شده را با خوانش پیشین ارزیابی می‌کند. RMSE کمتر بهتر است.

| دیتاست | split | TEST کنترل ۱۰.۰.۵ | TEST محلی | Refit کنترل ۱۰.۰.۵ | Refit محلی |
|---|---:|---:|---:|---:|---:|
| ML‑100K | 4331 | 0.87200 | **0.86726** | 0.87364 | **0.86708** |
| ML‑100K | 4332 | 0.87637 | **0.86855** | 0.87992 | **0.86939** |
| ML‑1M | 4331 | 0.83101 | **0.82412** | 0.83071 | **0.82259** |
| ML‑1M | 4332 | 0.83317 | **0.82599** | 0.83173 | **0.82598** |

بودجهٔ Primary برای Method7 روی ML‑100K تا ۱۱۰ epoch و روی ML‑1M تا ۷۵ epoch بود. هر epoch سه گام داشت. برای Refit همان epoch انتخاب‌شده روی Validation Primary حفظ شد. Refit به TRAIN بخشی از Validation را اضافه می‌کند و زوج‌ها و امتیازهای TEST را با Primary تطبیق می‌دهد. با سهم پیشین ۱۰٪، در ML‑100K و split `4331` فقط ۴۵۰ امتیاز برای پایش باقی ماند و اصلاح فعال نشد. سهم ۴۵٪ در هر دو run ML‑100K معادل ۲۰۲۵ امتیاز برای پایش و کالیبراسیون است.

روی `4331` در ML‑100K، اجرای محلی AEMC‑NE به `0.88505` در TEST و `0.88383` در Refit رسید. AutoRec به `0.88111` و `0.87992` رسید. هر سه روش در Refit از سهم پایش ۴۵٪ و همان TEST استفاده کردند. روی ML‑1M، AEMC‑NE با بودجهٔ ۶۰۰ epoch به `0.83208` در TEST رسید. نامزد آموزش احتمالی Method7 در TEST روی ML‑100K به `0.86890` و روی ML‑1M با ورودی طیفی حین آموزش به `0.82883` رسید. بیشترین اختلاف امید توزیع و پیش‌بینی نقطه‌ای در این آزمون‌ها `1.43e-6` بود.

مرجع AEMC‑NE در جدول ۲ برای ML‑100K برابر `0.8767` و برای ML‑1M برابر `0.8248` است. مرجع میانگین ۲۰ split است. میانگین دو Primary جدید در ML‑1M برابر `0.82505` است و هنوز به مرجع نرسیده است. میانگین Refit در همین دو split برابر `0.82428` است و به دادهٔ آموزشی بیشتری دسترسی دارد. [جدول ۲ مقاله](https://proceedings.iclr.cc/paper_files/paper/2024/file/6cd3ac24cdb789beeaa9f7145670fcae-Paper-Conference.pdf)

## فرمان اجرا

برای جدول اصلی، جدا از `aemc-paper`، `--protocol common` و پوشهٔ تازه‌ای به کار ببرید. `develop` مسیر Scan، TEST و در صورت درخواست Refit را اجرا می‌کند. `all` آزمایش‌های جانبی و گزارش را هم اجرا می‌کند. برای دیدن بودجهٔ دقیق، ابتدا `plan` را با همان گزینه‌ها اجرا کنید.

```bash
python -m pip install -r requirements.txt

python paper_v10.py --stage develop --include-refit --profile paper \
  --protocol aemc-paper --datasets ml-100k,ml-1m --search-all-splits \
  --data-root ./datasets --device cuda --output ./results_v106/aemc

python paper_v10.py --stage develop --include-refit --profile paper \
  --protocol common --datasets ml-100k,ml-1m --search-all-splits \
  --data-root ./datasets --device cuda --output ./results_v106/common

python paper_v10.py --stage ablation --output ./results_v106/aemc
python paper_v10.py --stage report --output ./results_v106/aemc
python paper_v10.py --stage audit --output ./results_v106/aemc
```

برای بازتولید خط مبناها، اجرای زیر جریمه‌های مستقل AEMC‑NE و جریمه‌های AutoRec را روی Validation هر split بررسی می‌کند. برای جدول مقایسهٔ جفت‌شده با روش‌های پیشنهادی، آن‌ها را در یک مطالعه با seed و نقش‌های دادهٔ مشترک اجرا کنید.

```bash
python paper_v10.py --stage develop --include-refit --profile paper \
  --protocol aemc-paper --baseline-paper-replay --datasets ml-100k,ml-1m \
  --data-root ./datasets --device cuda --output ./results_v106/paper_baselines
```

| خروجی | محتوا |
|---|---|
| `search/validation_winners.csv` و `final_locked_test_all.csv` | تنظیم منتخب، بودجه، TEST و منشأ هر اجرا |
| `PAIRED_BASELINES.csv` و `PUBLISHED_TARGET_GAPS.csv` | اختلاف با خط مبنای محلی هم‌split و فاصله توصیفی تا مقاله |
| `refit/REFIT_PROTOCOL.json` و `refit/REFIT_PAIRED_RUNS.csv` | سهم پایش و مقایسهٔ همان run در TEST و Refit |
| `refit/publication/research_tables.xlsx` و `refit/figures/refit_vs_primary.png` | جدول و شکل Refit |
| `refit/figures/refit_probability.png` | تغییر NLL، RPS و Brier روی اجراهایی که در هر دو مرحله امتیاز احتمالی دارند |

برای بازسازی جدول و شکل از اجراهای موجود `--stage report-refit` را با مسیر مطالعه اجرا کنید. برای انتقال خروجی، این فرمان اکسل‌ها، شکل‌ها، جدول‌ها و منشأ اجرا را کپی می‌کند و checkpointها و آرشیوهای سنگین پیش‌بینی را کنار می‌گذارد.

```bash
python collect_v10_outputs.py --v1005 ./results_v105/aemc \
  --v1006 ./results_v106/aemc --output ./analysis_copy
```

[نوت‌بوک ژوپیتر](../notebooks/V10_Workflow_FA.ipynb) · [آرگومان‌ها و بودجه‌ها](ARGUMENTS_FA.md) · [پروتکل‌ها و خط مبناها](PROTOCOLS_AND_BASELINES_FA.md)
