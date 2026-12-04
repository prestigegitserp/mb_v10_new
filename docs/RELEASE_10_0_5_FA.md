# راهنمای MBMF ۱۰.۰.۵

## نامزدهای جدید

| دیتاست | نامزدهای اولویت‌دار | کنترل‌ها |
|---|---|---|
| ML‑100K | Method7 با تاریخچهٔ درجه‌دوم و کالیبراسیون شرطی | کنترل آرشیوی، تاریخچهٔ درجه‌دوم به‌تنهایی و کالیبراسیون شرطی به‌تنهایی |
| ML‑1M | Method7 با پاسخ طیفی دوطرفه و Method1 با decoder-only طیفی | کنترل آرشیوی، کالیبراسیون بدون بخش طیفی، decoder-only و شعاع ثابت |

تاریخچهٔ درجه‌دوم یک سیگنال جدا برای شدت امتیاز به encoder می‌دهد. وزن‌های این مسیر از صفر شروع می‌شوند. ماسک آموزش همان زوج کاربر و آیتم را از تمام کانال‌ها حذف می‌کند.

پاسخ طیفی از هر جهت یک رگرسیون جدا دارد. ردپای مشاهده و امتیازِ مرکز‌شده هر دو در زیرفضای ورودی حضور دارند. زیرفضا و بایاس‌ها از TRAIN می‌آیند. هر رگرسیون، سهم زوج هدف را هنگام ساخت ورودی خودش حذف می‌کند. روش‌های ۱ تا ۷ نامزد کالیبراسیون شرطی دارند و بخش طیفی برای ML‑1M وارد جست‌وجوی آن‌ها می‌شود.

کالیبراسیون شرطی پس از تثبیت وزن‌های مدل، از پشتیبانی کاربر و آیتم، میانگین‌های تاریخچه و اختلاف خوانش‌ها استفاده می‌کند. وزن رگرسیون در سه بخش Validation ارزیابی می‌شود و مدل تنها در صورت بهبود امتیاز cross-fit، اصلاح را فعال می‌کند. `val_selection_RMSE` معیار رتبه‌بندی جست‌وجو است. `val_RMSE` امتیاز پیش‌بینی نهایی پس از برازش روی کل Validation را نگه می‌دارد. در Method7، توزیع احتمال حول همان میانگین اصلاح‌شده ساخته می‌شود.

در ML‑1M تاریخچهٔ درجه‌دوم در جست‌وجوی گسترده قرار دارد. `--search-jobs-per-method` سقف نامزدها را مشخص می‌کند. عدد `0` جست‌وجوی بدون سقف را فعال می‌کند. Ablation برای برندهٔ واجد شرایط شامل `no_spectral_response`، `no_conditional_response` و `linear_rating_history` است.

## اجرای مقایسه

```bash
pip install -r requirements.txt

python paper_v10.py --stage scan --profile paper --protocol aemc-paper \
  --datasets ml-1m --methods Method1,Method5,Method7,AEMC-NE,AutoRec \
  --search-all-splits --data-root ./datasets --device cuda \
  --output ./results_v105/aemc_1m

python paper_v10.py --stage test --output ./results_v105/aemc_1m
python paper_v10.py --stage refit --output ./results_v105/aemc_1m
python paper_v10.py --stage audit --output ./results_v105/aemc_1m
```

برای ML‑100K یا `common`، دیتاست و پروتکل را در فرمان Scan تعیین کنید و پوشهٔ خروجی جدا بدهید. `--stage plan` بودجه و تعداد آموزش‌ها را نشان می‌دهد. `--search-all-splits` انتخاب را روی Validation هر split انجام می‌دهد. حالت انتقال برندهٔ split غربال‌گری برای بازپخش اجراهای آرشیوی در دسترس است. برای آزمون سبک از `--profile light` استفاده کنید.

بازتولید خط مبنای مقاله، شبکهٔ کامل جریمه‌های AEMC‑NE و AutoRec را با `--baseline-paper-replay` اجرا می‌کند. AutoRec و AEMC‑NE گرادیان encoder را یک بار در هر گام جمع می‌کنند. مسیر ReLU عنصر‌به‌عنصر AEMC‑NE روی CPU محاسبهٔ تکه‌خطی را به‌کار می‌برد. این تغییرها تابع هزینه و مجموعهٔ امتیازهای مشاهده‌شده را حفظ می‌کنند.

| خروجی | کاربرد |
|---|---|
| `search/validation_winners.csv` و `search/V8_SEARCH_PLAN.json` | برنده، معیار انتخاب و پوشش برنامهٔ جست‌وجو |
| `PAIRED_BASELINES.csv` | اختلاف جفت‌شده با خط مبناهای محلی و پوشش هر دو طرف |
| `PUBLISHED_TARGET_GAPS.csv` | فاصله تا RMSE مقاله، مرحلهٔ Primary یا Refit و تطبیق پروتکل |
| `refit/REFIT_REPORT_STATUS.json` | کامل بودن Refit و تطبیق زوج‌ها و امتیازهای TEST |
| `refit/publication/research_tables.xlsx` و `refit/figures/refit_vs_primary.png` | جدول و نمودار جفت‌شدهٔ Refit |

در AEMC‑NE مرجع، RMSE مقاله برای ML‑100K برابر `0.8767` و برای ML‑1M برابر `0.8248` است. آن‌ها را در کنار نتیجهٔ خط مبنای محلی و پوشش اجرای متناظر بخوانید. [جدول ۲ مقاله](https://proceedings.iclr.cc/paper_files/paper/2024/file/6cd3ac24cdb789beeaa9f7145670fcae-Paper-Conference.pdf)

برای آموزش نسخهٔ ۱۰.۰.۵ پوشهٔ خروجی تازه استفاده کنید. [نوت‌بوک ژوپیتر](../notebooks/V10_Workflow_FA.ipynb) و [راهنمای مراحل نسخهٔ قبل](RELEASE_10_0_4_FA.md) دستورهای `kstudy`، `lossweights`، `ablation`، `sparsity` و گردآوری خروجی را نیز دارند.
