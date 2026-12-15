# MBMF ۱۰.۰.۱۱

مسیر بازتولید کامل مقاله، پنج Split تأییدی، تحلیل‌های داوری و ZIP قابل بازپخش در راهنمای تازه آمده‌اند. [راهنمای بازتولید ۱۰.۰.۱۱](docs/PAPER_REPRODUCTION_10_0_11_FA.md)

بازطراحی و آموزش هر هشت روش، کنترل‌های ابلیشن، نتایج قفل‌شده و گزارش Primary و Refit در راهنمای نسخه آمده‌اند. [راهنمای ۱۰.۰.۱۰](docs/RELEASE_10_0_10_FA.md)

| سند | محتوا |
|---|---|
| [notebooks/V10_Workflow_FA.ipynb](notebooks/V10_Workflow_FA.ipynb) | اجرای Paper روی ژوپیتر با طراحی ۲۰ split آرشیو و Refit |
| [docs/ARGUMENTS_FA.md](docs/ARGUMENTS_FA.md) | همهٔ آرگومان‌ها، همهٔ مرحله‌ها، بودجهٔ هر پروفایل و تنظیمات مدل |
| [docs/PROTOCOLS_AND_BASELINES_FA.md](docs/PROTOCOLS_AND_BASELINES_FA.md) | تنظیمات مقالات رقیب (AEMC-NE، AutoRec، MBMF)، اعداد گزارش‌شده، پروتکل A/B و دلیل فاصله با عدد مقالات |
| [docs/MODEL_ARCHITECTURES_FA.html](docs/MODEL_ARCHITECTURES_FA.html) | شکل معماری Method1 تا Method7 (از روی کد)، آنچه در نسخهٔ ۱۰ روی هر مدل تغییر کرد، فاصله با عدد AEMC-NE و پیشنهادهای بهبود |
| [docs/V8_RESULTS_REVIEW_FA.md](docs/V8_RESULTS_REVIEW_FA.md) | ارزیابی نتایج اجراهای نسخه۸ شما، نقاط قوت/ضعف هر مدل، اشکال‌های پیدا‌شده و فهرست کامل تغییرات v10 |

## نصب

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
```

دیتاست‌ها در `./datasets` (یا مسیر `--data-root`):
`ml-100k/u.data`، `ml-1m/ratings.dat`، `ml-10M100K/ratings.dat`، `jester/*.xls`، `bookcrossing/BX-Book-Ratings.csv`. دیتاست synthetic خودکار ساخته می‌شود.

## سه فرمان اصلی

```bash
# ۱) آزمون موفقیت (سبک ولی کامل؛ ML-1M حدود ۴ تا ۵ ساعت روی RTX 5090)
python paper_v10.py --stage all --profile light --datasets ml-1m --output ./results_v10/light_ml1m --device cuda

# ۲) اجرای مقاله (هر دیتاست حدود یک روز؛ زمان را اول تخمین بزنید)
python estimate_v10.py --profile paper --dataset ml-1m
python paper_v10.py --stage all --profile paper --datasets ml-1m --output ./results_v10/paper_ml1m --device cuda

# ۲-الف) جست‌وجوی معماری و وزن loss روی Validation پیش از scan
python paper_v10.py --stage optimize --profile paper --datasets ml-1m --output ./results_v10/opt_ml1m --device cuda --optimize-level light
python paper_v10.py --stage all --profile paper --datasets ml-1m --output ./results_v10/paper_ml1m --device cuda \
  --optimized-configs ./results_v10/opt_ml1m/ml-1m/optimize/OPTIMIZED_CONFIGS.json

# ۳) بازتولید پروتکل مقالهٔ AEMC-NE (Protocol A، جدا از جدول اصلی)؛ با refit روی TRAIN+VAL
python paper_v10.py --stage develop --include-refit --profile paper --protocol aemc-paper --datasets ml-1m \
  --methods AutoRec,AEMC-NE,BiasMF,Method7 \
  --split-seeds 4101,4102,4103,4104,4105,4106,4107,4108,4109,4110,4111,4112,4113,4114,4115,4116,4117,4118,4119,4120 \
  --model-seeds 11 --output ./results_v10/repro_aemc_ml1m --device cuda
```

برای ادامه پس از قطع شدن، **همان فرمان** را دوباره اجرا کنید؛ کارهای تمام‌شده دوباره آموزش داده نمی‌شوند. مرحله‌های بعدی فقط `--stage` و `--output` لازم دارند (بقیه از `V10_RECIPE.json` خوانده می‌شود).

```bash
python paper_v10.py --stage plan   --output ./results_v10/paper_ml1m   # فقط تنظیمات و شمار آموزش‌ها؛ بدون آموزش
python paper_v10.py --stage status --output ./results_v10/paper_ml1m   # وضعیت کامل‌بودن
python paper_v10.py --stage report --output ./results_v10/paper_ml1m   # ساخت دوبارهٔ جدول/نمودار بدون آموزش
```

## مرحلهٔ `all` دقیقاً چه می‌کند

| ترتیب | مرحله | داده | خروجی اصلی |
|---|---|---|---|
| 1 | `scan` | TRAIN برای آموزش، VALIDATION برای انتخاب؛ فقط split اول و seed اول | `search/validation_winners.csv`، `search/best_configurations.json` |
| 2 | `test` | برندهٔ هر روش منجمد و روی **همهٔ** splitها و seedها یک بار روی TEST ارزیابی می‌شود | `PAPER_TABLE.md/csv`، `final_locked_test_summary.csv`، `publication/figures/` |
| 3 | `lossweights` | شبکهٔ α/β روی VALIDATION، سپس فقط بهترین و وزن اصلی روی TEST | `lossweights/LOSS_WEIGHT_SUMMARY.csv` و نمودارها |
| 4 | `ablation` | حذف هر سازوکار از برندهٔ منجمد (split اول) | `ablations/ablation_summary.csv` |
| 5 | `kstudy` | K ثابت (۱۰، ۲۰، ۵۰) با تنظیمات منجمد | `kstudy/figures/` |
| 6 | `sparsity` | حذف بخشی از TRAIN؛ VAL/TEST ثابت | `sparsity/figures/` |
| 7 | `calibration` | Method7 با انتخاب NLL روی VALIDATION | `calibration/` |
| 8 | `report`، `audit` | بدون آموزش | `MANUSCRIPT_CHECKLIST.md`، `V8_VALIDATION_AUDIT.json` |

مرحلهٔ اختیاری `refit` (با `--include-refit` یا `--stage refit`): برندهٔ منجمد هر روش، با همان تعداد epoch که VALIDATION انتخاب کرده بود، روی TRAIN + VALIDATION دوباره آموزش می‌بیند و یک بار روی TEST ارزیابی می‌شود. خروجی جدا: `refit/PAPER_TABLE.md`، `refit/REFIT_VS_PRIMARY.csv`. این همان روال رایج پروتکل‌های 90/10 است و برای مقایسه با عدد مقالهٔ AEMC-NE/AutoRec مناسب‌تر است؛ جدول اصلی (آموزش فقط روی TRAIN) را جایگزین نمی‌کند.

TEST هرگز در انتخاب تنظیمات، epoch یا وزن لاس استفاده نمی‌شود. در ابتدای هر مرحله جدول کامل تنظیمات واقعی (epoch، lr، batch، hidden، وزن‌های لاس، تنظیم‌گرها) چاپ و در `<output>/<dataset>/RUN_SETTINGS_<stage>.md` ذخیره می‌شود.

## خروجی‌هایی که مستقیم در مقاله می‌روند

```
<output>/<dataset>/
  PAPER_TABLE.md / .csv              جدول اصلی: RMSE، MAE، NMAE، NDCG@1/5/10/50، P/R@10، F1، TRAIN/VAL RMSE (میانگین ± SD روی splitها)
  PAPER_REFERENCE_COMPARISON.csv     عدد ما کنار عدد مقالهٔ رقیب، با برچسب «همان پروتکل؟»
  final_locked_test_all.csv          همهٔ اجراها (هر split و seed) با train_/val_/test_ برای همهٔ معیارها
  final_wilcoxon_holm.csv            آزمون جفتی (با ≥۲ split)
  publication/figures/               RMSE/MAE/NMAE رتبه‌بندی TEST، منحنی‌های TRAIN/VAL، خطا بر حسب تعداد امتیاز، …  (PNG 300dpi + PDF)
  publication/research_tables.xlsx   همهٔ جدول‌ها در یک فایل Excel
  refit/PAPER_TABLE.md, refit/REFIT_VS_PRIMARY.csv   (فقط با --include-refit)
  lossweights/  ablations/  kstudy/  sparsity/  calibration/
  RUN_SETTINGS_<stage>.md            تنظیمات واقعی هر مرحله
  MANUSCRIPT_CHECKLIST.md            کدام بخش‌ها کامل‌اند
```

پوشه‌های `search/jobs/*` و `lossweights/jobs/*` آرشیو داخلی‌اند (برای ادامه و ممیزی) و لازم نیست باز شوند.

## BHE-CF paper experiments

[راهنمای بازتولید آزمایش‌های مقاله](docs/PAPER_REPRODUCTION_FA.md) و نوت‌بوک مرحلهٔ دوم `notebooks/V10_Paper_Reproduction_FA.ipynb`.
