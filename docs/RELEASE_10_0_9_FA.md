# MBMF ۱۰.۰.۹

این شاخه از `10.0.8` شروع می‌شود. در Method7، دو پیش‌بینی کرنلیِ مبتنی بر تاریخچهٔ کاربر و آیتم وارد آموزش می‌شوند. در ارزیابی جفت‌شده، انتخاب مدل، برازش اصلاح و پذیرش آن روی سه بخش مجزای Validation انجام می‌شود. این مسیر برای Primary و Refit در هر پنج پروتکل MovieLens در دسترس است.

## معماری و برازش

در ۱۰.۰.۸ نقطهٔ شروع Method7 از پیش‌بینی طیفی، حل محلی و، در بعضی نامزدها، شواهد هم‌امتیازی به‌دست می‌آمد. ۱۰.۰.۹ دو نمای تازه می‌سازد. ماتریس باقی‌ماندهٔ امتیازها و ماسک مشاهده از TRAIN ساخته می‌شوند. برای پیش‌بینی یک هدف، مؤلفهٔ همان هدف از صورت و نُرم شباهت دو نمایه کم می‌شود. روی شباهت نرمال‌شدهٔ `s`، کرنل `0.1 + s + s²` استفاده می‌شود. با `λ > 0`، جملهٔ Ridge دستگاه حل را منظم می‌کند. در هدف‌های کم‌نمونه، حل مستقیم است. برای هدف‌های پرتراکم، پایهٔ Nyström با یک seed ثابت ساخته می‌شود و همهٔ پاسخ‌های مشاهده‌شده در حلِ کاهش‌رتبه وارد می‌شوند.

| نقطهٔ شروع `kernel_anchor` | ML‑100K | ML‑1M |
|---|---:|---:|
| `kernel_history_ridge` | 0.35 | 0.075 |
| `kernel_history_exposure` | 2.0 | 1.4 |
| `kernel_history_landmarks` | 384 | 192 |
| جریمهٔ ریدجِ نقطهٔ شروع `innovation_anchor_ridge` | 0.001 | 0.001 |
| وزن زیان پیشنهادِ تاریخچه `innovation_proposal_weight` | 0.35 | 0.22 |

در TRAIN، هر زوج و همهٔ تکرارهایش در یک fold قرار می‌گیرند. برای هر fold، پیش‌پردازش طیفی، حل کرنلی و ورودی تاریخچه از متمم آن fold ساخته می‌شوند. مدل باقی‌ماندهٔ خطا نسبت به پیش‌بینی اولیه را یاد می‌گیرد. برازش نقطهٔ شروعِ Ridge همهٔ ویژگی‌های خارج از fold و پاسخ‌های TRAIN را کنار هم استفاده می‌کند. RMSE این برازش **درون‌نمونه‌ای** است. هنگام پیش‌بینی دادهٔ بیرونی، نمایه‌ها از TRAIN همان فاز می‌آیند. `kernel_corating_anchor`، نامزدهای ۱۰.۰.۸ و برش `no_kernel_history` امکان مقایسهٔ سازوکارها را فراهم می‌کنند. فرضیهٔ کرنلی در این نسخه برای Method7 است. نامزدهای اختصاصی Methods 1–8 و ثبت مسیر آموزش همهٔ روش‌ها در مطالعه موجودند.

در یک کنترل هم‌شرایط روی بخش انتخاب Validation در ML‑100K، با split `5331`، seed مدل `11`، سقف ۷۰ epoch و ۲۷۰۰ زوج، RMSEِ `train_anchor` و `co_rating_anchor` از ۱۰.۰.۸ به‌ترتیب `0.87439` و `0.87476` بود. افزودن کرنل به `train_anchor` آن را به `0.86938` رساند. این آزمایش فقط بخش انتخاب را امتیازدهی کرد. نتایج TEST نسخه‌های قبلی روی splitهای دیگر برای جداکردن سهم کرنل کافی نیستند.

## مسیر انتخاب و آزمون

- `--paired-response` درون Validation را تقریباً به ۶۰٪ برای انتخاب checkpoint و تنظیمات، ۲۰٪ برای برازش اصلاح و ۲۰٪ برای پذیرش اصلاح تقسیم می‌کند. تخصیص بر اساس شناسهٔ زوج و seed است. در `aemc-paper` سهم بیرونی همچنان ۸۵٫۵٪ TRAIN، ۴٫۵٪ Validation و ۱۰٪ TEST است.
- **Base** خروجی checkpointِ انتخاب‌شده بر مبنای Validation و پیش از اصلاحِ Validation را ثبت می‌کند. نقطهٔ شروع Ridge آموزش‌دیده روی TRAIN جزئی از معماری Base است. **Native** اصلاح مختص هر مدل را در صورت پذیرش ثبت می‌کند. **Shared** خانوادهٔ ویژگی‌ها، شبکهٔ جریمه و قاعدهٔ پذیرش یکسان را روی پیش‌بینی‌های Base هر روش اعمال می‌کند. Shared آموزش شبکه را تکرار نمی‌کند.
- برازش اصلاح Shared و Ridge بومی در `response_fit` انجام می‌شود. برای Shared، جریمه با cross-validation داخلیِ همین بخش انتخاب می‌شود. `response_hold` برای هر روش فقط تصمیم پذیرشِ نامزد ثابت یا بازگشت به Base را می‌دهد. ضرایب کاندید ردشده هم برای ممیزی ذخیره می‌شوند. گیتِ پاسخ بهبود MSE را می‌سنجد. MAE هم ثبت می‌شود و ممکن است جهت دیگری داشته باشد.
- **Refit** تنظیمات و تعداد epoch منتخب Primary را به ارث می‌برد و از ابتدا آموزش می‌بیند. دادهٔ پایش از هر نقش Validation جداگانه نمونه‌برداری می‌شود. سایر زوج‌های Validation به TRAIN منتقل می‌شوند. در ML‑100K سهم پایش ۴۵٪ و در ML‑1M سهم پایش ۱۰٪ از Validation اولیه است. زوج‌های پایش هر نقش زیرمجموعهٔ همان نقش در Primary هستند. TEST در هر دو فاز با هش شناسه و برچسب بررسی می‌شود.
- `common`، `aemc-paper`، `autorec-paper`، `aemc-mcar` و `aemc-mnar` اتکای یکسان به این سه نقش دارند. در MCAR و MNAR قانون ساخت ماسک بیرونی از تعریف پروتکل می‌آید. `--baseline-paper-replay` اجرای مستقل بازتولید با Validation و شبکهٔ جریمهٔ پروتکل مقاله را فراهم می‌کند.

تقسیم نقش‌ها امکان بازاستفاده از یک برچسب برای انتخاب و پذیرش را محدود می‌کند. باریک شدن فاصلهٔ دو مدل هنوز می‌تواند از نوسان split و بودجهٔ انتخاب اثر بگیرد. در گزارش مقاله، Base و Shared، Primary و Refit و هر پروتکل را با نتایج ازپیش‌تعریف‌شدهٔ خود گزارش کنید. تفکیک انتخاب از ارزیابی برای پرهیز از بایاس انتخاب ضروری است. [Cawley و Talbot، JMLR](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html)

## اجرای آزمایشی قفل‌شده

یک split با `seed=4519`، مقداردهی اولیهٔ `11` و پروتکل AEMC اجرا شد. هر دو رقیب روی همان زوج‌ها و با checkpoint انتخاب‌شده در نقش انتخاب ارزیابی شدند. این اجرا از تنظیمات مشخص CPU و سقف‌های محدود استفاده کرد. خروجی تک‌split برای سنجش فاصله و بررسی کد مناسب است. عدد مقاله میانگین splitهای مستقل خودش است.

| ML‑100K | فاز | RMSE پایه | RMSE اصلاح مشترک | MAE پایه | MAE اصلاح مشترک |
|---|---|---:|---:|---:|---:|
| Method7 | Primary | **0.87097** | **0.87097** | **0.68129** | **0.68129** |
| AEMC‑NE | Primary | 0.88314 | 0.87540 | 0.70012 | 0.69238 |
| AutoRec | Primary | 0.88257 | 0.87522 | 0.69956 | 0.69288 |
| Method7 | Refit | **0.86932** | **0.86932** | **0.67987** | **0.67987** |
| AEMC‑NE | Refit | 0.88132 | 0.88132 | 0.69866 | 0.69866 |
| AutoRec | Refit | 0.88104 | 0.88104 | 0.69829 | 0.69829 |

در ML‑100K، گیت اصلاح Shared را برای Method7 رد کرد. در Primary اصلاح هر دو رقیب پذیرفته شد و فاصلهٔ RMSE کم شد. فاصلهٔ مشترک Method7 با AEMC‑NE در Primary برابر `−0.00443` است و بازهٔ توصیفی ۹۵٪ بوت‌استرپ کاربران در همان split از `−0.00939` تا `+0.00052` امتداد دارد. این بازه به پیش‌بینی‌کننده‌های ثابت مشروط است. سقف‌های Primary برای Method7، AEMC‑NE و AutoRec به‌ترتیب ۷۰، ۴۸۰ و ۳۰۰ بود و epochهای منتخب ۷۰، ۴۴۰ و ۳۰۰ بودند.

| ML‑1M | فاز | RMSE پایه | RMSE اصلاح مشترک | MAE پایه | MAE اصلاح مشترک |
|---|---|---:|---:|---:|---:|
| Method7 | Primary | **0.82339** | 0.82214 | **0.64018** | 0.64394 |
| AEMC‑NE | Primary | 0.82926 | **0.81910** | 0.65147 | **0.64228** |
| AutoRec | Primary | 0.83234 | 0.82107 | 0.65347 | 0.64376 |
| Method7 | Refit | **0.82088** | **0.82088** | **0.63807** | **0.63807** |
| AEMC‑NE | Refit | 0.82679 | 0.82317 | 0.64930 | 0.64301 |
| AutoRec | Refit | 0.83080 | 0.82577 | 0.65283 | 0.64574 |

در Primaryِ ML‑1M، Method7 در Base از دو رقیب جلو بود. Shared خطای AEMC‑NE را `0.01016` و خطای Method7 را `0.00126` پایین آورد. بنابراین بعد از اصلاح مشترک، Method7 از AEMC‑NE حدود `0.00304` و از AutoRec حدود `0.00107` عقب ماند. بازهٔ توصیفی ۹۵٪ فاصلهٔ مشترک با AEMC‑NE از `+0.00211` تا `+0.00390` است. سقف‌های Primary برای Method7، AEMC‑NE و AutoRec به‌ترتیب ۵۵، ۶۰۰ و ۲۲۰ و epochهای منتخب ۵۵، ۶۰۰ و ۱۴۰ بودند. AEMC‑NE هنگام رسیدن به سقف همچنان در Validation در حال بهبود بود.

در Refitِ ML‑1M، Shared برای Method7 هویت را برگزید. Method7 در RMSE و MAE از هر دو رقیبِ Refit جلو افتاد. فاصلهٔ RMSE مشترک با AEMC‑NE از `+0.00304` در Primary به `−0.00229` در Refit رسید. بازهٔ توصیفی ۹۵٪ این فاصله در Refit از `−0.00358` تا `−0.00103` است. TEST همان ۱۰۰٬۰۲۰ زوج بود. برازش و پذیرش Shared در Refit هرکدام روی ۹۰۰ زوج انجام شد. بهترین RMSE کل این اجرای ML‑1M همان `0.81910` متعلق به Primaryِ AEMC‑NE با اصلاح مشترک بود. [جدول اعداد با دقت کامل و هش TEST](v109_pilot_4519.csv)

مرجع AEMC‑NE به‌ترتیب `0.8767 ± 0.0089` و `0.8248 ± 0.0024` است. اجرای AutoRec در همان مقاله `0.8818` و `0.8291` گزارش شده است. مقالهٔ AutoRec برای ML‑1M مقادیر `0.831` و `0.827` را تحت طراحی دیگری گزارش می‌کند. مقایسهٔ مقاله و اجرای محلی را به‌عنوان فاصلهٔ عددی بیاورید و رتبهٔ مدل‌ها را روی TESTهای جفت‌شده گزارش کنید. [AEMC‑NE، جدول ۲](https://proceedings.iclr.cc/paper_files/paper/2024/file/6cd3ac24cdb789beeaa9f7145670fcae-Paper-Conference.pdf) · [AutoRec، جدول ۱](https://users.cecs.anu.edu.au/~u5098633/papers/www15.pdf)

## اجرای مقاله و بازتولید رقبا

از شاخهٔ `10.0.9` اجرا کنید. در نمونهٔ Bash، ابتدا فهرست seedها و بودجه را نهایی کنید. `--stage plan` همان طرح را بدون آموزش چاپ می‌کند. یک مسیر خروجی جدا برای هر پروتکل و برای اجرای کوتاه و Paper در نظر بگیرید. با `--search-all-splits`، انتخاب نامزد فقط روی Validation هر split انجام می‌شود.

```bash
SEEDS=$(seq -s, 6301 6320)
METHODS=Method1,Method2,Method3,Method4,Method5,Method6,Method7,Method8,AEMC-NE,AutoRec
for PROTOCOL in aemc-paper common; do
  python paper_v10.py --stage develop --profile paper --protocol "$PROTOCOL" \
    --datasets ml-100k,ml-1m --methods "$METHODS" --split-seeds "$SEEDS" --model-seeds 11 \
    --search-all-splits --paired-response --include-refit --data-root ./datasets \
    --device cuda --output "./results_v109/$PROTOCOL"
done

python paper_v10.py --stage ablation --output ./results_v109/aemc-paper
python paper_v10.py --stage lossweights --output ./results_v109/aemc-paper
python paper_v10.py --stage response-report --output ./results_v109/aemc-paper
python paper_v10.py --stage audit --output ./results_v109/aemc-paper
```

برای سه پروتکل دیگر، مقدار `PROTOCOL` و مسیر خروجی را تغییر دهید. برای پروتکل AutoRec تعداد split را طبق طرح همان تحلیل پیش از اجرا تعیین کنید. گردش کار `develop` مرحله‌های `scan`، `test`، `refit` و گزارش جفت‌شده را به هم وصل می‌کند. برای توقف و ادامه، همان مسیر خروجی را دوباره بدهید. اجرای اولیه روی `--profile light` و `--stage smoke` ابزار بررسی مسیر است و شکل‌های آن برای انتشار علامت‌گذاری می‌شوند. بودجه و تنظیمات مؤثر هر run در `RUN_SETTINGS_*.json` و `V10_RECIPE.json` ذخیره می‌شوند.

بازتولید وفادار به مقاله را با همان دادهٔ خام در مطالعه‌ای جدا ثبت کنید. شاخه شبکهٔ کامل ضرایب منتشرشده، اندازهٔ لایه‌ها و تعریف تابع هدف را دارد. مقداردهی اولیه، نرخ یادگیری و توقف این پیاده‌سازی در خروجی ثبت می‌شوند. برای ML‑1M، پیکربندی Paper سقف AEMC‑NE را ۱۴۰۰ epoch می‌گذارد. برای سنجش بازتولید از همین بودجه استفاده کنید و `baseline_fidelity.csv`، تاریخچهٔ آموزش و فاصله با عدد مقاله را همراه نتیجه بررسی کنید.

```bash
python paper_v10.py --stage develop --profile paper --protocol aemc-paper --baseline-paper-replay \
  --methods AEMC-NE,AutoRec --datasets ml-100k,ml-1m --split-seeds "$SEEDS" --model-seeds 11 \
  --data-root ./datasets --device cuda --output ./results_v109/reproduce_aemc

python paper_v10.py --stage develop --profile paper --protocol autorec-paper --baseline-paper-replay \
  --methods AutoRec --datasets ml-1m --split-seeds 6341,6342,6343,6344,6345 --model-seeds 11 \
  --data-root ./datasets --device cuda --output ./results_v109/reproduce_autorec
```

## جدول‌ها، شکل‌ها و بستهٔ سبک

| محتوای ممیزی | مسیر داخل پوشهٔ دیتاست |
|---|---|
| Base، Native و Shared با RMSE، MAE، اختلاف زوج‌ها و فاصله با مقاله | `paired_response/{primary,refit}/research_tables.xlsx` و `tables/` |
| نمودار رتبه، فاصلهٔ جفت‌شده، سود اصلاح و عملکرد به تفکیک سابقه | `paired_response/{primary,refit}/figures/` در PNG و PDF |
| ضرایبِ ریدج TRAIN، Native و Shared، جریمه، وضعیت اعمال یا رد | `ridge_coefficients.csv`، `ridge_fit_summary.csv`، `validation_ridge_paths.csv` و `fits/FROZEN_RESPONSE_FIT_*.json` |
| نقش‌ها، چکیدهٔ داده، روش حل کرنل، تعداد هدف و برچسب هر fold | `validation_role_coverage.csv`، `train_feature_folds.csv`، `kernel_training_folds.csv` |
| مسیر epoch و مراحل کمکی، تنظیمات منتخب و بودجه | `epoch_history.csv`، `auxiliary_phase_history.csv`، `phase_and_execution_diagnostics.csv` و `RUN_SETTINGS_*.json` |
| شکل زیان آموزش، Validation و checkpoint منتخب | `training_objective_facets`، `training_validation_facets` و `training_generalization_facets` در `figures/` |
| شکل مسیر جریمه، ضرایب، وضعیت برازش و پذیرش روی hold | `ridge_penalty_path`، `ridge_coefficients`، `ridge_fit_decisions`، `validation_hold_checks` و `train_anchor_fit` در `figures/` |
| نامزدهای جست‌وجو، نتایج Validation و جزئیات برازش هر نامزد | `search/validation_ranked_configs.csv` و `search/publication/{tables,figures}/candidate_fits/` |
| تاریخچهٔ ارزیابی عادی و Refit، ابلیشن و تنظیم وزن زیان | `publication/`، `refit/publication/`، `ablations/` و `lossweights/` |

جدول ممیزی هسته برای هر fold مقدار λ، تعداد هدف‌های حل مستقیم و تقریبی و چکیدهٔ TRAIN را ذخیره می‌کند. وزن دقیق Ridgeِ نقطهٔ شروع و اصلاح‌ها در CSV است. ضرایب بزرگِ کرنلِ تک‌هدف از داده، تنظیمات و seed ثابت قابل بازسازی‌اند. شکل‌ها فقط وقتی تولید می‌شوند که دادهٔ مرحله موجود باشد. برای نمونه اگر نامزد کرنلی در یک split انتخاب نشود، گزارش همهٔ نامزدها همچنان ردیف آن را دارد.

وقتی نقش برازش کم‌نمونه باشد، اصلاح Shared با وضعیت `SMALL_VALIDATION` به Base برمی‌گردد و شمار نمونه و حد لازم ثبت می‌شوند. در بررسی کوتاه MNAR روی ML‑100K، `response_fit` برای Primary و Refit به‌ترتیب ۲۰۰ و ۹۰ زوج داشت. شکل تصمیم‌ها این بازگشت را نمایش می‌دهد.

```bash
python collect_v10_outputs.py --v1009 ./results_v109/aemc-paper \
  --v1009 ./results_v109/common --output ./feedback_v109
```

`COLLECTION_MANIFEST.json` حجم و فایل‌های کپی‌شده را نشان می‌دهد. برای بستهٔ کوچک‌تر `--tables-only` را اضافه کنید. برای بازحساب مستقلِ Shared، آرشیوهای TRAIN، Validation انتخاب، `response_fit`، `response_hold`، Base/Native TEST و `V8_PROTOCOL_<seed>.json` هر روش و فاز را از پوشهٔ اجرای اصلی حفظ کنید.

[گردش کار ژوپیتر](../notebooks/V10_Workflow_FA.ipynb) · [نسخهٔ ۱۰.۰.۸](RELEASE_10_0_8_FA.md)
