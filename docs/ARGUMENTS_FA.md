# مرجع کامل آرگومان‌ها، مرحله‌ها و تنظیمات عددی (نسخهٔ ۱۰)

همهٔ اعداد این سند از خود کد و `configs/` گرفته شده‌اند. اگر چیزی را تغییر دهید، جدول واقعی همان اجرا در `<output>/<dataset>/RUN_SETTINGS_<stage>.md` نوشته و در ابتدای اجرا چاپ می‌شود؛ مرجع نهایی همان فایل است.

## ۱. آرگومان‌های `paper_v10.py`

در مطالعهٔ تازه، خط فرمان بر بودجهٔ پروتکل، دیتاست و پروفایل اولویت دارد. در ادامه، بودجهٔ مؤثر از recipe خوانده می‌شود.
اولین اجرا در هر `--output` فایل `V10_RECIPE.json` را می‌سازد؛ اجراهای بعدی همان تنظیمات را بازمی‌خوانند و تغییر علمی را رد می‌کنند (برای تنظیم جدید، `--output` جدید بدهید).

| آرگومان | پیش‌فرض | معنی |
|---|---|---|
| `--stage` | `plan` | مرحله؛ جدول بخش ۳ |
| `--output` | (اجباری) | پوشهٔ مطالعه |
| `--profile` | `light` | `light` = آزمون موفقیت، `paper` = اجرای مقاله |
| `--protocol` | `common` | `common` = تقسیم 80/10/10 به‌ازای هر کاربر (جدول اصلی)؛ `aemc-paper` = تصادفی سراسری 85.5/4.5/10؛ `autorec-paper` = تصادفی سراسری 81/9/10؛ `aemc-mcar` = آزمایش پیوست F مقالهٔ AEMC-NE: هر امتیاز با احتمال 0.10 گم و TEST می‌شود؛ `aemc-mnar` = همان آزمایش با `p(r)=sigmoid(r)−0.15` (امتیاز بالاتر بیشتر گم می‌شود؛ فقط MovieLens). در هر دو، ۵٪ امتیازهای دیده‌شده VALIDATION است |
| `--datasets` | `ml-100k` | فهرست با ویرگول یا `all` (synthetic، ml-100k، ml-1m، ml-10m، jester، bookcrossing) |
| `--data-root` | `./datasets` | محل دیتاست‌ها |
| `--device` | `auto` | `cuda`، `cuda:0`، `cpu` |
| `--split-seeds` | از پروفایل | seedهای تقسیم بیرونی؛ TEST روی همهٔ آن‌ها اجرا می‌شود |
| `--model-seeds` | از پروفایل | seed مقداردهی اولیهٔ مدل در هر split (فقط مرحلهٔ test؛ جست‌وجو فقط seed اول را می‌گیرد) |
| `--k` | از پروفایل (20) | بُعد نهان مدل‌های فاکتورگیری در scan/test |
| `--methods` | همه (۱۵ روش) | زیرمجموعه، مثل `Method7,AutoRec,AEMC-NE` |
| `--search-jobs-per-method` | از پروفایل | تعداد پیکربندی آزموده‌شده برای هر روش روی VALIDATION |
| `--max-epochs` | از پروفایل | سقف epoch روش‌های ۱ تا ۸ (رقبا سقف خودشان را دارند) |
| `--steps-per-epoch` | از پروفایل | تعداد گام بهینه‌ساز در هر epoch روش‌های ۱ تا ۷ (هر گام: ۲۰٪ امتیازهای TRAIN هدف، بقیه زمینه) |
| `--baseline-max-epochs` | ندارد | سقف اختیاری برای MF/BiasMF/MBMF/AutoRec/AEMC-NE. **پیش‌فرض خاموش است**؛ در نسخهٔ ۸ این سقف 200 بود و رقبا را نیمه‌کاره متوقف می‌کرد |
| `--kstudy-k` | از پروفایل | مقادیر K در مطالعهٔ حساسیت K |
| `--keep-rates` | از پروفایل | نسبت نگه‌داشتن TRAIN در مطالعهٔ sparsity |
| `--loss-grid` | از پروفایل | مقادیر β در مطالعهٔ وزن لاس (α=1−β) |
| `--loss-refine-step` | از پروفایل | گام پالایش اطراف بهترین β (صفر = خاموش) |
| `--loss-methods` | همه | زیرمجموعهٔ Method1..7 برای lossweights |
| `--ablation-set` | `core` | `core` = یک حذف برای هر سازوکار + کنترل‌ها (۶ برای هر روش)؛ `full` = همهٔ Ablationهای نسخهٔ ۸ |
| `--optimize-level` | light در پروفایل light، full در paper | اندازهٔ شبکهٔ مرحلهٔ `optimize` (بخش ۹) |
| `--optimized-configs` | ندارد | فایل `OPTIMIZED_CONFIGS.json` یک اجرای optimize؛ تنظیمات بهینه به‌عنوان نامزد `optimized__MethodX` وارد scan می‌شوند و فقط اگر VALIDATION انتخابشان کند به TEST می‌روند |
| `--include-refit` | خاموش | در `all` و `develop`، بعد از `test` مرحلهٔ `refit` هم اجرا شود |
| `--refit-monitor-fraction` | 0.45 برای ML‑100K، 0.10 برای سایر داده‌ها | سهم VALIDATION برای پایش و کالیبراسیون Refit، با حداقل ۳۰ امتیاز در صورت وجود |
| `--search-all-splits` | خاموش | انتخاب سخت‌گیرانه: جست‌وجو روی همهٔ splitها و انتخاب جدا برای هر split (کندتر؛ مثل نسخهٔ ۸) |
| `--blend-methods` | ندارد | کنترل اختیاری ترکیب دو مدل، مثل `AutoRec,Method7`؛ وزن فقط با VALIDATION و جدا گزارش می‌شود |
| `--threads` | 4 | رشته‌های CPU |
| `--storage` | `auto` | جای نگه‌داری داده: `resident`/`host`/`ssd` |
| `--host-budget-mb`، `--ssd-budget-gb`، `--cache-dir` | 512، 64، `./v10_cache` | بودجهٔ حافظه و دیسک |
| `--deterministic` | خاموش | الگوریتم‌های قطعی CUDA (کندتر) |
| `--no-plots` / `--plots` | نمودار روشن | خاموش/روشن کردن نمودارها؛ `report --plots` بعداً می‌سازد |
| `--epoch-train-rmse` / `--no-epoch-train-rmse` | `test` و `refit` | RMSE روی TRAIN را هم در هر تیک ارزیابی ثبت می‌کند |
| `--include-temporal` | خاموش | در `all`، تقسیم زمانی MovieLens هم اجرا شود |
| `--dry-run` | — | فقط فرمان‌ها را چاپ کن |
| `--resume` | — | پذیرفته می‌شود؛ ادامه همیشه امن است |

## ۲. پروفایل‌ها (فایل `configs/budgets.json`)

در `paper` با `aemc-paper`، برای هر دو دیتاست ML‑100K و ML‑1M، TEST و Refit روی ۲۰ split و seed مدل ۱۱ تعریف می‌شوند. در `light` برای ML‑1M، Kهای مطالعهٔ حساسیت ۱۰ و ۲۰ هستند.

| کلید | light | paper (پیش‌فرض) | paper: ml-100k | paper: ml-10m | paper: bookcrossing | paper: jester |
|---|---|---|---|---|---|---|
| split_seeds | 2026 | 4101..4105 (۵) | 4101..4110 (۱۰) | 4101..4103 (۳) | 4101..4103 (۳) | 4101..4103 (۳) |
| model_seeds | 1 | 11,22 | 11,22,33 | 11 | 11 | 11 |
| k | 20 | 20 | 20 | 20 | 20 | 20 |
| search_jobs_per_method | 6 | 10 | 10 | 5 | 6 | 10 |
| max_epochs (روش ۱–۸) | 150 | 250 | 250 | 150 | 200 | 250 |
| steps_per_epoch | 2 | 3 | 3 | 2 | 3 | 3 |
| kstudy_k | 10,50 | 10,20,50 | 10,20,50 | 10,50 | 10,50 | 10,20,50 |
| keep_rates | 0.5 | 0.3,0.5,0.7 | همان | 0.5 | 0.5 | همان |
| loss_grid (β) | 0,.25,.5,.75,1 | 0,.1,…,.9,1 (۱۱ مقدار) | همان | 0,.25,.5,.75,1 | 0,.2,…,1 | همان |
| loss_refine_step | 0 | 0.05 | 0.05 | 0 | 0 | 0.05 |
| ablation_set | core | core | core | core | core | core |
| search_split_count | 1 | 1 | 1 | 1 | 1 | 1 |

تخمین زمان (RTX 5090، از زمان‌های واقعی اجرای نسخهٔ ۸ شما؛ `python estimate_v10.py --profile paper --dataset ml-1m`): light/ML-1M ≈ ۴٫۶ ساعت، paper/ML-1M ≈ ۱۸٫۵ ساعت، paper/ML-100K ≈ ۱۲ ساعت، paper/BookCrossing ≈ ۱۶ ساعت. این‌ها برنامه‌ریزی‌اند نه اندازه‌گیری؛ پس از اجرای light با `--calibration <light>/<dataset>/final_locked_test_all.csv` دقیق‌ترش کنید.

## ۳. مرحله‌ها؛ هر کدام روی چه داده‌ای و با کدام seed

| `--stage` | split / seed | TRAIN | VALIDATION | TEST | کار |
|---|---|---|---|---|---|
| `plan` | — | — | — | — | چاپ تنظیمات و شمار آموزش‌ها؛ بدون آموزش |
| `smoke` | split اول، seed اول، ۳ epoch | ✔ | ✔ | ✔ | فقط آزمون نصب (خروجی مقاله نیست؛ `--output` جدا) |
| `scan` | split اول، seed اول | آموزش | انتخاب برنده (۶۰٪ VAL در common) | ✘ | جست‌وجوی تنظیمات |
| `test` | همهٔ splitها × همهٔ seedها | آموزش دوباره با تنظیمات منجمد | انتخاب epoch | یک بار ارزیابی | جدول اصلی |
| `develop` | = `scan` + `test` (+ `refit` با `--include-refit`) | | | | |
| `refit` | همهٔ splitها × همهٔ seedها | TRAIN + ۹۰٪ VALIDATION | ۱۰٪ VALIDATION فقط برای مقایسهٔ epoch اول با آخر | یک بار | پیکربندی منجمد؛ تعداد epoch = best_epoch همان split/seed در `test`؛ جدول جدا |
| `lossweights` | split اول، seed اول | ✔ | انتخاب α/β | فقط برای «وزن اصلی» و «وزن بهینه» | بخش ۵ |
| `ablation` | split اول، seed اول | ✔ | انتخاب epoch | توصیفی | حذف سازوکارها از برندهٔ منجمد |
| `kstudy` | split اول، seed اول | ✔ | انتخاب epoch | توصیفی | K ثابت؛ برای انتخاب K استفاده نمی‌شود |
| `sparsity` | split اول، seed اول | بخشی از TRAIN (هر کاربر/آیتم حداقل یک امتیاز) | ثابت | ثابت | حساسیت به کم‌شدن داده؛ ستون `train_keep_realized` نسبت واقعی را نشان می‌دهد |
| `calibration` | split اول | ✔ | انتخاب با NLL | جدا گزارش | فقط Method7 |
| `density` | synthetic | | | | حساسیت به چگالی داده‌ساختگی |
| `report` / `audit` / `status` | — | | | | بدون آموزش |
| اختیاری: `lossstudy` | split اول | ✔ | ✔ | ✘ | حساسیت تک‌عاملی همهٔ ضرایب (پرهزینه) |
| اختیاری: `ablation-fixed`، `convergence`، `temporal`، `curves` | | | | | مثل نسخهٔ ۸ |

نقش‌های VALIDATION در پروتکل `common`: VALIDATION به سه بخش ثابت تقسیم می‌شود: ۶۰٪ «انتخاب» (برای انتخاب پیکربندی و epoch همهٔ مدل‌ها)، ۲۰٪ «برازش احتمال» و ۲۰٪ «نگه‌داشت احتمال» (فقط برای کالیبراسیون Method7). در `aemc-paper` و `autorec-paper` کل VALIDATION انتخاب است.

## ۴. تنظیمات عددی هر مدل (پیش از تغییر توسط جست‌وجو؛ paper، ML-1M)

**رقبا**

| مدل | تنظیمات |
|---|---|
| MF | پیش‌بینی = μ (میانگین TRAIN، ثابت) + p_u·q_i؛ Adam، lr=0.01، weight_decay=1e-4، batch=262144، max_epochs=1000، ارزیابی هر 5 epoch، patience=10 تیک |
| BiasMF | μ + b_u + b_i + p_u·q_i؛ همان بهینه‌ساز و بودجه |
| MBMF-F/C/N | فاکتورهای کروی با اندازهٔ ثابت (F) یا تاریخی Eq.42 با ρ=0.05 (C، N)؛ بهینه‌ساز گام‌تطبیقی مقاله (lr اولیه 0.1، ×1.1 در پذیرش، ×0.5 در رد)؛ max_epochs=5000؛ ارزیابی هر 5؛ patience=16؛ سه مقداردهی اولیهٔ زاویه در جست‌وجو |
| AutoRec | I-AutoRec؛ hidden=500 با sigmoid، خروجی خطی؛ λ=100؛ Rprop با lr=0.01؛ full-batch؛ max_epochs=1000؛ ارزیابی هر 5؛ patience=20؛ جفت‌های کاربر/آیتم دیده‌نشده → 3 |
| AEMC-NE | شبکهٔ اصلی item-based با hidden=900 (ML-1M؛ 500 برای ML-100K و سایر، 1000 برای ML-10M) sigmoid؛ شبکهٔ element-wise با 200 نورون ReLU؛ λ_W=λ_Θ=100؛ Adam full-batch، lr=0.001 و lr شبکهٔ element-wise = 0.1×؛ شروع از h(z)=z؛ max_epochs=1000؛ ارزیابی هر 5؛ patience=20 |

**روش‌های پیشنهادی** (هر epoch = `steps_per_epoch` گام؛ ارزیابی VALIDATION هر 5 epoch؛ بهترین نقطه با VALIDATION انتخاب می‌شود)

| تنظیم | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---|---|---|---|---|---|---|
| K (latent_dim) | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| hidden_dim | 256 | 256 | 32 | 32 | 256 | 256 | 256 |
| max_epochs × steps | 250×3 | 250×3 | 250×3 | 250×3 | 250×3 | 250×3 | 250×3 |
| val_patience (تیک) | 16 | 16 | 16 | 16 | 16 | 16 | 8 |
| batch_size | 4096 | 4096 | 4096 | 4096 | 4096 | 4096 | 4096 |
| lr / direction_lr / bias_lr | 0.001 / 0.002 / 0.003 | همان | همان | همان | همان | همان | همان |
| grad_clip | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| α = prediction_weight | 1 | 1 | 1 | 1 | 1 | 1 | — |
| β = mechanism_auxiliary_weight | 0.25 | 0.25 | 1.0 | 1.0 | 1.0 | 0.25 | — |
| β در M7 = ensemble_mean_weight | — | — | — | — | — | — | 0.5 |
| reconstruction_weight | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| collaborative_l2 | 100 | 100 | 0 | 0 | 0 | 100 | 100 |
| readout_mode | residual | residual | geometric | geometric | geometric | residual | residual |

Method8 (همان Method10 اصلی، بدون تغییر): K=32، hidden=128، decoder=128، Adam lr=0.001، max_epochs=250، ارزیابی هر epoch، patience=20.

در light: max_epochs×steps = 150×2 و بقیه همان است.

## ۵. مطالعهٔ وزن لاس (α/β)

- Methods 1–6: `L = α·L_pred + β·L_aux + priors` که L_aux همان بازسازی Autoencoder/decoder و ترم سازوکار است.
- Method 7: `L = (1−β)·L_member + β·L_ensemble`؛ وزن اولیهٔ آن دقیقاً 0.5/0.5 است.
- شبکه: β ∈ {0, 0.1, …, 0.9, 1} و α=1−β؛ سپس β*±0.05. مقدار β=1 (α=0) فقط Ablation است و برنده نمی‌شود.
- انتخاب با میانگین VALIDATION RMSE؛ سپس «وزن اصلی» و «وزن بهینه» یک بار روی TEST.
- چون Adam به مقیاس کلی لاس حساس نیست، فقط نسبت β/α مهم است؛ وزن اصلی نرمال‌شده هم گزارش می‌شود (مثلاً (1, 0.25) ≡ 0.8/0.2).
- خروجی‌ها: `LOSS_WEIGHT_SUMMARY.csv` (جدول Model / Original / Optimized / RMSE / MAE / Improvement)، `loss_weight_validation.csv`، `loss_weight_epoch_components.csv` (L_pred، L_aux، و نُرم گرادیان هر مؤلفه روی encoder مشترک در هر epoch)، نمودارهای `loss_weight_validation_vs_alpha`، `loss_components_<method>`، `gradient_norms_<method>`.

## ۶. فضای جست‌وجوی هر روش (scan)

| روش | چه چیزی آزموده می‌شود (به ترتیب اولویت؛ با سقف `search_jobs_per_method`) |
|---|---|
| Method1..7 | پیش‌فرض؛ تنظیم برندهٔ V7 (فقط اگر روی پیاده‌سازی فعلی اجرا شده)؛ ضریب سازوکار کم/زیاد؛ کنترل readout ثابت؛ modern؛ تنظیم معتبرشدهٔ V6؛ history gated/mixed/raw؛ ۴ قرعهٔ مشترک ضرایب لاس؛ hidden کوچک/بزرگ؛ lr نصف |
| Method7 (اضافه) | نسخهٔ نام‌دار **Method7 (+AR context)** با اولویت بالا (`autorec_context=True`؛ hidden=500، λ=100، ۶۰ epoch Rprop برای AutoRecهای کمکی) |
| Method8 | lr ∈ {0.0003، 0.003}، hidden ∈ {64، 256} |
| MF، BiasMF | (lr, wd) ∈ {(0.003,1e-4)، (0.01,1e-4)، (0.003,1e-3)، (0.01,1e-3)، (0.001,1e-3)، (0.003,1e-2)} |
| MBMF-F/C/N | بهینه‌ساز مقاله + Adam با lr ∈ {0.003، 0.01، 0.001}؛ هر کدام با ۳ مقداردهی اولیهٔ زاویه |
| AutoRec | λ ∈ {100 (پیش‌فرض)، 300، 30، 1000، 10}، Rprop lr ∈ {0.01، 0.003}، Adam 0.001 |
| AEMC-NE | (λ_W, λ_Θ) از شبکهٔ مقاله: (100,100)، (200,200)، (50,50)، (500,500)، (100,10)، (10,10)، (200,50)، (100,500)، (500,100)، (1,1)؛ و lr ∈ {0.0003، 0.001} با ضریب lr شبکهٔ element-wise ∈ {0.1، 0.3، 1} |

## ۷. آرگومان‌های سطح پایین (`run_v10.py`، معمولاً لازم نیست)

`paper_v10.py` همهٔ این‌ها را خودش می‌سازد و فرمان کامل را پیش از اجرا چاپ می‌کند: `--v8-config` (فایل `configs/<profile>/<dataset>.json`)، `--v8-protocol`، `--v8-search-jobs-per-method`، `--v8-max-epochs`، `--v8-steps-per-epoch`، `--v8-baseline-max-epochs`، `--v8-ablation-set`، `--v8-device`، `--v8-storage`، `--v8-threads`، `--v8-retain-candidates metrics` (فقط معیارها و برنده‌ها نگه داشته می‌شوند)، `--analysis-source winners`، `--scan-mode hybrid`، `--split-seeds`، `--model-seeds`، `--k`، `--scan-only`، `--resume`. پیشوند `--v8-` فقط نام قدیمی پارامترهای موتور است.

## ۹. مرحلهٔ `optimize` (بهینه‌سازی کنترل‌شدهٔ Method1 تا Method7)

روی split غربالگری و فقط با VALIDATION؛ برای هر روش از برندهٔ scan شروع می‌کند:

| فاز | چه می‌کند | مقادیر (full؛ light کوچک‌تر) |
|---|---|---|
| A | جست‌وجوی تک‌عاملی | عرض encoder (`hidden_dim`): 64، 128، 256، 512 · گلوگاه K: 10، 32، 50 · عمق encoder (`history_depth`): 2 · فعال‌ساز: relu، sigmoid، tanh · LayerNorm روشن/خاموش · سیگنال تاریخچه (استخراج ویژگی): residual، gated، raw · fusion/readout: geometric، coupled، residual · `collaborative_l2`: 0، 10، 100، 1000 · dropout (فقط M7): 0، 0.15، 0.3، 0.45 · lr ×0.5 و ×2 |
| B | ترکیب حریصانه | عامل‌هایی که VAL را ≥ 0.0005 بهتر کردند، به ترتیب بیشترین بهبود، یکی‌یکی اضافه و فقط در صورت بهبود دوباره نگه داشته می‌شوند |
| C | وزن لاس روی نتیجهٔ B | تحلیل مقیاس L_pred و L_aux و نُرم گرادیان هرکدام روی encoder مشترک (با وزن اصلی)؛ شبکهٔ ثابت β∈{0,…,0.9} با α=1−β؛ روش‌های تطبیقی: uncertainty (Kendall 2018)، GradNorm (نسبت هدف 0.1، 0.25، 1)، DWA (Liu 2019). برای M7: وزن ensemble 0…1 |
| D | TEST اختیاری در `run_v10.py optimize` | اصلی / +معماری / +معماری+لاس |

خروجی‌ها در `optimize/`: `OPTIMIZATION_SUMMARY.csv` (جدول قبل/بعد: RMSE، MAE، تعداد پارامتر)، `ARCHITECTURE_FACTOR_EFFECTS.csv`، `LOSS_SCALE_ANALYSIS.csv`، `OPTIMIZE_TRIALS.csv` (همهٔ آزمایش‌ها)، `OPTIMIZED_CONFIGS.json` و نمودارهای `architecture_effects_*`، `loss_weighting_*`، `loss_scale_*`.

گزینه‌های جدید مدل همه پیش‌فرض بی‌اثرند: `history_depth=1` دقیقاً encoder نسخهٔ ۸ است (لایه‌های اضافه residual با مقدار اولیهٔ صفر)، `loss_weighting=fixed` همان لاس نسخهٔ ۸. ایدهٔ هیچ روشی حذف نمی‌شود؛ فقط تنظیماتی که خود روش دارد تغییر می‌کند.

## ۸. اجرای ناقص `test_v8_incomplete_ml1100k` شما دقیقاً چه بود

فرمان: `paper_v8.py --stage all --profile paper --datasets ml-100k --host-budget-mb 512 --ssd-budget-gb 16` (خط `--include-temporal` جدا افتاده بود و اعمال نشد؛ خطای `NameError: include` در انتهای نوت‌بوک از همین است).

نسخهٔ ۸ این را به این فرمان تبدیل کرد: `run_v8.py scan … --split-seeds 4101..4120 (۲۰ split) --model-seeds 11,22,33 (۳ seed) --k 10,20,50 (۳ مقدار) --v8-config examples/v8/paper/ml-100k.json --scan-only`. در آن پروفایل:

- protocol = `aemc-paper` (تقسیم سراسری 85.5/4.5/10)، search_profile = `comprehensive`، search_jobs_per_method = 12، `mf_max_epochs`=1000، `mbmf_max_epochs`=5000، روش‌ها 300 epoch × 5 گام (M3 و M4: 450 × 5)، AEMC-NE با 500 نورون و warm-start 100 epoch؛
- جست‌وجو = **153 job** و هر job برای هر split × seed × K تکرار می‌شد: اولین job (BiasMF) به‌تنهایی **180 آموزش** داشت (20×3×3). کل جست‌وجو چند ده هزار آموزش بود؛ آن ۱۳۸۰ ثانیه فقط بخش کوچکی از job اول بود.

در نسخهٔ ۱۰، همین سطح «paper» برای ML-100K با ۱۰ split × ۳ seed فقط در مرحلهٔ test و جست‌وجو روی یک split و یک seed انجام می‌شود.
