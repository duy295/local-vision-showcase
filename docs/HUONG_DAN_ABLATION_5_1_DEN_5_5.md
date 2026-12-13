# Hướng dẫn chạy ablation 5.1–5.5 bằng code hiện có

Ngày đối chiếu code: **2026-11-25**.

Tài liệu này chia riêng từng mục: cần chạy gì, lệnh chạy, kết quả cần lấy và giới hạn hiện tại. Các lệnh là hướng dẫn cho thí nghiệm; việc tạo tài liệu **không có nghĩa đã chạy benchmark đầy đủ**.

## Đọc trước khi chạy

- Các lệnh dùng source ở **repo gốc**: `train/`, `Model/`, `Modul/`. Không trộn với bản sao trong `fcet_fscil_revised/code/`.
- **KAN dùng weight có sẵn. Module KAN vs MLP chỉ train MLP.** Không chạy `Model/Kan-model.py train` chỉ để thực hiện phép so sánh này.
- Fuzzy/CLIP được giữ cố định khi train MLP. Các biến thể **loss** cần train scorer riêng.
- Chỉ chạy một công việc GPU mỗi lần.
- Giữ nguyên split, class order, ảnh support, seed và query test trong mỗi cặp đối chứng.
- Không lấy query test để chọn EC, train MLP, chọn threshold hoặc chọn tham số.
- Thư mục base EC phải chỉ chứa các lớp base cần dùng. Tránh ghép novel EC vào một thư mục vốn đã chứa các lớp novel đó.
- Dùng thư mục output mới cho mỗi cấu hình/seed. Không dùng thư mục có EC của session tương lai để khởi đầu một lượt mới.
- Nếu checkpoint KAN cũ không có lịch sử pipeline/split, chương trình chỉ ghi nhận các đầu vào hiện được khai báo; không thể tự xác nhận lịch sử train KAN.

### Bản đồ công việc

| Mục | Cần chạy | Có train mới? | Hỗ trợ hiện tại |
|---|---|---|---|
| 5.1 Memory và transfer | `Ec_generate.py` → `Ec_synthesizer.py` → `predict_all.py` | Không, dùng scorer sẵn | Chạy được với fuzzy matching |
| 5.2 Fuzzy scorer | Pipeline fuzzy và hai script `Modul/Cosine/` | Không train mạng cosine | Chạy được; giữ điều kiện đối chứng |
| 5.2 Loss | `train/main.py` cho từng loss, sau đó tạo lại EC/test | **Có**, train scorer từng biến thể | Có các switch soft/hard và margin |
| 5.2 KAN | `Modul/KAN_vs_MLP/compare.py train/test` | **Chỉ MLP** | Chạy được với EC cố định |
| 5.3 Incremental accuracy | Tạo EC/test session 0–10, rồi tổng hợp | Không train lại scorer mỗi session | Fuzzy chạy được; KAN/MLP có giới hạn EC cố định |
| 5.4 Storage/inference | Đo trên pipeline test và memory thực | Không | Chưa có profiler đầy đủ trong Model/Modul |
| 5.5 Size/transfer sensitivity | Quét cap trong cùng pipeline 5.1 | Không | Chạy được; tái sử dụng kết quả 5.1 |

## 0. Khai báo môi trường và đường dẫn

Chạy khối này trong **PowerShell** trước các lệnh bên dưới. Giữ nguyên cửa sổ PowerShell để dùng lại các biến.

```powershell
$repo = 'C:\Users\FPT SHOP\CODING PROBLEM\LLM via FSCIL'
Set-Location -LiteralPath $repo

$py = Join-Path $repo 'env\Scripts\python.exe'
$split = 'E:\DATASET-FSCIL\CUB_200_2011\building model'
$trainDir = Join-Path $split 'train'
$testDir = Join-Path $split 'test'
$weights = Join-Path $repo 'weights'
$embeddingRoot = Join-Path $repo 'my_fscil_data\output_json\output_json'
$cubEmbeddings = Join-Path $embeddingRoot 'CUB200'

# Đổi tên cho mỗi lượt chạy mới; không dùng lại thư mục đã có kết quả.
$runs = Join-Path $repo 'output_json\ablation_20261125_seed42_run01'
$nBase = 100
$nNovel = 10
$nShots = 5
$seed = 42

$baseFuzzy30 = Join-Path $runs 'base_fuzzy_M30'
$baseRandom30 = Join-Path $runs 'base_random_M30'
$full = Join-Path $runs 'full_memory'
$withoutTransfer = Join-Path $runs 'without_transfer'
$randomBase = Join-Path $runs 'random_base'

$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force -Path $runs | Out-Null

foreach ($path in @($py, $trainDir, $testDir, $cubEmbeddings)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Thiếu đường dẫn: $path" }
}
foreach ($name in @('backbone_full.pth', 'relation_full.pth', 'score_combiner_full.pth')) {
    $path = Join-Path $weights $name
    if (-not (Test-Path -LiteralPath $path)) { throw "Thiếu checkpoint: $path" }
}

$baseArgs = @(
    '--root', $trainDir,
    '--base_class_limit', $nBase,
    '--batch_size', 4,
    '--device', 'cuda'
)
$fuzzyArgs = @(
    '--backbone_pth', (Join-Path $weights 'backbone_full.pth'),
    '--relation_pth', (Join-Path $weights 'relation_full.pth'),
    '--score_combiner_pth', (Join-Path $weights 'score_combiner_full.pth')
)
$novelArgs = @(
    '--inc_root_dir', $trainDir,
    '--ec_weights_dir', $weights,
    '--n_base', $nBase,
    '--n_per_session', $nNovel,
    '--n_shots', $nShots,
    '--seed', $seed,
    '--fewshot_sampling', 'random'
)
```

Các ví dụ theo CUB: 100 base classes, 10 novel classes/session, 5-shot, session 0–10. Nếu dùng protocol khác, đổi các giá trị tương ứng và giữ giống nhau giữa các nhánh.

**Hai tham số dễ nhầm:**

| Tham số | Ý nghĩa trong code gốc |
|---|---|
| `Ec_generate.py --ec_size M` | Cap exemplar của **mỗi lớp base** |
| `Ec_synthesizer.py --max_exemplars D` | Cap **donor được transfer**, không bao gồm support |
| `--n_shots S` | Số support của mỗi lớp novel |

Số ảnh novel thực tế là `S + num_synthesized`, tối đa `S + D`. Không tự ghi cap yêu cầu thành số exemplar thực nhận.

---

## 5.1. Exemplar memory và transfer

### 5.1.1. Mục đích và code cần chạy

So sánh chất lượng memory và tác dụng của việc transfer donor. Các đối chứng sẵn có:

| Tên run | Base selection | Base cap | Support | Donor cap |
|---|---|---:|---:|---:|
| Full memory | Fuzzy | 30 | 5 | 25 |
| Without transfer | Cùng base EC fuzzy | 30 | 5 | 0 |
| Random base | Random | 30 | 5 | 25 |
| Without CLIP construction | Cùng base EC fuzzy | 30 | 5 | 25 |

Chuỗi cần chạy:

```text
train/Ec_generate.py
    → train/Ec_synthesizer.py
    → train/predict_all.py
```

Đây là ablation memory dùng **fuzzy matching cố định**. Nếu bảng yêu cầu mọi dòng đều kết thúc bằng KAN/MLP, xem giới hạn EC ở mục 5.3.5; module comparison hiện không tự hỗ trợ thay memory qua các biến thể.

### 5.1.2. Tạo base EC fuzzy và random

Chỉ tạo mỗi tập base một lần cho seed đang chạy.

```powershell
& $py -X utf8 "$repo\train\Ec_generate.py" @baseArgs @fuzzyArgs `
    --selection fuzzy --ec_size 30 --output_dir "$baseFuzzy30"
if ($LASTEXITCODE -ne 0) { throw 'Tạo base EC fuzzy thất bại' }

& $py -X utf8 "$repo\train\Ec_generate.py" @baseArgs `
    --selection random --seed $seed --ec_size 30 --output_dir "$baseRandom30"
if ($LASTEXITCODE -ne 0) { throw 'Tạo base EC random thất bại' }
```

Base random vẫn được test bằng cùng scorer fuzzy. Nó thay cách chọn base exemplar, không phải random donor.

### 5.1.3. Tạo novel EC cho ba nhánh, minh họa session 1

```powershell
$session = 1

& $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
    --base_ec_dir "$baseFuzzy30" --session $session --max_exemplars 25 `
    --output_dir "$full\novel"
if ($LASTEXITCODE -ne 0) { throw 'Tạo novel EC Full thất bại' }

& $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
    --base_ec_dir "$baseFuzzy30" --session $session --max_exemplars 0 `
    --output_dir "$withoutTransfer\novel"
if ($LASTEXITCODE -ne 0) { throw 'Tạo novel EC without-transfer thất bại' }

& $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
    --base_ec_dir "$baseRandom30" --session $session --max_exemplars 25 `
    --output_dir "$randomBase\novel"
if ($LASTEXITCODE -ne 0) { throw 'Tạo novel EC random-base thất bại' }
```

Script gốc tự chọn CUDA khi có; thêm `--cpu` nếu muốn CPU. Script này không có tham số `--device`.

`--max_exemplars 0` giữ few-shot, không thêm donor. Code vẫn có thể thực hiện các bước tìm/chấm donor trước khi không giữ donor; không suy ra rằng toàn bộ chi phí construction đã được loại bỏ.

### 5.1.4. Test cùng query và cùng số lớp đã thấy

```powershell
$seen = $nBase + $session * $nNovel
$variants = @(
    @{ Name = 'full_memory'; Base = $baseFuzzy30; Novel = "$full\novel"; Output = $full },
    @{ Name = 'without_transfer'; Base = $baseFuzzy30; Novel = "$withoutTransfer\novel"; Output = $withoutTransfer },
    @{ Name = 'random_base'; Base = $baseRandom30; Novel = "$randomBase\novel"; Output = $randomBase }
)

foreach ($variant in $variants) {
    & $py -X utf8 "$repo\train\predict_all.py" `
        --weights "$weights" --ec_json_dir $variant.Base --novel_ec_dir $variant.Novel `
        --test_dir "$testDir" --test_class_limit $seen --ec_class_limit $seen `
        --num_segments 0 --output_json (Join-Path $variant.Output "test_s$session.json")
    if ($LASTEXITCODE -ne 0) { throw "Test thất bại: $($variant.Name)" }
}
```

Các lệnh này không sử dụng CLIP query top-k filter ở bước matching. CLIP vẫn có thể được dùng trong construction của novel EC. Nếu thí nghiệm dùng query prior, phải giữ cùng prior/candidate pool giữa các nhánh.

### 5.1.5. Kết quả cần ghi

- Accuracy cùng session và seed; số query, `num_skipped`.
- `ec_size_actual`, `num_fewshot`, `num_synthesized` trong EC JSON.
- Số exemplar membership và ảnh unique nếu báo memory cost.
- Đối chiếu các path `source=fewshot` để xác nhận cùng support giữa các nhánh.

Ví dụ kiểm tra kết quả session 1:

```powershell
foreach ($variant in $variants) {
    $path = Join-Path $variant.Output "test_s$session.json"
    $result = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    if ($result.num_skipped -ne 0 -or $result.num_images -le 0) {
        throw "Kết quả chưa đủ query hoặc có ảnh bị bỏ qua: $path"
    }
    [pscustomobject]@{
        Variant = $variant.Name
        Session = $session
        AccuracyPct = 100 * $result.top1_accuracy
        Queries = $result.num_images
        Skipped = $result.num_skipped
    }
}
```

### 5.1.6. t-SNE bổ sung, không thay thế accuracy ablation

Chạy ngay sau khi novel folder chứa đúng các lớp/session muốn minh họa:

```powershell
& $py -X utf8 "$repo\Modul\Tsne\plot_exemplars.py" `
    --synth_ec_dir "$full\novel" --weights "$weights" --feature final `
    --seed $seed --output_dir "$full\tsne_s1" --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Vẽ t-SNE thất bại' }
```

Đầu ra: `exemplars_tsne.png`, `coordinates.csv`, `metadata.json`. Baseline là trung bình feature của **toàn bộ few-shot mỗi lớp**, không lấy donor. Đây chưa phải classifier prototype có accuracy riêng.

### 5.1.7. Có CLIP và không CLIP khi chọn exemplar cho novel class

Đối chứng này thuộc **5.1 Exemplar memory và transfer**, cụ thể là vai trò của CLIP trong construction/transfer của novel EC. Nếu mục 5.5 cũng bàn cơ chế tìm donor, dùng lại kết quả này trong 5.5, không chạy lại cùng thí nghiệm.

**Cả hai nhánh dùng cùng script `train/Ec_synthesizer.py`.** Chỉ nhánh không CLIP thêm `--no_clip`.

| Thành phần | Có CLIP | Không CLIP |
|---|---|---|
| Tìm related base classes và phân đoạn donor EC | CLIP image features và prior tên lớp | Backbone image features |
| Fuzzy score khi chọn segment/exemplar | Giữ weight fuzzy hiện có | Cùng weight fuzzy |
| Transfer donor | Có | Có |
| Support/base EC/donor cap/seed | Giữ cố định | Giống nhánh có CLIP |

Không dùng script `Modul/Cosine/` cho cặp này, vì khi đó đồng thời thay scorer/matching. `--no_clip` không có nghĩa tắt transfer và cũng không có nghĩa bỏ fuzzy scorer.

Sau khi chạy khai báo ở mục 0 và tạo `$baseFuzzy30`, chạy hai nhánh session 1 như sau:

```powershell
$clipConstruction = Join-Path $runs 'clip_construction'
$session = 1

& $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
    --base_ec_dir "$baseFuzzy30" --session $session --max_exemplars 25 `
    --output_dir "$clipConstruction\with_clip\novel"
if ($LASTEXITCODE -ne 0) { throw 'Novel EC có CLIP thất bại' }

& $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
    --base_ec_dir "$baseFuzzy30" --session $session --max_exemplars 25 `
    --no_clip --output_dir "$clipConstruction\without_clip\novel"
if ($LASTEXITCODE -ne 0) { throw 'Novel EC không CLIP thất bại' }
```

`@novelArgs` đã đặt cùng checkpoint fuzzy, `n_shots=5`, `seed=42` và `fewshot_sampling=random`. Không truyền `--clip_topk_json` vào nhánh `--no_clip`; hai tùy chọn này không dùng chung.

Test cả hai bằng cùng fuzzy matching, cùng base EC và query:

```powershell
$seen = $nBase + $session * $nNovel
foreach ($mode in @('with_clip', 'without_clip')) {
    & $py -X utf8 "$repo\train\predict_all.py" `
        --weights "$weights" --ec_json_dir "$baseFuzzy30" `
        --novel_ec_dir "$clipConstruction\$mode\novel" `
        --test_dir "$testDir" --test_class_limit $seen --ec_class_limit $seen `
        --num_segments 0 --output_json "$clipConstruction\$mode\test_s$session.json"
    if ($LASTEXITCODE -ne 0) { throw "Test construction thất bại: $mode" }
}
```

Đọc `100 * top1_accuracy` và xác nhận cùng query count, không skipped images. So path `source=fewshot` giữa hai nhánh, ghi cả `num_synthesized` và `ec_size_actual`: cùng donor cap không bảo đảm cùng số donor thực nhận sau selection/dedup.

Nhánh có CLIP có thể dùng lại kết quả Full-memory ở 5.1 nếu **tất cả** cấu hình, support và query trùng nhau. Lệnh trên trình bày cặp độc lập để dễ đối chiếu, không bắt buộc chạy lại một kết quả đã xác minh.

Tên đối chứng chính xác là **with/without CLIP in novel EC construction**. Nó không tự loại CLIP khỏi query retrieval hoặc refiner của toàn hệ thống. Hai lệnh test trên không dùng query CLIP top-k; nếu protocol có query prior, giữ nguyên cùng prior cho cả hai nhánh.

Muốn đo qua session 1–10 thì lặp theo 5.3, dùng thư mục novel tích lũy riêng cho `with_clip` và `without_clip`. Không dùng trực tiếp một comparison KAN/MLP checkpoint để đổi qua hai memory này do giới hạn EC ở 5.3.5.

---

## 5.2. Fuzzy scorer, Loss và KAN

Ba phần này là ba đối chứng riêng. Không gộp các thay đổi scorer, loss và refiner thành một dòng rồi gọi đó là ablation một thành phần.

### 5.2.1. Fuzzy scorer so với cosine

| Nhánh | Base EC | Novel EC | Query matching |
|---|---|---|---|
| Fuzzy | `train/Ec_generate.py --selection fuzzy` | `train/Ec_synthesizer.py` | `train/predict_all.py` |
| Cosine | `train/Ec_generate.py --selection cosine` | `Modul/Cosine/Ec_synthesizer_cosine.py` | `Modul/Cosine/test_cosine.py` |

Để cô lập scorer tốt hơn, cặp dưới đây dùng **no-CLIP construction cho cả hai**. Nhánh Cosine hiện không dùng CLIP. Full-memory mặc định ở 5.1 có thể dùng CLIP, nên không tự lấy kết quả đó làm cặp đối chứng metric thuần túy.

Tạo novel fuzzy no-CLIP cho session 1:

```powershell
$scorerPair = Join-Path $runs 'scorer_pair'
$pairedFuzzyNovel = Join-Path $scorerPair 'fuzzy_novel'
$baseCosine30 = Join-Path $scorerPair 'base_cosine_M30'
$pairedCosineNovel = Join-Path $scorerPair 'cosine_novel'
$session = 1
$seen = $nBase + $session * $nNovel

& $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
    --base_ec_dir "$baseFuzzy30" --session $session --max_exemplars 25 `
    --no_clip --output_dir "$pairedFuzzyNovel"
if ($LASTEXITCODE -ne 0) { throw 'Tạo cặp fuzzy no-CLIP thất bại' }
```

Trích đúng các few-shot của nhánh fuzzy để cosine dùng cùng ảnh. Khối này tạo JSON UTF-8 không BOM:

```powershell
$fewshotManifest = Join-Path $scorerPair 'fewshot_s1.json'
$fewshotRows = @(
    Get-ChildItem -LiteralPath $pairedFuzzyNovel -Filter '*_Ec.json' | ForEach-Object {
        $document = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
        foreach ($entry in $document.Ec) {
            if ($entry.source -eq 'fewshot') {
                [pscustomobject]@{
                    image_path = $entry.path
                    true_class = $document.class_folder
                }
            }
        }
    }
)
if ($fewshotRows.Count -ne $nNovel * $nShots) { throw 'Số few-shot không đúng session 1' }
[System.IO.File]::WriteAllText(
    $fewshotManifest,
    (ConvertTo-Json -InputObject $fewshotRows -Depth 6),
    [System.Text.UTF8Encoding]::new($false)
)
```

Tạo base và novel cosine:

```powershell
& $py -X utf8 "$repo\train\Ec_generate.py" @baseArgs `
    --selection cosine --backbone_pth "$weights\backbone_full.pth" `
    --ec_size 30 --output_dir "$baseCosine30"
if ($LASTEXITCODE -ne 0) { throw 'Tạo base cosine thất bại' }

& $py -X utf8 "$repo\Modul\Cosine\Ec_synthesizer_cosine.py" `
    --base_ec_dir "$baseCosine30" --base_class_limit $nBase `
    --fewshot_manifest "$fewshotManifest" --n_shots $nShots `
    --max_exemplars 25 --backbone_pth "$weights\backbone_full.pth" `
    --output_dir "$pairedCosineNovel" --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Tạo novel cosine thất bại' }
```

Test hai nhánh trên cùng query:

```powershell
& $py -X utf8 "$repo\train\predict_all.py" `
    --weights "$weights" --ec_json_dir "$baseFuzzy30" --novel_ec_dir "$pairedFuzzyNovel" `
    --test_dir "$testDir" --test_class_limit $seen --ec_class_limit $seen `
    --num_segments 0 --output_json "$scorerPair\fuzzy_test_s1.json"
if ($LASTEXITCODE -ne 0) { throw 'Test fuzzy scorer thất bại' }

& $py -X utf8 "$repo\Modul\Cosine\test_cosine.py" `
    --ec_json_dir "$baseCosine30" --novel_ec_dir "$pairedCosineNovel" `
    --test_dir "$testDir" --class_limit $seen --labeled --num_segments 0 `
    --backbone_pth "$weights\backbone_full.pth" `
    --output_json "$scorerPair\cosine_test_s1.json" --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Test cosine scorer thất bại' }
```

Fuzzy accuracy: `100 * top1_accuracy`; cosine accuracy: trường `accuracy` đã là phần trăm. Giữ cùng backbone checkpoint, ngân sách memory và các tham số construction. Đây là so sánh thay scorer xuyên qua selection/matching; nếu chỉ muốn thay query scorer trên **cùng một memory**, cần thiết kế đối chứng khác và mô tả rõ.

### 5.2.2. Loss ablation

Code cần chạy: `train/main.py`. Mỗi biến thể lưu một bộ scorer riêng:

| Tên | Soft/hard | Margin | Switch |
|---|---|---|---|
| `soft_margin` | Soft | Có | `--target_mode soft` |
| `hard_no_margin` | Hard | Không | `--target_mode hard --no_margin` |
| `soft_no_margin` | Soft | Không | `--target_mode soft --no_margin` |
| `hard_margin` | Hard | Có | `--target_mode hard` |

Chuẩn bị `$baseTrainDir` là thư mục ảnh **chỉ chứa base classes** cho lượt train này; đường dẫn mẫu dưới đây cần được thay bằng dữ liệu đã chuẩn bị. Dùng cùng tập base train và khởi tạo/seed cho cả bốn nhánh. Không tự dùng novel/test images để tạo ranks hoặc train loss.

```powershell
$baseTrainDir = Join-Path $repo 'data\base_train_images'
$lossRuns = Join-Path $runs 'loss'
$ranks = Join-Path $lossRuns 'base_train_ranks.json'
if (-not (Test-Path -LiteralPath $baseTrainDir)) {
    throw 'Cần chuẩn bị/chỉ định data/base_train_images chỉ chứa ảnh base train trước'
}
New-Item -ItemType Directory -Force -Path $lossRuns | Out-Null

& $py -X utf8 "$repo\backbone\sort_dataset_by_mean.py" `
    --data_dir "$baseTrainDir" --output_file "$ranks" --batch_size 4
if ($LASTEXITCODE -ne 0) { throw 'Tạo rank từ base train thất bại' }

$lossCases = @(
    @{ Name = 'soft_margin'; Flags = @('--target_mode', 'soft') },
    @{ Name = 'hard_no_margin'; Flags = @('--target_mode', 'hard', '--no_margin') },
    @{ Name = 'soft_no_margin'; Flags = @('--target_mode', 'soft', '--no_margin') },
    @{ Name = 'hard_margin'; Flags = @('--target_mode', 'hard') }
)

foreach ($case in $lossCases) {
    $caseFlags = $case.Flags
    $caseWeights = Join-Path $lossRuns $case.Name
    & $py -X utf8 "$repo\train\main.py" `
        --root "$baseTrainDir" --dataset cub200 --num_classes $nBase `
        --output_json_path "$embeddingRoot" --sorted_json_path "$ranks" `
        --epochs 80 --batch_size 4 --lr 0.0001 --seed $seed `
        --ckpt_dir "$caseWeights" @caseFlags
    if ($LASTEXITCODE -ne 0) { throw "Train loss thất bại: $($case.Name)" }
}
```

`--output_json_path` ở bước train loss là **thư mục cha** chứa `CUB200`; `--embeddings_dir` ở pipeline ranker là **thư mục CUB200**. Hai tham số không nhận cùng cấp đường dẫn.

Sau khi train, mỗi `caseWeights` có `backbone_full.pth`, `relation_full.pth`, `score_combiner_full.pth`. Với từng case, thực hiện lại chuỗi 5.1 bằng đúng checkpoint case đó:

1. `Ec_generate.py`: ba path checkpoint trỏ vào `caseWeights`, lưu base EC riêng.
2. `Ec_synthesizer.py`: `--ec_weights_dir caseWeights`, dùng đúng base EC vừa tạo, lưu novel riêng.
3. `predict_all.py`: `--weights caseWeights`, dùng đúng base/novel của case, cùng query test.

Giữ cùng các điều kiện khác, gồm việc freeze hay train backbone. Lệnh trên không tự thêm `--freeze_backbone`. Các giá trị epoch/batch/lr là cấu hình minh họa phải được chốt giống nhau cho bốn nhánh, không phải kết quả tuning tốt nhất.

Đánh giá loss trước refiner là cách đang dùng trực tiếp được. Không lấy một KAN cũ train trên feature của scorer khác gắn vào scorer mới rồi gọi đó là ảnh hưởng riêng của loss. Không dùng Full cũ chưa rõ cấu hình làm đối chứng cho ba scorer mới.

### 5.2.3. KAN so với MLP: chỉ train MLP

Code cần chạy: `Modul/KAN_vs_MLP/compare.py`.

Chuẩn bị các đầu vào sau; đây là **dữ liệu người dùng phải chỉ định**, không được tạo tự động bởi lệnh train:

- Checkpoint KAN cũ cụ thể; không truyền wildcard `*.pth`.
- JSON query train có `image_path`, `true_class`, ít nhất 5 ảnh.
- Query train/validation MLP tách khỏi EC support theo path và nội dung.
- Fuzzy, CLIP, embedding và EC tương ứng với phép so sánh đã chốt.

Nếu EC đã lấy hết ảnh train thì không còn query train độc lập trong tập đó. Phải thiết kế phân chia query/support từ trước; không lấy test hoặc thêm ảnh novel có nhãn ngoài số shot cho phép để bù.

Ví dụ schema manifest, không phải hai ảnh có sẵn để chạy nguyên mẫu:

```json
[
  {"image_path": "E:/FSCIL/query_train/001.Black_footed_Albatross/a.jpg", "true_class": "001.Black_footed_Albatross"},
  {"image_path": "E:/FSCIL/query_train/002.Laysan_Albatross/b.jpg", "true_class": "002.Laysan_Albatross"}
]
```

Chỉ chạy sau khi đã chuẩn bị manifest và xác định đúng EC. Các biến `compareBase`/`compareNovel` dưới đây dùng kết quả minh họa 5.1; thay chúng nếu checkpoint KAN cũ yêu cầu bộ EC khác.

```powershell
$kanReference = Join-Path $weights 'kan_fusion_ranker.pth'
$rankerTrain = Join-Path $repo 'data\ranker_train.json'
$compareBase = $baseFuzzy30
$compareNovel = Join-Path $full 'novel'
$comparison = Join-Path $runs 'kan_vs_mlp'
foreach ($path in @($kanReference, $rankerTrain, $compareBase, $compareNovel)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Thiếu đầu vào comparison: $path" }
}

& $py -X utf8 "$repo\Modul\KAN_vs_MLP\compare.py" train `
    --kan_checkpoint "$kanReference" --train_manifest "$rankerTrain" `
    --weights "$weights" --ec_json_dir "$compareBase" --novel_ec_dir "$compareNovel" `
    --embeddings_dir "$cubEmbeddings" --num_segments 0 `
    --epochs 50 --lr 0.001 --seed $seed --val_ratio 0.2 `
    --output_dir "$comparison" --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Train MLP thất bại' }

& $py -X utf8 "$repo\Modul\KAN_vs_MLP\compare.py" test `
    --checkpoint_dir "$comparison" --test_dir "$testDir" `
    --class_limit 110 --labeled --output_json "$comparison\test_s1.json" --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Test KAN vs MLP thất bại' }
```

Đầu ra:

```text
kan_vs_mlp/
├── kan.pth                  # Bản sao nguyên byte của KAN nguồn
├── mlp.pth                  # MLP vừa train
├── kan_context.json         # Cần giữ cùng checkpoint KAN legacy
├── train_comparison.json
└── test_s1.json
```

Đọc `results.kan.accuracy` và `results.mlp.accuracy`, đều là phần trăm. Chương trình nạp/freeze KAN, chỉ train MLP, giữ nguyên `X_mean`/`X_std` của KAN. Candidate pool của legacy được lấy từ checkpoint, không tự đổi để né lỗi thiếu nhãn train.

Với checkpoint legacy, lịch sử pipeline/split không có đủ để xác minh. Report ghi `shared_inputs_verified=true`, `shared_protocol_verified=false`, `kan_training_provenance_verified=false`. Không gọi kết quả này là tái lập chính xác lịch sử KAN nếu chưa đối chiếu được nguồn cũ.

Nếu cần thêm đối chứng **không refiner**, dùng fuzzy prediction với cùng candidate/matching settings. `compare.py` hiện chỉ xuất KAN và MLP, chưa tự xuất dòng None. Không tự dùng lệnh `--model_type none/linear` cho module này.

---

## 5.3. Incremental stability và absolute accuracy

### 5.3.1. Cần chạy gì?

Đối với fuzzy pipeline hiện có:

```text
Session 0: test base EC
Session 1–10: tạo EC cho lớp mới → giữ EC tích lũy → test mọi lớp đã thấy
```

| Session | Lớp đã thấy với ví dụ CUB |
|---|---:|
| 0 | 100 |
| 1 | 110 |
| 2 | 120 |
| ... | ... |
| 10 | 200 |

Không chỉ test riêng các lớp vừa xuất hiện. Scorer và quy tắc matching được giữ nguyên; chỉ memory cập nhật theo protocol.

### 5.3.2. Chạy đủ session cho Full-memory fuzzy

Lệnh này dùng base EC fuzzy đã tạo ở 5.1, nhưng tạo thư mục sequence riêng, bắt đầu rỗng để tránh lẫn novel của session tương lai.

```powershell
$sequence = Join-Path $runs 'full_sequence'
$sequenceNovel = Join-Path $sequence 'novel'
if (Test-Path -LiteralPath $sequence) {
    throw 'Thư mục full_sequence đã tồn tại; đổi tên để chạy mới hoặc kiểm tra kết quả trước khi resume'
}

& $py -X utf8 "$repo\train\predict_all.py" `
    --weights "$weights" --ec_json_dir "$baseFuzzy30" `
    --test_dir "$testDir" --test_class_limit $nBase --ec_class_limit $nBase `
    --num_segments 0 --output_json "$sequence\test_s0.json"
if ($LASTEXITCODE -ne 0) { throw 'Test session 0 thất bại' }

foreach ($session in 1..10) {
    & $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
        --base_ec_dir "$baseFuzzy30" --session $session --max_exemplars 25 `
        --output_dir "$sequenceNovel"
    if ($LASTEXITCODE -ne 0) { throw "Tạo EC session $session thất bại" }

    $seen = $nBase + $session * $nNovel
    & $py -X utf8 "$repo\train\predict_all.py" `
        --weights "$weights" --ec_json_dir "$baseFuzzy30" --novel_ec_dir "$sequenceNovel" `
        --test_dir "$testDir" --test_class_limit $seen --ec_class_limit $seen `
        --num_segments 0 --output_json "$sequence\test_s$session.json"
    if ($LASTEXITCODE -ne 0) { throw "Test session $session thất bại" }
}
```

Nếu cần đường cong cho without-transfer, random-base hoặc một cap khác, lặp cùng quy trình với đúng base EC, donor cap và **thư mục sequence riêng**. Có thể tái sử dụng kết quả session đã xác minh thay vì chạy lại; không coi việc có một file JSON là tự động xác nhận run hợp lệ.

### 5.3.3. Tổng hợp absolute accuracy

```powershell
$sessionRows = @(
    foreach ($session in 0..10) {
        $path = Join-Path $sequence "test_s$session.json"
        if (-not (Test-Path -LiteralPath $path)) { throw "Thiếu kết quả: $path" }
        $result = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
        $seen = $nBase + $session * $nNovel
        if ($result.num_images -le 0 -or $result.num_skipped -ne 0) {
            throw "Session $session không đủ query hợp lệ hoặc có skipped images"
        }
        if (@($result.selected_ec_classes).Count -ne $seen) {
            throw "Session $session không có đúng $seen lớp EC"
        }
        [pscustomobject]@{
            Session = $session
            SeenClasses = $seen
            AccuracyPct = 100 * $result.top1_accuracy
            Queries = $result.num_images
            Skipped = $result.num_skipped
        }
    }
)
$sessionRows | Export-Csv -LiteralPath (Join-Path $sequence 'accuracy_by_session.csv') -NoTypeInformation -Encoding UTF8
$a0 = $sessionRows[0].AccuracyPct
$aFinal = $sessionRows[-1].AccuracyPct
$aAverage = ($sessionRows | Measure-Object -Property AccuracyPct -Average).Average
[pscustomobject]@{
    A0Pct = $a0
    AFinalPct = $aFinal
    AAveragePct = $aAverage
    PDPoints = $a0 - $aFinal
}
```

Khối này dành cho các lệnh fuzzy **không dùng CLIP query top-k filter** ở trên. Nếu bật filter, cần chọn đúng trường `top1_accuracy_final`/`top1_accuracy_global` tương ứng, không âm thầm đổi cột metric giữa các run.

### 5.3.4. Các chỉ số cần báo

- `A0`: absolute accuracy session 0.
- `A_final`: absolute accuracy session cuối.
- `A_avg`: trung bình accuracy của các session 0–10.
- `PD = A0 - A_final`: điểm phần trăm.
- Base accuracy và novel accuracy từ các nhóm query trong cùng prediction run.
- Mean/std qua các seed đã thiết kế, cùng protocol và query set.

`PD` không phải đầy đủ average forgetting. Muốn báo forgetting theo cohort/lớp phải tính ma trận accuracy qua session, không chỉ lấy hiệu hai đầu mút. Khối tổng hợp trên chưa tính cohort metrics.

### 5.3.5. Giới hạn KAN/MLP hiện tại

`Modul/KAN_vs_MLP/compare.py test` xác minh support paths/content phải khớp với EC đã ghi trong lượt train MLP. Nếu thêm lớp hoặc đổi EC qua session, module có thể từ chối với thông báo EC support khác reference.

Vì vậy, **chưa thể dùng một comparison checkpoint rồi chạy nguyên CLI đó qua memory thay đổi ở mọi session**. Cần bổ sung adapter đánh giá memory theo session trong khi vẫn đóng băng KAN/MLP và kiểm soát dữ liệu.

Không giải quyết bằng cách train lại MLP trên novel/test ở từng session; điều đó thay đổi protocol. Nếu chương 5.3 yêu cầu đường cong của Full method gồm KAN/MLP, phần hỗ trợ này vẫn cần được hoàn thiện. Các lệnh fuzzy ở trên không tự trở thành kết quả Full-KAN.

---

## 5.4. Storage cost và inference

### 5.4.1. Code nào là đối tượng cần đo?

| Luồng | Entry point |
|---|---|
| Fuzzy | `train/predict_all.py` |
| KAN từ ảnh, checkpoint Model-format | `Model/Kan-model.py test` |
| KAN/MLP | `Modul/KAN_vs_MLP/compare.py test` |
| Cosine | `Modul/Cosine/test_cosine.py` |

Chưa có profiler đầy đủ trong các module vừa làm. Hai phép đo PowerShell dưới đây là phép đo **một phần với định nghĩa rõ**, không thay thế profiler GPU/RAM và timing từng stage.

### 5.4.2. Đếm membership và byte ảnh được EC tham chiếu

Ví dụ đo Full-memory tại session 1. Khối này áp dụng tên file CUB có prefix số và bỏ lớp chưa thấy nếu novel folder đã tích lũy thêm session.

```powershell
$storageSession = 1
$seen = $nBase + $storageSession * $nNovel
$memoryBase = $baseFuzzy30
$memoryNovel = Join-Path $full 'novel'
$uniquePaths = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
$countedClasses = [System.Collections.Generic.HashSet[int]]::new()
$memberships = 0
[long]$jsonBytes = 0

foreach ($directory in @($memoryBase, $memoryNovel)) {
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) { throw "Thiếu thư mục EC: $directory" }
    foreach ($file in Get-ChildItem -LiteralPath $directory -Filter '*_Ec.json') {
        $match = [regex]::Match($file.Name, '^\d+')
        if (-not $match.Success) { throw "Cần prefix class số để lọc session: $($file.Name)" }
        $classId = [int]$match.Value
        if ($classId -lt 1 -or $classId -gt $seen) { continue }
        if (-not $countedClasses.Add($classId)) { throw "EC class $classId xuất hiện nhiều lần" }
        $document = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
        $memberships += @($document.Ec).Count
        $jsonBytes += $file.Length
        foreach ($entry in $document.Ec) {
            $imagePath = [System.IO.Path]::GetFullPath($entry.path)
            if (-not (Test-Path -LiteralPath $imagePath -PathType Leaf)) { throw "Thiếu ảnh EC: $imagePath" }
            [void]$uniquePaths.Add($imagePath)
        }
    }
}
if ($countedClasses.Count -ne $seen) { throw "Memory không có đúng $seen lớp đã thấy" }
[long]$imageBytes = 0
foreach ($path in $uniquePaths) { $imageBytes += (Get-Item -LiteralPath $path).Length }
[pscustomobject]@{
    Session = $storageSession
    ExemplarMemberships = $memberships
    UniqueImagePaths = $uniquePaths.Count
    ReferencedImageFileBytes = $imageBytes
    ECJsonBytes = $jsonBytes
}
```

Diễn giải đúng:

- Memberships có thể lớn hơn số ảnh unique vì một donor được nhiều lớp tham chiếu.
- `ReferencedImageFileBytes` là tổng kích thước file ảnh theo unique canonical path, tương ứng giữ mỗi path một bản. Nó không khẳng định script đã copy những ảnh đó vào output folder.
- Khối này không dedup hai file khác path nhưng có cùng nội dung, không đo filesystem compression/hard-link physical blocks.
- Chưa tính CLIP/Fuzzy/KAN/MLP weights, GPU/RAM feature cache, tensor bị lặp theo class hoặc workspace tạm.
- Không lấy kích thước riêng các JSON EC làm toàn bộ memory cost.

### 5.4.3. Đo wall time của một batch test fuzzy

```powershell
$timingOutput = Join-Path $runs 'cost_fuzzy_s1.json'
$elapsed = Measure-Command {
    & $py -X utf8 "$repo\train\predict_all.py" `
        --weights "$weights" --ec_json_dir "$baseFuzzy30" --novel_ec_dir "$full\novel" `
        --test_dir "$testDir" --test_class_limit 110 --ec_class_limit 110 `
        --num_segments 0 --output_json "$timingOutput"
    if ($LASTEXITCODE -ne 0) { throw 'Lệnh đo batch test thất bại' }
}
$timedResult = Get-Content -LiteralPath $timingOutput -Raw | ConvertFrom-Json
if ($timedResult.num_images -le 0 -or $timedResult.num_skipped -ne 0) {
    throw 'Không tính timing trên kết quả thiếu/bỏ qua query'
}
[pscustomobject]@{
    BatchWallSecondsWithStartup = $elapsed.TotalSeconds
    Queries = $timedResult.num_images
    AmortizedWallMsPerQueryWithStartup = 1000 * $elapsed.TotalSeconds / $timedResult.num_images
}
```

Phép đo này bao gồm khởi động Python, load checkpoint, trích support feature, đọc ảnh, suy luận và ghi JSON. Nó không phải steady-state latency riêng một query. Không dùng nó để khẳng định thời gian riêng của CLIP, fuzzy hoặc KAN.

### 5.4.4. Những gì còn cần để có bảng inference/storage đầy đủ

- Warm-up và đo lặp lại, nêu rõ batch size, precision và cold/warm cache.
- Timing riêng preprocessing/CLIP/backbone/scoring/refiner; đồng bộ CUDA khi đo từng stage.
- Throughput, GPU peak memory, RAM, feature/cache bytes và model bytes theo định nghĩa công bố.
- Tách chi phí chung tạo feature khỏi chi phí từng head KAN/MLP. Thời gian của `compare.py test` cho cả hai head không phải thời gian độc lập của mỗi head.

`fcet_runner.py` trong bundle có timing cached candidate/refiner, không bao phủ image-to-prediction của CLIP/Fuzzy. Không dùng chỉ số đó làm end-to-end inference cost. Một số tài liệu bundle có thể nhắc profiler khác; chỉ dùng sau khi xác nhận file thực sự tồn tại và đo đúng phạm vi.

---

## 5.5. Effect of exemplar set size và transfer mechanism

### 5.5.1. Tái sử dụng kết quả 5.1

Không chạy lại Full, without-transfer và random-base nếu đã có kết quả hợp lệ ở 5.1. Ma trận gộp:

| Run | Base selection | Base cap M | Donor cap D | Có thể dùng từ 5.1? |
|---|---|---:|---:|---|
| Full memory | Fuzzy | 30 | 25 | Có |
| Without transfer | Fuzzy | 30 | 0 | Có |
| Random base | Random | 30 | 25 | Có |
| Base-small | Fuzzy | 5 | 25 | Cần chạy thêm |
| Base-medium | Fuzzy | 15 | 25 | Cần chạy thêm |
| Transfer-small | Fuzzy | 30 | 5 | Cần chạy thêm |
| Transfer-medium | Fuzzy | 30 | 15 | Cần chạy thêm |

Đây là các mức khảo sát đang được ghi trong repo, không phải kết quả tuning tối ưu. Giữ support S=5 trong ví dụ này.

### 5.5.2. Chạy thêm hai mức base size

```powershell
$session = 1
$seen = $nBase + $session * $nNovel
foreach ($cap in @(5, 15)) {
    $baseForCap = Join-Path $runs "base_fuzzy_M$cap"
    $variantRoot = Join-Path $runs "memory_M${cap}_D25"

    & $py -X utf8 "$repo\train\Ec_generate.py" @baseArgs @fuzzyArgs `
        --selection fuzzy --ec_size $cap --output_dir "$baseForCap"
    if ($LASTEXITCODE -ne 0) { throw "Base cap $cap thất bại" }

    & $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
        --base_ec_dir "$baseForCap" --session $session --max_exemplars 25 `
        --output_dir "$variantRoot\novel"
    if ($LASTEXITCODE -ne 0) { throw "Novel EC cho base cap $cap thất bại" }

    & $py -X utf8 "$repo\train\predict_all.py" `
        --weights "$weights" --ec_json_dir "$baseForCap" --novel_ec_dir "$variantRoot\novel" `
        --test_dir "$testDir" --test_class_limit $seen --ec_class_limit $seen `
        --num_segments 0 --output_json "$variantRoot\test_s$session.json"
    if ($LASTEXITCODE -ne 0) { throw "Test base cap $cap thất bại" }
}
```

### 5.5.3. Chạy thêm hai mức donor size

Mức D=0 và D=25 dùng kết quả 5.1; chỉ chạy thêm D=5 và D=15:

```powershell
$session = 1
$seen = $nBase + $session * $nNovel
foreach ($donorCap in @(5, 15)) {
    $variantRoot = Join-Path $runs "memory_M30_D$donorCap"

    & $py -X utf8 "$repo\train\Ec_synthesizer.py" @novelArgs `
        --base_ec_dir "$baseFuzzy30" --session $session --max_exemplars $donorCap `
        --output_dir "$variantRoot\novel"
    if ($LASTEXITCODE -ne 0) { throw "Novel EC donor cap $donorCap thất bại" }

    & $py -X utf8 "$repo\train\predict_all.py" `
        --weights "$weights" --ec_json_dir "$baseFuzzy30" --novel_ec_dir "$variantRoot\novel" `
        --test_dir "$testDir" --test_class_limit $seen --ec_class_limit $seen `
        --num_segments 0 --output_json "$variantRoot\test_s$session.json"
    if ($LASTEXITCODE -ne 0) { throw "Test donor cap $donorCap thất bại" }
}
```

Lệnh minh họa đo session 1. Nếu bảng yêu cầu final/average accuracy, chạy đủ session theo 5.3 cho **mỗi** cấu hình, không lấy session 1 làm final-session accuracy.

### 5.5.4. Điều kiện diễn giải

- Khi thay M, giữ nguyên S, D, scorer và matching settings.
- Khi thay D, giữ nguyên base EC và đúng các ảnh few-shot; kiểm tra source paths trong JSON.
- Ghi cap yêu cầu và số exemplar thực nhận, vì dedup/candidate shortage có thể làm khác nhau.
- Without-transfer có ít exemplar hơn Full; đây không tự chứng minh chất lượng cơ chế chọn donor ở cùng memory size.
- Code hiện chưa có random-donor transfer baseline cùng budget. `--selection random` là random **base EC**, không thay thế đối chứng đó.
- Vai trò của CLIP trong tìm donor/construction được đo bằng cặp ở **5.1.7**. Có thể dùng lại cho phần transfer mechanism của 5.5, giữ nguyên support, base EC, donor cap và matching.
- Nếu bảng bắt buộc mọi biến thể đều được đánh giá bằng cùng KAN/MLP downstream, cần hỗ trợ memory thay đổi đã nêu ở 5.3.5 trước khi gọi đó là ablation Full method.

---

## Thứ tự thực hiện và cách ghi kết quả

1. Khai báo môi trường ở mục 0, kiểm tra dataset/weights và protocol.
2. Chạy 5.1 cho ba đối chứng memory tại session cần đo.
3. Chạy 5.5 cho các cap còn thiếu, dùng lại kết quả 5.1.
4. Chạy riêng ba phần của 5.2: scorer, loss, KAN/MLP. Không bắt buộc chạy tất cả khi chỉ muốn một ablation.
5. Chạy sequence 5.3 cho các biến thể cần đường cong; giữ raw predictions từng session.
6. Đo các phần storage/wall time ở 5.4 với đúng biến thể đã tạo, đồng thời ghi phần profiler chưa có.

Mỗi dòng kết quả nên gắn với: variant, seed, session, checkpoint source/hash, EC source, support IDs/paths, candidate settings, query count, skipped count, metric và đơn vị. Chưa đo thì để trống/ghi chưa đo; không dùng accuracy smoke để điền bảng benchmark.

### Các phần hiện chưa có lệnh hoàn chỉnh

| Yêu cầu | Phần còn thiếu |
|---|---|
| KAN/MLP qua memory/session thay đổi | Adapter đánh giá đóng băng model nhưng cập nhật EC hợp lệ |
| Inference/storage đầy đủ | Profiler từng stage, GPU/RAM/cache/model bytes và warm-up/repeats |
| Random donor cùng số lượng | Nhánh transfer ngẫu nhiên có paired support/budget |
| Prototype accuracy baseline | Classifier prototype có protocol đo; t-SNE centroid hiện chỉ để vẽ |

Tài liệu chỉ hướng dẫn code hiện có và ghi rõ các giới hạn này; không thêm các nhánh còn thiếu vào source.

### Tài liệu liên quan

- [Model/Modul usage](MODEL_MODUL_USAGE.md)
- [Nạp KAN cũ, chỉ train MLP](MLP_ONLY_REPORT.md)
- [Kiểm thử MLP-only](MLP_ONLY_SYSTEM_TESTS.md)
- [Ablation docs trong bundle](../fcet_fscil_revised/docs/ablation/README.md)
