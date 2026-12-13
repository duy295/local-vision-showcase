# 0 Thiết lập CUB-200 5-shot

Pipeline gốc dùng thư mục class có tiền tố số. Với CUB-200, giữ 100 base class và thêm 10 class mỗi session từ 1 đến 10. Dùng cùng split train/test, seed, support và query giữa các nhánh. `Ec_synthesizer.py` ghi đường dẫn support trong từng novel EC.

```powershell
$repo = 'C:/Users/FPT SHOP/CODING PROBLEM/LLM via FSCIL'
Set-Location $repo
$py = Join-Path $repo 'env/Scripts/python.exe'
$split = 'E:/DATASET-FSCIL/CUB_200_2011/building model'
$trainDir = Join-Path $split 'train'
$testDir = Join-Path $split 'test'
$weights = Join-Path $repo 'weights'
$runs = Join-Path $repo 'output_json/ablation'
$base = Join-Path $runs 'base_30'
$nBase = 100
$nNovel = 10
$seed = 42
$env:PYTHONUTF8 = '1'
$baseArgs = @('--root', $trainDir, '--base_class_limit', $nBase, '--batch_size', 8)
$fuzzyArgs = @('--backbone_pth', "$weights/backbone_full.pth", '--relation_pth', "$weights/relation_full.pth", '--score_combiner_pth', "$weights/score_combiner_full.pth")
$novelArgs = @('--inc_root_dir', $trainDir, '--ec_weights_dir', $weights, '--n_base', $nBase, '--n_per_session', $nNovel, '--n_shots', 5, '--seed', $seed, '--fewshot_sampling', 'random')
```

`$base` là thư mục chỉ chứa 100 lớp base, tạo bằng lệnh A01 ở [phần 1](../01-memory/README.md). Nếu dùng EC có sẵn từ `Ec_result`, tách riêng các JSON của 100 lớp base trước khi ghép với novel EC. Dùng một thư mục output riêng cho mỗi nhánh và seed.

Split local hiện có 5.987 ảnh train, còn metadata CUB liệt kê 5.994. Đối chiếu tập ảnh trước khi dùng số đo cho bảng theo split chính thức.
