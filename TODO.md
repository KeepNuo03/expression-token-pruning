# TODO（Shunhan）：新增 docs/COST.md

## 步骤（约 10 分钟）

1. 先接受仓库邀请（邮件里），然后：
   ```
   git clone https://github.com/KeepNuo03/expression-token-pruning
   cd expression-token-pruning
   git checkout shunhan/docs-cost
   ```
2. 确认提交邮箱是你 GitHub 账号里验证过的邮箱（否则不算贡献）：
   ```
   git config user.name  "你的名字"
   git config user.email "你在 GitHub 验证过的邮箱"
   ```
3. 按下面的要求新建文件，并删除本 TODO 文件。
4. 提交并推送：
   ```
   git add -A
   git commit -m "Add cost measurement notes"
   git push origin shunhan/docs-cost
   ```
5. 在 GitHub 上从 shunhan/docs-cost 向 main 开 Pull Request，Nuo 合并。

注意：只新建下面这一个文件，不要改动其他任何文件，也不要直接推送到 main。

## 要新建的文件：docs/COST.md

内容如下，可直接复制：

```markdown
# Cost measurement

`eval/cost.py` measures two quantities on a 96-sample subset (per dataset, four
visual-token-count quartile bins with 8 samples each).

    CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m eval.cost --model /path/Qwen2.5-VL-7B-Instruct \
        --samples samples.jsonl --out results/raw/cost.jsonl

Columns of `results/poster_cost.csv`:

| Column | Meaning |
|---|---|
| method | pruning method (`full` = no pruning) |
| ratio | fraction of visual tokens kept |
| prefill_tflops | mean operator count from the start of generation to the first generated token, in TFLOPs |
| request_ms | mean time of a complete request (image reading, preprocessing, generation, decoding), in ms |
| ttft_ms | mean time to the first generated token, in ms |

Request and first-token times were measured at the 20% ratio only, on one RTX 3090.
```
