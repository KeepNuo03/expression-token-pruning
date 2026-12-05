# TODO（Shunhan）：新增 docs/COST.md

## 步骤（网页上操作，约 5 分钟，不需要 git）

仓库是公开的，不需要邀请；GitHub 会自动帮你 fork。

1. 登录你自己的 GitHub 账号，打开 https://github.com/KeepNuo03/expression-token-pruning （停留在 main 分支）。
2. 点 **Add file → Create new file**，文件名填 `docs/COST.md`（输入 `docs/` 会自动变成文件夹）。
3. 把下面的内容粘贴进去。
4. 点 **Commit changes…** → **Propose changes** → **Create pull request**。
5. Nuo 合并后，你就会出现在 Contributors 列表里。

注意：只新建这一个文件，不要改动其他文件。本 TODO 只是说明，不用管它。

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
