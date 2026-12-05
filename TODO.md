# TODO（Shunhan）：新增 docs/COST.md

## 步骤（网页上操作，约 5 分钟，不需要 git）

1. 在邮件或 https://github.com/notifications 里接受 Nuo 的协作者邀请。
2. 打开本分支：https://github.com/KeepNuo03/expression-token-pruning/tree/shunhan/docs-cost
3. 点 **Add file → Create new file**，文件名填 `docs/COST.md`（输入 `docs/` 会自动变成文件夹），粘贴下面的内容。
   点 **Commit changes…**，选 **Commit directly to the `shunhan/docs-cost` branch**，确认提交。
4. 回到本分支，点开 `TODO.md`，点右上角 **…→ Delete file**，同样提交到本分支。
5. 页面顶部会出现 **Compare & pull request**，点它，目标选 `main`，点 **Create pull request**。
6. Nuo 合并后，你就会出现在 Contributors 列表里。

提交前确认 GitHub 设置里 Keep my email addresses private 不影响计数（网页提交默认算在你的账号名下）。
注意：只新建这一个文件并删除本 TODO，不要改动其他文件，也不要直接提交到 main。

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
