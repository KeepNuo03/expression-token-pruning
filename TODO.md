# TODO（Jinzhe）：新增 docs/RESULTS.md

## 步骤（网页上操作，约 5 分钟，不需要 git）

1. 在邮件或 https://github.com/notifications 里接受 Nuo 的协作者邀请。
2. 打开本分支：https://github.com/KeepNuo03/expression-token-pruning/tree/jinzhe/docs-results
3. 点 **Add file → Create new file**，文件名填 `docs/RESULTS.md`（输入 `docs/` 会自动变成文件夹），粘贴下面的内容。
   点 **Commit changes…**，选 **Commit directly to the `jinzhe/docs-results` branch**，确认提交。
4. 回到本分支，点开 `TODO.md`，点右上角 **…→ Delete file**，同样提交到本分支。
5. 页面顶部会出现 **Compare & pull request**，点它，目标选 `main`，点 **Create pull request**。
6. Nuo 合并后，你就会出现在 Contributors 列表里。

提交前确认 GitHub 设置里 Keep my email addresses private 不影响计数（网页提交默认算在你的账号名下）。
注意：只新建这一个文件并删除本 TODO，不要改动其他文件，也不要直接提交到 main。

## 要新建的文件：docs/RESULTS.md

内容如下，可直接复制（数字取自 results/poster_quality.csv）：

```markdown
# Main results at 20% of visual tokens (Qwen2.5-VL-7B)

Acc@0.5 / mIoU (%). Full data in `results/poster_quality.csv`.

| Method | RefCOCO | RefCOCO+ | PR-Bench |
|---|---|---|---|
| Unpruned (100%) | 89.77 / 81.79 | 82.54 / 75.64 | 62.99 / 57.41 |
| FastV | 39.78 / 39.98 | 34.24 / 35.53 | 22.64 / 23.48 |
| SparseVLM | 68.76 / 61.22 | 62.52 / 55.27 | 52.16 / 46.37 |
| FEATHER | 70.21 / 63.60 | 64.57 / 58.75 | 52.95 / 49.03 |
| Ours | 85.99 / 73.70 | 77.75 / 67.19 | 62.01 / 55.59 |
```
