# TODO（Jinzhe）：新增 docs/RESULTS.md

## 步骤（网页上操作，约 5 分钟，不需要 git）

仓库是公开的，不需要邀请；GitHub 会自动帮你 fork。

1. 登录你自己的 GitHub 账号，打开 https://github.com/KeepNuo03/expression-token-pruning （停留在 main 分支）。
2. 点 **Add file → Create new file**，文件名填 `docs/RESULTS.md`（输入 `docs/` 会自动变成文件夹）。
3. 把下面的内容粘贴进去。
4. 点 **Commit changes…** → **Propose changes** → **Create pull request**。
5. Nuo 合并后，你就会出现在 Contributors 列表里。

注意：只新建这一个文件，不要改动其他文件。本 TODO 只是说明，不用管它。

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
