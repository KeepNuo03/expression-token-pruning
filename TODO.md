# TODO（Jinzhe）：新增 docs/RESULTS.md

## 步骤（约 10 分钟）

1. 先接受仓库邀请（邮件里），然后：
   ```
   git clone https://github.com/KeepNuo03/expression-token-pruning
   cd expression-token-pruning
   git checkout jinzhe/docs-results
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
   git commit -m "Add main results summary"
   git push origin jinzhe/docs-results
   ```
5. 在 GitHub 上从 jinzhe/docs-results 向 main 开 Pull Request，Nuo 合并。

注意：只新建下面这一个文件，不要改动其他任何文件，也不要直接推送到 main。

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
