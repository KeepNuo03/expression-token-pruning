# TODO（Zhibo）：新增 docs/BASELINES.md

## 步骤（约 10 分钟）

1. 先接受仓库邀请（邮件里），然后：
   ```
   git clone https://github.com/KeepNuo03/expression-token-pruning
   cd expression-token-pruning
   git checkout zhibo/docs-baselines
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
   git commit -m "Add baseline references"
   git push origin zhibo/docs-baselines
   ```
5. 在 GitHub 上从 zhibo/docs-baselines 向 main 开 Pull Request，Nuo 合并。

注意：只新建下面这一个文件，不要改动其他任何文件，也不要直接推送到 main。

## 要新建的文件：docs/BASELINES.md

先复制下面的模板，再把每行的论文标题、会议或 arXiv 编号、链接补全（参考提案和海报的参考文献）：

```markdown
# Baselines

| Method | File | Paper | Venue / arXiv | Link |
|---|---|---|---|---|
| FastV | `baselines/fastv.py` | | | |
| SparseVLM | `baselines/sparsevlm.py` | | ICML 2025 | |
| FEATHER | `baselines/feather.py` | | | |
| HAWK | `baselines/hawk.py` | | | |
| VLM-Pruner | `baselines/vlm_pruner.py` | | | |

All baselines keep exactly round(rN) visual tokens; the adaptation to
Qwen2.5-VL is described in the docstring of each file.
```
