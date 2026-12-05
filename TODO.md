# TODO（Zhibo）：新增 docs/BASELINES.md

## 步骤（网页上操作，约 5 分钟，不需要 git）

1. 在邮件或 https://github.com/notifications 里接受 Nuo 的协作者邀请。
2. 打开本分支：https://github.com/KeepNuo03/expression-token-pruning/tree/zhibo/docs-baselines
3. 点 **Add file → Create new file**，文件名填 `docs/BASELINES.md`（输入 `docs/` 会自动变成文件夹），粘贴下面的内容。
   点 **Commit changes…**，选 **Commit directly to the `zhibo/docs-baselines` branch**，确认提交。
4. 回到本分支，点开 `TODO.md`，点右上角 **…→ Delete file**，同样提交到本分支。
5. 页面顶部会出现 **Compare & pull request**，点它，目标选 `main`，点 **Create pull request**。
6. Nuo 合并后，你就会出现在 Contributors 列表里。

提交前确认 GitHub 设置里 Keep my email addresses private 不影响计数（网页提交默认算在你的账号名下）。
注意：只新建这一个文件并删除本 TODO，不要改动其他文件，也不要直接提交到 main。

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
