# TODO（Zhibo）：新增 docs/BASELINES.md

## 步骤（网页上操作，约 5 分钟，不需要 git）

仓库是公开的，不需要邀请；GitHub 会自动帮你 fork。

1. 登录你自己的 GitHub 账号，打开 https://github.com/KeepNuo03/expression-token-pruning （停留在 main 分支）。
2. 点 **Add file → Create new file**，文件名填 `docs/BASELINES.md`（输入 `docs/` 会自动变成文件夹）。
3. 把下面的内容粘贴进去。
4. 点 **Commit changes…** → **Propose changes** → **Create pull request**。
5. Nuo 合并后，你就会出现在 Contributors 列表里。

注意：只新建这一个文件，不要改动其他文件。本 TODO 只是说明，不用管它。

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
