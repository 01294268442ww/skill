# cegis-skill

失败优先的可执行技能合成（CEGIS 思想）+ 前缀重放证伪 + 零 LLM 执行日志归因的按需技能学习。完整方案见 [docs/spec.md](docs/spec.md)。

## 迭代策略

- **Stage 1**：先验证核心创新点 1（无正例全败破冰 + 原题前缀重放证伪），其余为极简基础底座（Eq. 1–6）。
- **Stage 2**：Stage 1 有效后，再叠加机会成本净效用 `U(s)`（Eq. 7），并与 `Vanilla-IB`（多跑几步）及无 `U(s)` 的 Stage 1 做双向对照。

## 环境（uv）

```bash
uv sync --python /opt/python-3.11/bin/python3.11   # 服务器: Ubuntu 18.04 / glibc 2.27 / 无 GPU
cp .env.example .env                                # 手动填写 DEEPSEEK_BASE_URL / DEEPSEEK_API_KEY 等
uv run pytest -q                                    # 冒烟测试 (0 次 API 调用)
```

- 默认走清华 PyPI 镜像（服务器访问 pypi.org 超时），torch 走官方 CPU 源。
- `.env`、`.venv/`、`runs/` 均被 `.gitignore` 忽略，切勿提交密钥。

## 目录

```text
cegis_skill/    核心代码 (config, embedder, ...)
tests/          单元与冒烟测试
docs/spec.md    最终方案文档
runs/           实验输出 (不入库)
```

基准环境（ALFWorld / AppWorld / WebShop / τ²-bench）的依赖待选定首个基准后，作为独立提交加入。
