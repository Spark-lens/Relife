# 持仓看板本地备份与回退

## 本次备份

- 位置为 `.relife-backups/before-portfolio-20261217-200344/`，时间为 2026-12-17 20:03（Asia/Shanghai）。
- `relife-before-portfolio-20261217-200344.tar.gz` 含实施前的脚本、测试、文档、看板页面、账本、行情缓存、原始流水及导出文件。压缩包约 3.4 MiB，包含当时尚未提交的文件和改动。
- `HEAD.txt` 记录当时的提交，`git-status.txt` 记录当时的文件状态，`tracked-worktree.patch` 保存相对该提交的已跟踪文件变更，包含当时的删除记录。`SHA256SUMS` 用于校验这些文件。
- 备份包含账户数据，存放在本地 Git 忽略目录。整目录清理前先单独保存备份。

## 直接对比新旧页面

在项目里的 `portfolio/` 并排打开 [旧版页面](../../portfolio/index.before-20261217.html) 和 [新版页面](../../portfolio/index.html)。旧版页面是从归档中原样提取的，图表沿用当时的 CDN 依赖。两个页面均为本地文件。

## 先在独立目录试恢复

在 Relife 根目录执行。下列命令创建独立恢复目录，原工作区仍可继续使用。

```bash
backup_dir="$PWD/.relife-backups/before-portfolio-20261217-200344"
(cd "$backup_dir" && sha256sum -c SHA256SUMS)
restore_dir=$(mktemp -d /tmp/relife-restore.XXXXXX)
tar -xzf "$backup_dir/relife-before-portfolio-20261217-200344.tar.gz" -C "$restore_dir"
printf '%s\n' "$restore_dir"
cd "$restore_dir"
/home/relife/miniforge3/envs/istorm_rag_gpu/bin/python -B scripts/portfolio_refresh.py --no-fetch --dry-run
```

可直接打开恢复目录的 `portfolio/index.html`，或从该目录运行旧版脚本。旧版单页的图表仍使用备份时的依赖方式。

## 需要恢复到现有工作区时

1. 先把当前工作区另存一份，特别是备份之后新增的券商流水、账本和导出文件。
2. 从独立恢复目录选择需要恢复的旧文件。只回退看板程序时，先恢复 `scripts/portfolio_refresh.py` 和 `portfolio/index.html`。若同时回退同步逻辑，核对 `scripts/tradingview_sync.py`、`scripts/wealthfolio_export.py` 及对应测试。恢复 `.gitignore` 时保留 `/.relife-backups/` 忽略规则。
3. 若需要按原数据重现旧版结果，在独立恢复目录运行。把旧 `data/state/sync_state.json` 覆盖到正在使用的工作区，会把同步基线退回到备份日期，需同时核对备份后的原始流水和导出状态。
4. 对照 `git-status.txt` 和 `tracked-worktree.patch` 确认要恢复的状态。解包只恢复归档中的文件，实施后新增的文件应按需要单独移走。回退后先运行 `--help` 和 `--dry-run`。

如果后来已经部署 GitHub Pages，本地还原与线上部署是两个步骤。线上回退时，从最后一次验证过的发布版本重新部署静态站点，并检查分红页的原有链接和仓位占比页的日期。
