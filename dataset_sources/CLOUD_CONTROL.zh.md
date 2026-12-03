# CML-Bench 云端与手机端操控指南（Codex Cloud + 微信云端工作室）

本文档用于把本地 CML-Bench 语料扩建任务无缝拓展到云端，支持你在手机上通过 **ChatGPT App（Codex Cloud）** 或 **微信（Sweety 云端工作室）** 直接查看进度、扩展语料来源、运行验证并提交代码变更。

## 为什么云端与本机要分工？

- 本机存有 86 GB 原始语料与 30 GB 生产去重 SQLite（`dataset_sources/work/`，已被 `.gitignore` 排除），适合做全量去重入库与静态公开站发布。
- 云端（ChatGPT Codex Cloud 容器 / GCP `e2-micro` 1 GiB 内存、30 GB 磁盘）负责**轻量、可随时随地手机触发的工作流**：
  1. 实时查询公开 Atlas 最新片段进度与距 10M 缺口；
  2. 扩展/审定新的简体中文、繁体中文或外语合规文学采集器（如 `scp_cn_fiction.py`、`zh_wikisource_editions.py`、`tcp_literary.py`）；
  3. 在云端执行官方 API 采集、离线 SHA-256 校验、隔离临时 SQLite E2E 验证与全量单测；
  4. 生成审计报告与新批次代码清单，推送到 GitHub 分支 `codex/general-literary-dataset-sources` 供本机一键合并入生产 worker 并刷新公开站。

---

## 入口一：ChatGPT 手机 App · Codex 云端（推荐）

仓库已推送至 `DuNGEOnmassster/CML-Bench` 分支 `codex/general-literary-dataset-sources`。在手机 ChatGPT App 打开 **Codex**，选择该仓库与分支后，直接发下面的一句话指令即可：

- **查最新进度**：
  > 运行 `python3 -m dataset_sources.cloud_ops status`，告诉我全库总片段、中文片段、公开中文版本数和离 10M 还差多少。
- **扩充更多原生简体中文小说（SCP-CN CC BY-SA 3.0）**：
  > 降低评分门槛或翻页，用 `dataset_sources/scp_cn_fiction.py` 新增一批原生简体中文原创故事（例如 `--min-rating 15 --limit 500`），跑隔离 E2E 和全量单测，不要做繁简转换，把新批次参数和审计报告提交到当前分支。
- **扩充更多中文舞台剧 / 全球公版长篇小说（维基文库）**：
  > 读取 `dataset_sources/reports/chinese-expansion-queue-2026-12-03.json`，挑下一批未收录的元杂剧、明代《六十種曲》或晚清/明清全球公版小说加入 `dataset_sources/zh_wikisource_editions.py`（注意严格排除 1956–1975 逝世作家），跑离线验证、隔离 E2E 和全量单测后提交。
- **扩展新来源 / 审计权利**：
  > 调研并核实某个新开放许可中文小说/剧本来源的真实底层版权与 API，先写审计报告与单元测试，未清权不入白名单。

---

## 入口二：微信 · Sweety 云端工作室（GCP `sweety-wechat-agent`）

由于云端 VM 仅 1 GiB 内存 + 30 GB 系统盘，切勿把本机 86 GB `work/` 复制上云。首次在微信操控前，直接给你的 Sweety 微信机器人发这一句完成初始化：

> 请在 `/srv/sweety/workspace/cml-bench` 克隆 `https://github.com/DuNGEOnmassster/CML-Bench.git` 的 `codex/general-literary-dataset-sources` 分支（如已存在则 `git pull`），然后运行 `python3 -m dataset_sources.cloud_ops status` 和 `python3 -m dataset_sources.cloud_ops verify` 汇报结果。

初始化后，以后在手机微信随时发：
- `查一下 CML 最新进度`
- `在 cml-bench 里运行 expand-zh-simplified --min-rating 18 --limit 100 并汇报 E2E 结果`
- `帮我把 cml-bench 里的中文 Batch 2 再挑 10 部元杂剧加进 zh_wikisource_editions.py 并跑完测试`

*(注意：微信与 ChatGPT 私人插件 MCP 共用 `/srv/sweety/workspace`，请避免两端同时修改 `cml-bench` 同一目录。)*

---

## 本机一键承接云端更新

当你通过手机在云端提交了新代码或新批次清单，回到本机（或由本机定时任务自动执行）只需：

```bash
cd /Users/niuniuniu/AutoResearch/Submission/CML-Bench/repository
git pull
python3 -m dataset_sources.cloud_ops verify
# 执行新增采集器 -> build_catalog -> worker_bootstrap -> worker enqueue -> 同步发布 Atlas 公开站
```
