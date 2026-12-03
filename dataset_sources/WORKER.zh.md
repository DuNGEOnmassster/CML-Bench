# 持续处理与 10M 目标

这个后台进程把已经采集、经过来源审计、进入白名单的本地文学原文拆成研究片段。目标 `10,000,000` 的单位是 **validated research segments**：正文提取、字符质量、长度和全局精确去重通过的源文片段；它不代表一千万部作品，也不代表人工标注完成的情绪样本。`benchmark_ready_segments` 独立显示为 0，只有另一个完成权利、作品身份、近重复、划分泄漏和标注审核的正式发布流程可以认证这一指标。

默认接收 Gutenberg、Soranoha、已审计的 DraCor 开放许可语料与 ELTeC 小说，并接收经过额外门槛的 TextGrid 文学候选、DTA DiBiLit/Neuer Deutscher Novellenschatz，以及 Perseus 戏剧候选。书目类别必须是 `novel`、`prose_fiction`、`stage_play` 或 `screenplay`，`metadata_basis` 必须为 `audited_manifest`。Common Pile 的 Bronze OCR、未知类别、未知许可、限制商业用途的语料不会自动入队。白名单记录访问依据和来源证据；它不改变逐项权利审核状态。

新增四个来源必须保留采集清单中的逐文件 SHA-256。TextGrid 的作者级 XML 还必须提供 `unit_xml_id`，每次只提取清单指定的单个 TEI 正文，作者文件不能冒充单部作品；`worker_category` 额外要求明确小说、戏剧或叙事类别，诗歌、布道、理论文章和片断不会仅因存在 `sp` 而入队。DTA 使用官方类别目录和70篇小说集的来源说明，仅纳入 drama、erzaehlungen、roman、fabel、sagen_maerchen，NSchatz 的 corrected OCR 质量身份单独保留。Perseus 额外限定埃斯库罗斯、索福克勒斯、欧里庇得斯、阿里斯托芬、普劳图斯、泰伦斯及塞内卡悲剧的 CTS 作者集合，并要求清单有戏剧结构标记、逐篇 TEI header 明示 CC BY-SA 4.0；历史著作中的引语和哲学对话不会仅凭 `sp` 入队，仓库默认许可也不足以替代逐项证据。这里的类别是研究候选，仍需作品完整性与细粒度体裁审核。所有这些资产依旧处于研究处理状态，`release_ready=false`。

TextGrid 作者文件超过 30MB 时，不提高 worker 的资产上限。可用 `python3 -m dataset_sources.textgrid_units 'source_member:xml_id'` 对每批最多十个明确指定、已审计的文学单元生成单篇 XML：先核验官方 ZIP、来源 manifest 和作者文件的 SHA-256，再验证 `work:yes`、篇名、集合路径、单一正文和单篇许可证据，序列化前后正文必须相同。`textgrid-work-units.jsonl` 保留完整派生链，catalog 使用原有 provider 单元 ID，bootstrap 将证据一并传入队列；不创造新的独立作品身份。2026-11-07 首批仅接入《Egmont》《Iphigenie auf Tauris》《Torquato Tasso》三个版本，临时数据库得到 202 个来源内合格片段，其中 105 个与现有全局片段重复；97 只是当时的潜在净增，实际计数以生产 worker 的全局去重结果为准。

Standard Ebooks 使用独立的 `standardebooks_opf_spine` 多文件协议进入研究队列。来源单位是一部 commit-pinned 官方电子书仓库快照，而不是单个章节：队列记录 repo commit、完整保存树哈希、OPF/许可证哈希和每个保存文件的 SHA-256；处理前重新验证完整保存树。正文严格按 OPF 的 linear spine 顺序读取 XHTML，仅接收 body 的 `epub:type` **恰为** `bodymatter z3998:fiction` 的叙事正文；frontmatter/backmatter、封面、版权页、目录、索引、注释和出版信息不进入片段。

类别门槛来自 commit-pinned OPF 的 `schema:genre`，必须有 Fiction、Science Fiction、Fantasy、Mystery、Adventure 或 Horror，同时不能含 Drama、Poetry、Nonfiction、Philosophy、Memoir、Autobiography、Travel 等排除类别。若同一部书的 reading-order 出现无类型、non-fiction 或 drama 的 bodymatter，整部书拒绝，不能跳过可疑章节后宣称“完整正文”。当前本地 1,541 个完整快照中，严格规则接收 1,065 个叙事版本，451 个因非叙事体裁拒绝，25 个因正文类型混合/含糊拒绝；这是一组 provider edition，不等于去重后的独立文学作品。

Standard Ebooks 的权利状态仍是 `open_corpus_underlying_review_pending`：上游声明原始文本/图像相信在美国公版、制作贡献以 CC0 贡献，但其他司法辖区仍需逐项复核。因此这些记录一律 `release_ready=false`，不会增加 `benchmark_ready_segments`。本地严格审计估算得到约 6.33 亿规范化正文字、296,439 个通过当前 500–2,400 字符与质量规则的唯一候选片段；这是加入全局语料前的来源内估算，最终全局精确去重计数可能更低。

## 首次运行

在仓库根目录执行：

```sh
python3 -m dataset_sources.explorer_data.build_catalog
python3 -m dataset_sources.worker_bootstrap
python3 -m dataset_sources.worker once
python3 -m dataset_sources.worker status
```

`worker_bootstrap` 从本地 `catalog.sqlite` 生成 `dataset_sources/work/pipeline/queue.jsonl`。已有审计文件 SHA-256 会保留；没有逐文件 SHA 的来源会明确记录 `hash_assurance=local_snapshot_after_acquisition_audit`。后者是本地处理基线，不能被误写为独立验证的上游加密签名。

前台持续运行：

```sh
python3 -m dataset_sources.worker run --until-target
```

每 6 小时执行一次本地 `catalog refresh → bootstrap queue → 幂等入队`，两次刷新之间连续处理待办。达到目标后完成当前原文的事务并成功退出，因此可能略高于目标；待办耗尽时每分钟检查状态，等待后续审计通过的资产。当前本地高质量语料能产生多少合格片段取决于正文长度和去重结果，代码不会通过重叠窗口或降低阈值保证凑到 10M。

这个进程不从网络发现或自动授权新来源。新增原文应先通过独立的官方接口/指定镜像采集与来源、许可、格式审计，进入本地 catalog 后再由后台吸收。反复执行现有 `acquire fetch` 不会把固定快照变成新版；新版资产应具有新的版本身份和审计记录。

## macOS 后台部署

先生成可检查的 LaunchAgent 文件，随后显式安装到当前用户：

```sh
python3 -m dataset_sources.worker_service render
python3 -m dataset_sources.worker_service install
python3 -m dataset_sources.worker_service status
```

生成的文件位于 `dataset_sources/work/pipeline/org.cmlbench.corpus-worker.plist`。安装目标为当前用户的 `Library/LaunchAgents/org.cmlbench.corpus-worker.plist`；不安装 root 服务。使用调用该命令的 Python 绝对路径，不依赖 shell 初始化或环境变量。进程异常退出后由 launchd 以至少 60 秒间隔重启；成功达到目标后保持退出。用户登录时启动，电脑睡眠和关机期间不会继续运行，唤醒或下次登录后继续。

```sh
python3 -m dataset_sources.worker_service stop
python3 -m dataset_sources.worker_service start
python3 -m dataset_sources.worker_service uninstall
```

卸载只移除这个仓库自己的 LaunchAgent 注册与 plist，保留全文、数据库和日志。调整目标后可用 `start` 再次启动。代码导入、`render` 和单次验证均不会安装系统服务。

## 状态、数据与质量规则

- `dataset_sources/work/pipeline/segments.sqlite3`：SQLite WAL 数据库。原文版本、非重叠片段、来源链接、重试状态、拒绝原因和事件日志保存在事务中。
- `dataset_sources/work/pipeline/status.json`：原子更新的进程状态。
- `dataset_sources/work/corpus/explorer/segment-stats.json`：供信息站读取的计数，每约 30 秒发布一次，并在退出时强制刷新。包含总量、进度、每来源独立片段数量与每篇处理结果。来源间相同片段可分别出现在各来源计数中；全局计数只加一次，不能直接相加各来源得到全局值。
- `refresh-status.json`：本地目录刷新状态及下次重试时间；`launchd.stdout.log` 和 `launchd.stderr.log` 为运行输出。

默认片段为 500–2400 字符。短段可与后续相邻正文合并，长段按句末或空白边界拆分，保存规范化正文块的定位符和起止偏移。文本不改写；普通 TXT 剧本不推断角色或对白结构。Gutenberg 必须具有起止标记，包装文本不进入片段。XML 的 DTD/entity 声明拒绝解析，注释、页眉与角色表按明确规则排除。

质量规则拒绝替换字符、控制字符、字母比例过低和字符多样性过低的片段。SHA-256 指纹基于 NFKC、空白规范化和 casefold 的片段，用于全局精确去重；它不能替代近重复、跨语言版本和文学作品身份审核。研究池中保留原始 `rights_status`，不自动填入权利批准信息。

配置见 `worker.config.json`：默认磁盘至少保留 15GB，片段数据库上限 80GB，每批 25 篇。配额触发时停在 `quota_paused`，保留断点。并发写入由文件锁拒绝；中断或异常的当前事务回滚，完成的记录不会重新计数。I/O 错误指数退避，至多重试 5 次；散列不符、格式错误和质量失败直接进入拒绝清单。

队列以 `record_id` 表示固定版本。相同 ID 和相同资产散列重复入队不会重复处理；相同 ID 的散列改变会被拒绝并要求新版本 ID。队列更新是逻辑追加到数据库，已验收资产不会被静默替换。

测试：`python3 -m unittest dataset_sources.tests.test_worker -v`。

## 中文路线与固定维基文库修订

使用`python3 -m dataset_sources.routing next`读取中文/中文/其他语言轮次；审计完成后以
唯一run-id及证据报告记录`complete`，详见ROADMAP。保持现有12小时自动化，不新建调度。

`python3 -m dataset_sources.wikisource fetch 审计计划.json --root 临时仓库`
只接受明确审计过的完整文学单元，保存固定作品/Index/Page修订并离线派生TEI。
`verify 快照相对路径 --root 临时仓库`可不联网重放；`fetch --register`仅在临时E2E、
相关和全量测试通过后用于登记正式receipt。默认fetch不登记catalog、不改生产队列。
每批最多10个明确计划，首批限3个。拒收和部分采集证据写入wikisource-candidates。

审计计划字段及严格解析规则见`wikisource.py`的`validate_plan`与`derive`，测试夹具仅为
临时合成数据，不能当作生产审计。每篇必须填写作品身份、版本、类别、完整边界、底本扫描、
原作/版本权利证据、署名、复核者与时间、跨来源身份复核；不凭一个accepted字段代替证据。
所有Page正文等级必须为3/4，页序与主作品直接transclusion精确对应，不允许删掉困难页面。
当前不支持模板、onlyinclude、section和局部页范围，发现即整篇拒收待扩展解析。

worker处理前重新核验整个保存快照、重建派生TEI并比对字节；源页revision URL和raw字符
区间进入片段定位符。仅复用现有tei_source_span协议，无新增route或SQLite表迁移。
新代码/allowlist需在事务完成后安全重启现有worker加载，不能只更新磁盘文件便声称生效。

`segment-stats.json`新增`per_language`及统计说明，旧字段保持兼容：records是版本记录数，
processed_records是已完成版本数，valid_segment_links可跨版本/语言重复，
unique_segments_first_seen仅将新增全局片段归属该记录主语言，不是检测出的中文独立作品数。

中文Gutenberg库存可复现检查：
`python3 -m dataset_sources.chinese_audit --candidates dataset_sources/work/survey-final/candidates.jsonl --out 审计报告.json`。
可增加`--catalog 已下载的官方pg_catalog.csv`输出尚未选入的中文文学候选；只核验元数据与
原始资产、包装边界，绝不自动入队、拆卷计作品或将完整性待审改成已批准。无新目录快照时
增量为null而非0，网络故障必须显式记录。2026-11-19本轮官方CSV返回503，未宣称目录无增量。


2026-11-26 解析版本 `zh-wikisource-proofread-v2-wrappers`：按明确标签边界读取相邻页首
`noinclude` 区和单一页尾区，保留正文连续原始字符区间；内部/嵌套/畸形排除区拒收。
真实《藥》319页回归不再误判为空页，完整13页仍因模板拒收。模板展开、局部页范围及
权利审核规则未扩展，旧v1 manifest 不自动升级，须重新审计派生。

## 固定中文版本的批量入库

2026-12-02 的入库收据分别对应 Gutenberg 补录、Kanripo、Shiqu，以及开源古籍的三个版本清单。逐版 SHA、片段净增、已知残本、撤出统计的两份同名文本和后续书目筛选均可在 [本次验收报告](reports/chinese-corpus-expansion-2026-12-02.json) 查阅。固定版本已入库后可重复导入，新增量为零。

开源古籍的 `python3 -m dataset_sources.openguji_inventory` 读取固定上游 Git 树并将逐版许可、来源和章节库存写入本地。首次书目匹配与逐版本审查证据在 `work/open-source-candidate-review/`。对已审核的快照运行 `python3 -m dataset_sources.openguji_fiction`，然后分别带 `--bibliography` 和 `--reviewed` 运行，可独立重建三份清单。每个已使用的版本标识绑定已有文件的字节 SHA。内容有修订时分配新的版本标识，保留原文件及收据。

在仓库根目录将新审核的中文版本送入已有 worker：

```sh
python3 -m dataset_sources.explorer_data.build_catalog
python3 -m dataset_sources.worker_bootstrap --language zh --out dataset_sources/work/pipeline/imports/literary-zh-reviewed.jsonl
python3 -m dataset_sources.worker enqueue dataset_sources/work/pipeline/imports/literary-zh-reviewed.jsonl
python3 -m dataset_sources.worker status
```

这组命令可以与正在等待候选的本地 worker 配合。完成时检查 SQLite 及 `work/corpus/explorer/segment-stats.json` 的计数，再同步网页。发现某份电子底本与书目同名异书时，在带原始 SHA 的版本排除表中保留证据。`python3 -m dataset_sources.openguji_corrections` 可重复应用已审核的两项纠正，核对受影响的关联并保存可恢复的原状态。
