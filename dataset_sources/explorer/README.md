# CML Literary Atlas

文学原文目录支持全库分页、按版本 ID / 题名 / 作者检索，并可筛选来源、主语言和体裁。每条记录保留提供方版本身份和来源链接。有效研究片段数来自生产 worker 的质量检查与去重结果。正文阅读授权、研究片段计数和 benchmark 发布状态分别记录。

## 更新站点数据

在 repository 下完成新文献的采集、catalog 更新和 worker 入库后，同步静态站点：

```bash
cd dataset_sources/explorer
npm run sync-data -- --audience public
npm run build
npm run preview
```

同步程序读取同一工作区的 catalog.sqlite、segment-stats.json、生产 worker 数据库和获准版本原件。它导出全部目录 ID、公开元数据、分面、逐版本的已验证片段数和来源链接。每个索引分片使用内容哈希命名。未处理的片段数保持未知。浏览器按需解压对应的索引和单篇阅读数据。

公开版本按来源、版本和权利证据筛选可托管的中文正文，附有署名、原版来源、许可和变更说明。其余版本只提供目录与提供方链接。每个研究片段的定位都在导出时用 worker 的 SHA-256 校验。阅读器同时提供启发式情绪选段和有效研究片段，采集规模只采用后者。网络端无需运行数据库或连接本机。

选段链接支持 `?record=版本ID&excerpt=序号`，研究片段支持 `?record=版本ID&segment=序号`，序号从 1 开始。数据同步由新增文献触发。站点打包输入为 `dist/`。每次发布前先核对 `public/data/catalog/manifest.json` 中的 `audience`、`coverage` 和 `total`。

私有研究快照可单独以 `--audience private` 生成。私有快照包含额外的研究阅读素材，只可交付给既有私有受众。返回公开发布流程时，重新执行 public 同步并重新构建。纯本地模式可在构建后运行 `python3 server.py`，默认地址为 http://127.0.0.1:8787/。

## 发布当前公开网页

临时站使用已经绑定的 Vercel 项目 `cml-literary-atlas-temp`。新版本确认可以匿名访问后，原 Atlas 的 Sites 地址通过固定源站提供同一份页面、目录和阅读数据。新数据在 Vercel 逐文件上传，部署成功后整站切换。已经发布的版本在上传过程中继续提供服务。

完成上述公开同步和 Vite 构建后，在 `repository/dataset_sources/explorer` 运行下面两条命令。镜像目录为本项目的 `sites/cml-literary-atlas-temp`，打包脚本会核对已绑定的项目 ID 和公开标记。

```bash
python3 scripts/stage_public_mirror.py ../../../sites/cml-literary-atlas-temp
vercel deploy --prebuilt --prod --yes --scope lucas-projects-a9e8b0a3 --cwd ../../../sites/cml-literary-atlas-temp
```

从未登录浏览器核对两个网址的 `/data/catalog/manifest.json` 与本地清单哈希，打开至少一个研究片段深链检查选段、原文、署名和许可。源站内容变更通过原网址即时读取。只有 Sites 转发逻辑变更时才需单独发布 Sites Worker，在绑定的 Sites 源码目录运行 `node scripts/build_sites_worker.mjs`。临时站的访问期限由站点所有者管理。
