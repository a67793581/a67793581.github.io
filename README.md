# Carlo Blog

个人博客，基于 [Jekyll](https://jekyllrb.com/) 搭建，主题修改自 [Hux](https://github.com/Huxpro/huxpro.github.io) 与 [qiubaiying.github.io](https://github.com/qiubaiying/qiubaiying.github.io)。

线上地址：<https://a67793581.github.io/>

## 技术栈

- **静态站点**：Jekyll 4.4 + `jekyll-paginate`（`Gemfile` / `Gemfile.lock` 锁定版本）
- **样式**：Less 源码在 `less/`，编译产物为 `css/hux-blog.css` 与 `css/hux-blog.min.css`
- **脚本**：`js/hux-blog.js` 经 esbuild 压缩为 `js/hux-blog.min.js`
- **前端依赖**：jQuery 3.8.0、Bootstrap 3.4.1、Font Awesome 4.7.0、AnchorJS 5.0.0、Gitalk 1.8.0 全部本地化（`js/`、`css/`、`fonts/`），运行时不依赖第三方 CDN
- **CI**：GitHub Actions（`.github/workflows/build.yml`）负责构建与链接检查

## 目录结构

```
_posts/            文章（Markdown，修改文章时只改这里）
_layouts/          页面布局（default / page / post / keynote）
_includes/         head、nav、footer 等公共片段
less/              主题 Less 源码
css/ js/ fonts/    样式、脚本、字体（含本地化的第三方库与构建产物）
img/ pwa/         图片与 PWA 资源
_config.yml        站点配置
feed.xml           RSS 订阅
sitemap.xml       站点地图
robots.txt         爬虫规则
sw.js              Service Worker
scripts/           开发脚本（vendor 同步、内部链接检查）
```

## 本地开发

### 环境要求

- Ruby 3.4（见 `.ruby-version`，推荐用 rbenv / mise / Homebrew 安装）
- Bundler（Ruby 自带）
- Node.js 20+ 与 npm

### 安装依赖

```bash
bundle install     # 安装 Jekyll 等 Ruby 依赖（默认安装到 vendor/bundle）
npm ci             # 安装 Less、esbuild 以及本地化前端库的源包
```

### 构建与预览

```bash
# 仅构建静态站点
bundle exec jekyll build

# 启动本地预览（http://127.0.0.1:4000/）
bundle exec jekyll serve

# 修改 less/ 或 js/hux-blog.js 后重新生成 css/js 产物
npm run build:assets

# 一步完成资源构建 + Jekyll 构建
npm run build
```

`_site/` 为构建输出目录，已被 `.gitignore` 忽略。`css/hux-blog*.css` 与 `js/hux-blog.min.js` 是提交到仓库的构建产物，修改 `less/` 或 `js/hux-blog.js` 后请运行 `npm run build:assets` 并一起提交。

### 升级第三方前端库

第三方库版本固定在 `package.json` / `package-lock.json` 中。升级版本后运行：

```bash
npm install
npm run vendor     # 将 node_modules 中的发行文件复制到 js/、css/、fonts/
```

### 校验

```bash
npm run check:links   # 检查 _site 中所有内部链接与资源引用
```

## 撰写文章

文章放在 `_posts/`，文件名格式为 `YYYY-MM-DD-标题.md`：

```yaml
---
layout:     post
title:      文章标题
subtitle:   副标题
date:       2026-12-26
author:     Carlo
header-img: img/post-bg-default.jpg
catalog:    true
tags:
    - 标签
---

正文……
```

URL 规则由 `_config.yml` 的 `permalink: pretty` 决定：`/:categories/:year/:month/:day/:title/`。

## 配置说明

- **站点信息 / 社交账号 / 友情链接**：`_config.yml`
- **评论**：Gitalk（`_config.yml` 的 `gitalk` 段，`enable: true` 开启）。`clientSecret` 会出现在静态页面中，这是 Gitalk 的既有机制，请勿在此仓库中放置其他敏感凭据。Disqus 仍保留模板支持，配置 `disqus_username` 即可启用。
- **统计**：
  - 百度统计：`ba_track_id`
  - Google Analytics：Universal Analytics（`UA-*`）已于 2023 年停止处理数据，模板不再加载旧版 `analytics.js`。如需继续使用，请在 `_config.yml` 中填写 GA4 的 `G-XXXXXXXXXX` 到 `ga4_track_id`（或替换 `ga_track_id`），模板会自动加载 `gtag.js`。
- **PWA**：`pwa/manifest.json` + `sw.js`。修改缓存策略或发布不兼容更新时，请同步提升 `sw.js` 中的 `VERSION`，旧缓存会在激活时自动清理。
- **SEO**：`_includes/head.html` 输出 canonical、Open Graph、Twitter Card、RSS 自动发现等标签；`sitemap.xml` 与 `robots.txt` 由 Jekyll 模板生成。

## 部署

当前仓库的远端为 Gitee（`origin` = `gitee.com:a67793581_admin/a67793581.github.io.git`），由 **Gitee Pages** 直接从 `master` 分支构建发布：

```bash
git push origin master
```

GitHub Actions 的 `Build` 工作流会在推送到 `master` 以及 Pull Request 时运行，执行 `bundle exec jekyll build`、资源一致性检查和内部链接检查。由于唯一远端是 Gitee，工作流默认只做构建校验；如果以后迁移或镜像到 GitHub，可在仓库设置中把 Pages 来源切换为 GitHub Actions，并按 `.github/workflows/build.yml` 末尾的注释添加 `actions/deploy-pages` 部署任务。

## 致谢

1. 主题 fork 自 [Hux](https://github.com/Huxpro/huxpro.github.io) 与 [qiubaiying.github.io](https://github.com/qiubaiying/qiubaiying.github.io)，感谢原作者。
2. 感谢 Jekyll、Bootstrap、Font Awesome、AnchorJS、Gitalk 等开源项目。

## License

遵循 MIT 许可证，详见 [LICENSE](LICENSE)。
