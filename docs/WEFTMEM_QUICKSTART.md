# WeftMem 快速启动（Windows + Docker Desktop）

5 分钟内在本机启动带 WeftMem 的 PipesHub 开发服务。

## 前置条件

- **Docker Desktop**（WSL2 后端），已启动
- **Git** 与 **Git Bash**
- 资源：Docker 分配 **≥ 8GB 内存**，磁盘预留 **≥ 20GB**
- 仓库位于 `E:\桌面\项目\DSH-try\`，含 `pipeshub-run`、`weftmem-dev`、`pipeshub-ai` 三个目录（路径不同请自行替换）
- **存储容器已启动**（MongoDB、Neo4j、Redis、Qdrant）

检查：

```powershell
docker ps --filter label=com.docker.compose.project=pipeshub-ai
```

若无任何输出，需先启动主 compose（见下）。

## 启动 WeftMem 应用服务

### 第一次：启动存储容器（如果还没有）

```powershell
cd E:\桌面\项目\DSH-try\pipeshub-run
docker compose -p pipeshub-ai up -d
```

等待 Neo4j、Redis、MongoDB、Qdrant 均显示 `healthy`（约 2 分钟）：

```powershell
docker ps --filter label=com.docker.compose.project=pipeshub-ai
```

### 其后每次：启动 WeftMem 应用

```powershell
cd E:\桌面\项目\DSH-try

docker compose -p pipeshub-ai `
  --env-file E:\桌面\项目\DSH-try\pipeshub-run\.env `
  -f weftmem-dev\docker-compose.weftmem-dev.yml `
  up -d --no-deps pipeshub-ai
```

或在 **Git Bash** 中：

```bash
cd /e/桌面/项目/DSH-try

docker compose -p pipeshub-ai \
  --env-file pipeshub-run/.env \
  -f weftmem-dev/docker-compose.weftmem-dev.yml \
  up -d --no-deps pipeshub-ai
```

等待容器达到 `healthy` 状态（约 1 分钟）。镜像 `weftmem-dev:latest` 若首次使用，需构建（约 11 分钟）。

## 三个访问地址

| 服务 | URL | 期望 |
|---|---|---|
| API | http://127.0.0.1:3000 | 状态 200 |
| 前端 | http://127.0.0.1:3001 | 可打开 |
| Query | http://127.0.0.1:8001 | 状态 200 |

快速检查：

```powershell
$urls = "http://127.0.0.1:3000","http://127.0.0.1:3001","http://127.0.0.1:8001"
$urls | ForEach-Object {
  try { "$_ -> $((Invoke-WebRequest $_ -UseBasicParsing -TimeoutSec 5).StatusCode)" }
  catch { "$_ -> FAIL" }
}
```

## 验证 WeftMem 已启用

1. **应用容器健康**：

   ```powershell
   docker ps --filter name=pipeshub-ai-pipeshub-ai-1
   ```

   状态应为 `Up ... (healthy)`。

2. **开关已打开**：

   ```powershell
   docker exec pipeshub-ai-pipeshub-ai-1 printenv PIPESHUB_ENABLE_WEFTMEM
   ```

   输出应为 `true`。

3. **端到端验证**：
   - 在 http://127.0.0.1:3001 打开前端，新建会话 A。
   - 告诉助手一条可识别的信息，如「我的项目名称是 Aurora」。
   - 结束会话 A，新建会话 B。
   - 询问「我的项目名称是什么？」。
   - 若能准确回答 `Aurora`，说明跨会话记忆工作正常。

## 在界面里看到记忆

- **召回卡片**：每次回答前，聊天里会出现一张「Recalled memory」卡片，列出这一轮取回的记忆（最多 20 条），与模型实际看到的内容一致。没有相关记忆时显示「No relevant memories」。
- **Memory 页**：侧边栏「Memory」（Beta）。只显示当前登录用户自己的记忆，分为原话（Said）、事实（Fact）、观测（Observation）；可按类型、说话人筛选和搜索，点一条看它的来源和衍生；右上角切到 Graph 看事实与观测的关系图。记忆开关关闭时页面显示「Memory is not turned on for this deployment.」。

## 开关

全部是应用容器的环境变量，未设置时取「默认」列；开发 compose 已把标 ✔ 的几项打开。

| 变量 | 取值 | 默认 | 开发 compose | 作用 |
|---|---|---|---|---|
| `PIPESHUB_ENABLE_WEFTMEM` | `true`/`false` | 关 | ✔ true | 总开关 |
| `PIPESHUB_WEFTMEM_STORE` | `memory` / `neo4j` | `memory` | ✔ neo4j | 记录存放处；`memory` 随进程消失 |
| `PIPESHUB_WEFTMEM_INDEX` | `lexical` / `dense` / `qdrant` | `lexical` | ✔ qdrant | 向量检索；`qdrant` 用产品的嵌入模型 |
| `PIPESHUB_WEFTMEM_EXTRACT` | `off` / `user` / `exchange` | `off` | ✔ user | 每轮结束后在后台读出事实；`user` 只读用户说的话，`exchange` 连助手回答一起读（会把文档内容记成用户的事实，慎用） |
| `PIPESHUB_WEFTMEM_CONSOLIDATE` | `on` / `off` | `off` | ✔ on | 把事实合并成观测；需要先开 EXTRACT，每批事实多一次模型调用 |
| `PIPESHUB_WEFTMEM_TEMPORAL` | `on` / `off` | `off` | ✔ on | 问题里有日期（「去年五月」「上周五」）时，另查落在该时间段的事实 |
| `PIPESHUB_WEFTMEM_GRAPH` | `on` / `off` | `off` | ✔ on | 沿共同提到的人和事，补充相关事实 |
| `PIPESHUB_WEFTMEM_SOURCE_TOKENS` | 整数 | `0` | ✔ 1000 | 在记忆便签下附上事实出自的原话，这个数是它的 token 预算 |
| `PIPESHUB_WEFTMEM_RERANK` | `on` / `off` | `off` | | 交叉编码器重排；会加载模型、增加延迟 |
| `PIPESHUB_WEFTMEM_COMBINED_SCORING` | `on` / `off` | `off` | | 重排分数叠加时效、时间和证据数加成 |
| `PIPESHUB_WEFTMEM_NOTE_TOKENS` | 整数 | `2000` | | 记忆便签的 token 预算 |
| `PIPESHUB_WEFTMEM_FACT_SHARE` | 0–1 | `0.6` | | 便签里事实最多占的份额，其余留给原话 |
| `PIPESHUB_WEFTMEM_RECALL_TIMEOUT_S` | 秒 | `3` | | 召回超过这个时间就放弃，本轮不带记忆 |

无效取值会回到默认并在日志里提示一次，不会让聊天失败。切换开关需要重启 query 服务（见下）。

**重启后的第一次召回**会先把该用户的原话和事实重新放进进程内的词法索引（`weftmem lexical index restored: N turns, M facts`），耗时与数据量成正比，1,300 条约 0.1 秒。

## 接口

只读，挂在 `/api/v1/weftmem`，需要 `conversation:read`。用户和组织取自登录令牌，参数里无法指定别人的记忆。

| 路径 | 内容 |
|---|---|
| `GET /stats` | 原话、事实、观测、实体的数量 |
| `GET /memories` | 分页列表；`type`（可重复）、`speaker`、`entity`、`q`、`status=all`、`limit`、`offset` |
| `GET /memories/{id}` | 一条记忆及其来源、衍生、历史版本 |
| `GET /entities` | 提到的人和事 |
| `GET /graph` | 关系图的节点与边 |

记忆开关关闭时这些路径返回 404。规范在 `backend/nodejs/apps/src/modules/api-docs/pipeshub-openapi.yaml` 的 `Memory` 标签下。

## 改了代码之后怎么让开发服务生效

Windows 一侧的改动会出现在容器里，但容器里的开发服务不一定自己重启：

| 改动 | 做法 |
|---|---|
| Python（`backend/python/app`） | `docker exec pipeshub-ai-pipeshub-ai-1 pkill -f "^python -m app.query_main"`，等 `http://127.0.0.1:8001/health` 返回 200（约 1 分钟） |
| Node（`backend/nodejs`） | 只杀 ts-node 会让 nodemon 停在 clean exit。要杀掉整条 nodemon 链，再 `docker exec -d -w /app/backend pipeshub-ai-pipeshub-ai-1 npm run dev`，约 1 分钟后 `http://127.0.0.1:3000/api/v1/health` 才恢复 |
| 前端（`frontend`） | 新增目录或文件时，dev server 不会发现；杀掉 `npm run dev` → `next dev` → `next-server` 这条链后重新 `docker exec -d -w /app/frontend -e PORT=3001 pipeshub-ai-pipeshub-ai-1 npm run dev`。注意不要杀 Node 后端自己的 `npm run dev` |

## 数据在哪里

记忆存在 Neo4j（节点标签 `WeftmemTurn`、`WeftmemFact`、`WeftmemEntity`、`WeftmemIngestJob`）和 Qdrant（向量）里，数据卷不会因为重启容器而丢失。

- 抽取任务会先记成 `WeftmemIngestJob`，容器重启后未完成的会被重放，失败最多重试 3 次，重试由下一次召回或写入触发。
- 开启 EXTRACT 之前存下的原话没有事实；可用 `engine.backfill_turns` 补抽（开发脚本 `weftmem-dev/backfill.py`）。

## 常见问题

| 现象 | 排查 / 解决 |
|---|---|
| Docker 无响应 | 启动 Docker Desktop，等到状态为 Running |
| 存储容器不存在或异常 | 在 `pipeshub-run` 目录执行 `docker compose -p pipeshub-ai ps` 查看；异常时先 `docker compose -p pipeshub-ai down`，再 `docker compose -p pipeshub-ai up -d`（数据在命名卷中，不会丢失） |
| 应用容器一直 `starting`，不到 `healthy` | `docker logs -f pipeshub-ai-pipeshub-ai-1` 查看启动日志，确认数据库连接正常；首次启动需 2–5 分钟 |
| 端口被占用 | `netstat -ano \| findstr :3000` 找到进程并停掉，或更改 docker-compose.weftmem-dev.yml 中的端口 |
| `printenv PIPESHUB_ENABLE_WEFTMEM` 返回空或 `false` | 检查 docker-compose.weftmem-dev.yml 中是否有 `PIPESHUB_ENABLE_WEFTMEM=true`；未修改则重新启动容器 |
| 内存不足（OOM kill） | Docker Desktop 设置中提高内存分配至 8GB 以上 |
| 中文搜索无结果 | 已知上游 SQLite CJK 问题，修复见分支 `fix/sqlite-memory-cjk` |

## 停止与日志

```powershell
# 只停止应用容器（保留存储容器）
docker compose -p pipeshub-ai -f weftmem-dev\docker-compose.weftmem-dev.yml stop pipeshub-ai

# 实时日志
docker logs -f pipeshub-ai-pipeshub-ai-1

# 完整停止（包括存储容器，数据卷保留）
cd E:\桌面\项目\DSH-try\pipeshub-run
docker compose -p pipeshub-ai down
```
