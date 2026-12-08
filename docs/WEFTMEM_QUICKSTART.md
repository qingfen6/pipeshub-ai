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
