# 无审查 AI 聊天机器人（Telegram）

本地小模型版：脚本自己下载 llama.cpp + Qwen2.5-3B abliterated（无审查，中文好，
约 2 GB），在托管机上本地推理，再接 Telegram 机器人。完全免费，不限量，
代价是纯 CPU 推理慢（一条回复十几秒到一分钟）。

也可以改走接口模式：把 api_config.txt 里 LOCAL_MODEL 改 0，BASE_URL / API_KEY /
MODEL 填任何 OpenAI 兼容接口（HF Space 的 /v1、OpenRouter 等）。

## 部署（Altare 一类 Python 托管，和羊毛雷达同样的流程）

1. 应用启动设置里把主文件（PY_FILE）改成 `ai_bot.py`
2. 上传 `ai_bot.py` 到应用根目录
3. 新建 `bot_token.txt`，内容只有 BotFather 给的 token 一行
4. 启动。第一次启动会自动下载 llama.cpp 和模型（约 2 GB），
   日志里看到“本地模型已就绪”“机器人已启动”就是好了
5. 在 Telegram 里给机器人发 `/start` 登记主人，之后直接发消息聊天；
   `/new` 清空上下文

## 说明

- 主人锁：第一个 /start 的人是主人，其他人发消息会被拒绝，不烧你的资源
- 上下文保存在 history.json，重启不丢
- 模型文件 model.gguf 和 llama/ 目录是第一次启动时自动下载生成的，不用手动传
