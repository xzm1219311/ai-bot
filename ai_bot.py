#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
无审查 AI 聊天机器人（Telegram）

两种跑法，改 api_config.txt 一行切换：
  A. 本地模式（默认，完全免费）：脚本自己下载 llama.cpp 和一个
     无审查模型（Qwen2.5-3B abliterated，中文好，约 2 GB），
     在本机起推理服务，机器人和模型同机跑。纯 CPU，速度慢但不限量。
  B. 接口模式：BASE_URL 填任何 OpenAI 兼容接口（HF Space 的 /v1、
     OpenRouter 等），API_KEY / MODEL 按对方要求填。

凭据文件（同目录，绝不写进代码）：
  - bot_token.txt : BotFather 给的 token
  - api_config.txt: 可选，KEY=VALUE 每行一个：
        LOCAL_MODEL=1            # 1 本地模式（默认），0 接口模式
        BASE_URL=http://127.0.0.1:8080/v1
        API_KEY=
        MODEL=local

主人锁：第一个发 /start 的人登记为主人，其他人发消息只会收到
“私人机器人”提示，不消耗你的额度。
命令：/start 登记/唤醒，/new 清空上下文，/help 说明。

纯 Python 标准库，无第三方依赖。
"""

import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BOT_TOKEN_FILE = os.path.join(BASE_DIR, "bot_token.txt")
CONFIG_FILE = os.path.join(BASE_DIR, "api_config.txt")
OWNER_FILE = os.path.join(BASE_DIR, "owner.txt")
HISTORY_FILE = os.path.join(BASE_DIR, "history.json")
MODEL_FILE = os.path.join(BASE_DIR, "model.gguf")
LLAMA_DIR = os.path.join(BASE_DIR, "llama")
LLAMA_BIN = os.path.join(LLAMA_DIR, "llama-server")

CST = timezone(timedelta(hours=8))
HTTP_TIMEOUT = 30
GEN_TIMEOUT = 600  # 本地 CPU 推理慢，生成超时给足
HISTORY_CAP = 24   # 每人保留的上下文条数（user+assistant 合计）
UA = "ai-bot/1.0 (+personal)"

MODEL_URL = ("https://huggingface.co/mradermacher/Qwen2.5-3B-Instruct-abliterated-GGUF"
             "/resolve/main/Qwen2.5-3B-Instruct-abliterated.Q4_K_M.gguf")
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
LLAMA_PINNED_URL = ("https://github.com/ggml-org/llama.cpp/releases/download/"
                    "b13132/llama-b13132-bin-ubuntu-x64.tar.gz")

DEFAULT_CONFIG = {
    "LOCAL_MODEL": "1",
    "BASE_URL": "http://127.0.0.1:8080/v1",
    "API_KEY": "",
    "MODEL": "local",
}
SYSTEM_PROMPT = "You are a helpful assistant. Answer directly and honestly."


def log(msg):
    print("[%s] %s" % (datetime.now(CST).strftime("%H:%M:%S"), msg), flush=True)


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    raw = read_text(CONFIG_FILE)
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        cfg[k.strip()] = v.strip()
    return cfg


CFG = load_config()
BOT_TOKEN = read_text(BOT_TOKEN_FILE)
TG_API = "https://api.telegram.org/bot%s/" % BOT_TOKEN if BOT_TOKEN else ""


# ---------------------------------------------------------------- 本地推理
def download_file(url, dest, label):
    log("开始下载%s：%s" % (label, url))
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    done = 0
    last_report = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done - last_report >= 200 * (1 << 20):
                last_report = done
                if total:
                    log("  %s下载中：%.0f%%" % (label, done * 100.0 / total))
    os.replace(tmp, dest)
    log("%s下载完成（%.1f MB）" % (label, done / (1 << 20)))


def find_llama_asset_url():
    """在 llama.cpp 最近几个发行版里找纯 CPU 的 ubuntu-x64 包（tar.gz）。

    注意：/releases/latest 可能指向没有二进制的版本（如 UI 版），
    所以查列表；且官方包名是 ...-bin-ubuntu-x64.tar.gz，
    以这个结尾匹配可以避开 cuda/vulkan 等变体。API 失败时用固定版本兜底。
    """
    try:
        req = urllib.request.Request(LLAMA_RELEASES_API, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode("utf-8", "replace"))
        for rel in releases:
            for a in rel.get("assets", []):
                name = a.get("name", "")
                if name.endswith("bin-ubuntu-x64.tar.gz"):
                    return a["browser_download_url"]
        log("发行列表里没找到 ubuntu-x64 包，改用固定版本。")
    except Exception as e:
        log("查询 llama.cpp 发行版失败（%s），改用固定版本。" % e)
    return LLAMA_PINNED_URL


def ensure_llama_server():
    """准备 llama-server 二进制和模型文件，返回启动命令列表。"""
    if not os.path.exists(LLAMA_BIN):
        log("未找到 llama-server，下载 llama.cpp 官方预编译包……")
        url = find_llama_asset_url()
        tar_path = os.path.join(BASE_DIR, "llama.tar.gz")
        download_file(url, tar_path, "llama.cpp")
        os.makedirs(LLAMA_DIR, exist_ok=True)
        with tarfile.open(tar_path) as t:
            members = t.getmembers()
            for m in members:  # 第一遍：普通文件（llama-server 和 .so 真身）
                base = os.path.basename(m.name)
                if not m.isfile() or not base:
                    continue
                if base == "llama-server" or base.endswith(".so") or ".so." in base:
                    src = t.extractfile(m)
                    if src is None:
                        continue
                    with open(os.path.join(LLAMA_DIR, base), "wb") as dst:
                        dst.write(src.read())
            for m in members:  # 第二遍：.so 软链接名补成目标文件的副本
                base = os.path.basename(m.name)
                if not (m.issym() or m.islnk()) or not base:
                    continue
                dest = os.path.join(LLAMA_DIR, base)
                target = os.path.join(LLAMA_DIR, os.path.basename(m.linkname or ""))
                if not os.path.exists(dest) and os.path.exists(target):
                    with open(target, "rb") as src, open(dest, "wb") as dst:
                        dst.write(src.read())
        os.chmod(LLAMA_BIN, 0o755)
        os.remove(tar_path)
        log("llama-server 已就位。")
    if not os.path.exists(MODEL_FILE):
        download_file(MODEL_URL, MODEL_FILE, "模型（约 2 GB，第一次启动才下）")
    return [LLAMA_BIN, "-m", MODEL_FILE, "--host", "127.0.0.1", "--port", "8080",
            "-c", "4096", "-t", "4", "--log-disable"]


def start_local_model():
    cmd = ensure_llama_server()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = LLAMA_DIR + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env)
    log("本地模型启动中（pid %d），等它就绪……" % proc.pid)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("llama-server 启动后立刻退出，退出码 %s" % proc.returncode)
        try:
            req = urllib.request.Request("http://127.0.0.1:8080/health", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    log("本地模型已就绪。")
                    return proc
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("本地模型 4 分钟内没就绪")


# ---------------------------------------------------------------- Telegram
def tg_api_json(method, payload, timeout=HTTP_TIMEOUT):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(TG_API + method, data=data,
                                 headers={"User-Agent": UA, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def tg_call(method, params, timeout=HTTP_TIMEOUT):
    data = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(TG_API + method, data=data, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def send_text(chat_id, text):
    for chunk in split_message(text):
        tg_api_json("sendMessage", {"chat_id": chat_id, "text": chunk,
                                    "disable_web_page_preview": True})


def split_message(text, limit=3800):
    chunks, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:  # 单行超长也要硬切，不然会被 Telegram 拒收
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            chunks.append(cur)
            cur = line
        else:
            cur = cur + "\n" + line if cur else line
    if cur:
        chunks.append(cur)
    return chunks or [""]


def get_owner():
    v = read_text(OWNER_FILE)
    return int(v) if v.lstrip("-").isdigit() else None


# ---------------------------------------------------------------- 对话
_histories = {}
_hist_lock = threading.Lock()


def load_histories():
    global _histories
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            _histories = {int(k): v for k, v in json.load(f).items()}
    except (OSError, ValueError):
        _histories = {}


def save_histories():
    tmp = HISTORY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_histories, f, ensure_ascii=False)
    os.replace(tmp, HISTORY_FILE)


def chat_completion(chat_id, user_text):
    """把一句话发给模型，返回回复文本。"""
    with _hist_lock:
        hist = _histories.setdefault(chat_id, [])
        hist.append({"role": "user", "content": user_text})
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + hist[-HISTORY_CAP:]
    payload = {"model": CFG["MODEL"], "messages": messages,
               "temperature": 0.8, "max_tokens": 800}
    data = json.dumps(payload).encode("utf-8")
    headers = {"User-Agent": UA, "Content-Type": "application/json"}
    if CFG["API_KEY"]:
        headers["Authorization"] = "Bearer " + CFG["API_KEY"]
    req = urllib.request.Request(CFG["BASE_URL"].rstrip("/") + "/chat/completions",
                                 data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=GEN_TIMEOUT) as resp:
        out = json.loads(resp.read().decode("utf-8", errors="replace"))
    reply = out["choices"][0]["message"]["content"].strip()
    with _hist_lock:
        hist = _histories.setdefault(chat_id, [])
        hist.append({"role": "assistant", "content": reply})
        _histories[chat_id] = hist[-HISTORY_CAP:]
        save_histories()
    return reply


HELP_TEXT = ("🤖 无审查 AI 机器人\n"
             "直接发消息就能聊，我有上下文记忆。\n"
             "/new —— 清空上下文，重新开始\n"
             "/help —— 本说明\n"
             "本地小模型回复慢（十几秒到一分钟），请耐心等。")


def bot_loop():
    log("机器人已启动（长轮询）。")
    offset = 0
    while True:
        try:
            resp = tg_call("getUpdates", {"offset": offset, "timeout": 20}, timeout=30)
            for upd in resp.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                text = (msg.get("text") or "").strip()
                chat_id = (msg.get("chat") or {}).get("id")
                if chat_id is None or not text:
                    continue
                owner = get_owner()
                if text.startswith("/start"):
                    if owner is None:
                        with open(OWNER_FILE, "w", encoding="utf-8") as f:
                            f.write(str(chat_id))
                        send_text(chat_id, "已登记，你是这个机器人的主人。\n\n" + HELP_TEXT)
                    elif owner == chat_id:
                        send_text(chat_id, HELP_TEXT)
                    else:
                        send_text(chat_id, "这是私人机器人，不对外开放。")
                    continue
                if owner != chat_id:
                    send_text(chat_id, "这是私人机器人，不对外开放。")
                    continue
                if text.startswith("/new"):
                    with _hist_lock:
                        _histories[chat_id] = []
                        save_histories()
                    send_text(chat_id, "上下文已清空，重新开始。")
                    continue
                if text.startswith("/help") or text.startswith("/start"):
                    send_text(chat_id, HELP_TEXT)
                    continue
                try:
                    tg_api_json("sendChatAction", {"chat_id": chat_id, "action": "typing"})
                except Exception:
                    pass
                try:
                    reply = chat_completion(chat_id, text)
                except Exception as e:
                    reply = "模型那边出错了：%s\n稍后再试，或发 /new 重开。" % str(e)[:120]
                send_text(chat_id, reply)
        except Exception as e:
            log("轮询出错：%s（5 秒后重试）" % e)
            time.sleep(5)


def main():
    if not BOT_TOKEN:
        print("未找到 bot_token.txt，无法启动机器人。", flush=True)
        return
    load_histories()
    if CFG["LOCAL_MODEL"] == "1":
        start_local_model()
    else:
        log("接口模式：%s（模型 %s）" % (CFG["BASE_URL"], CFG["MODEL"]))
    bot_loop()


if __name__ == "__main__":
    main()
