# 祁小羊 · 智能体 —— Docker 生产部署
# 基础镜像：python:3.11-slim-bookworm（Debian 12，国内拉取快）
# 注：云端容器内运行不带 TensorFlow（内存限制），TF 功能自动降级
FROM python:3.11-slim-bookworm

# ---------- 系统依赖 ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 libxext6 libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---------- Python 依赖 ----------
WORKDIR /app
COPY requirements.deploy.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.deploy.txt

# ---------- 应用代码 ----------
# 复制应用主文件 + src/ 模块 + config.py + static/ + index.html
COPY app.py config.py index.html ./
COPY src/ ./src/
COPY static/ ./static/

# SQLite 数据库需要可写目录（运行时挂载，自动创建）
RUN mkdir -p /app/data && chmod 777 /app/data

# ---------- 环境变量 ----------
# Zeabur/Render/Railway 等 PaaS 会注入 PORT 环境变量
ENV PORT=8000
ENV QXY_PRODUCTION=1

EXPOSE 8000

# ---------- 启动 ----------
# Gunicorn 生产服务器，监听 PORT 环境变量
# 使用 shell 形式以便展开 $PORT
CMD gunicorn -w 2 -k gthread -t 4 \
    -b 0.0.0.0:${PORT} \
    --timeout 60 \
    --access-logfile - \
    --error-logfile - \
    app:app
