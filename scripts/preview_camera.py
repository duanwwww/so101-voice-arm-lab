"""Loopback-only live preview of one explicitly selected USB camera; no robot access."""
import argparse
from contextlib import asynccontextmanager
import threading
import time

import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn


def make_app(device):
    state = {"frame": None, "count": 0, "at": None, "size": None, "error": "正在打开相机"}
    lock = threading.Lock()
    stopped = threading.Event()

    def capture():
        cap = cv2.VideoCapture(device, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                with lock:
                    state["error"] = "无法打开指定相机；请检查是否被其他程序占用"
                return
            while not stopped.is_set():
                ok, frame = cap.read()
                if not ok:
                    with lock:
                        state["error"] = "相机读取失败；当前图像可能已经过期"
                    stopped.wait(0.2)
                    continue
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    error = "画面近乎全黑，请检查镜头、连接与照明" if float((frame.max(axis=2) > 15).mean()) < 0.005 else None
                    with lock:
                        state.update(frame=jpg.tobytes(), count=state["count"] + 1,
                                     at=time.monotonic(), size=list(frame.shape[1::-1]), error=error)
                stopped.wait(1 / 15)
        finally:
            cap.release()

    @asynccontextmanager
    async def lifespan(app):
        worker = threading.Thread(target=capture, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stopped.set()
            worker.join(timeout=2)

    app = FastAPI(lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DirectShow __DEVICE__ 实时画面</title>
<style>body{margin:0;background:#101419;color:#e9eef4;font:18px system-ui;text-align:center}
header{padding:18px}h1{font-size:24px;margin:0 0 8px}#status{color:#a9c6d8;font-size:15px}
img{max-width:96vw;max-height:78vh;object-fit:contain;background:#000}
footer{font-size:14px;color:#93a0b0;padding:14px}</style>
<header><h1>DirectShow __DEVICE__ · 实时画面</h1><div id="status">正在连接相机…</div></header>
<img src="/stream.mjpg" alt="摄像头实时画面">
<footer>本机摄像头预览 · 不连接机械臂 · 关闭浏览器后服务仍运行，终端 Ctrl+C 停止</footer>
<script>async function update(){try{let s=await (await fetch('/status',{cache:'no-store'})).json();
document.querySelector('#status').textContent=s.error || (s.age_s>2?'画面已过期':
'实时采集 · '+s.size.join(' × ')+' · 第 '+s.count+' 帧 · 更新于 '+new Date().toLocaleTimeString());
}catch(e){document.querySelector('#status').textContent='预览服务已断开';}}
setInterval(update,1000);update();</script></html>""".replace("__DEVICE__", str(device))

    @app.get("/status")
    def status():
        with lock:
            return {k: v for k, v in state.items() if k not in ("frame", "at")} | {
                "device": device, "backend": "dshow",
                "age_s": round(time.monotonic() - state["at"], 3) if state["at"] else None}

    def stream():
        previous = -1
        while not stopped.is_set():
            with lock:
                jpg, count = state["frame"], state["count"]
            if jpg and count != previous:
                previous = count
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            stopped.wait(1 / 15)

    @app.get("/stream.mjpg")
    def video():
        return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    return app


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, required=True, help="DirectShow device index")
    cli.add_argument("--port", type=int, default=8780)
    args = cli.parse_args()
    if args.device < 0 or not 1 <= args.port <= 65535:
        cli.error("Use a non-negative camera index and a valid TCP port")
    uvicorn.run(make_app(args.device), host="127.0.0.1", port=args.port, access_log=False,
                timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
