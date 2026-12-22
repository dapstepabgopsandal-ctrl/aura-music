import asyncio
import json
import os
import re
import shutil
import socket
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import httpx
import yt_dlp
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CACHE_DIR = BASE_DIR / "cache"
AUDIO_CACHE_DIR = CACHE_DIR / "audio"
THUMB_CACHE_DIR = CACHE_DIR / "thumbs"
CONFIG_FILE = BASE_DIR / "config.json"

for d in (STATIC_DIR, CACHE_DIR, AUDIO_CACHE_DIR, THUMB_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AURA Music Engine", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "Content-Length", "Content-Range", "Accept-Ranges", "X-Audio-Format"],
)

# In-memory cache for resolved YouTube stream URLs: {video_id: {url, ext, mime, headers, expires, title, artist, duration}}
STREAM_CACHE: dict[str, dict] = {}
STREAM_CACHE_TTL = 7200  # 2 hours

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"proxy": os.environ.get("AURA_PROXY", "")}


def save_config(cfg: dict) -> None:
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


CONFIG = load_config()


def get_proxy() -> Optional[str]:
    p = (CONFIG.get("proxy") or os.environ.get("AURA_PROXY") or "").strip()
    return p if p else None


def base_ydl_opts() -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
        "geo_bypass": True,
        "socket_timeout": 15,
        "retries": 2,
    }
    proxy = get_proxy()
    if proxy:
        opts["proxy"] = proxy
    return opts


def clean_artist_name(raw: str) -> str:
    if not raw:
        return "Неизвестный исполнитель"
    s = re.sub(r"\s*-\s*Topic$", "", raw, flags=re.IGNORECASE)
    s = re.sub(r"\s*(Official|VEVO|Music)$", "", s, flags=re.IGNORECASE)
    return s.strip() or raw.strip()


def split_title_artist(raw_title: str, raw_channel: str) -> tuple[str, str]:
    """Splits 'Artist - Song Title (Official Audio)' into clean (title, artist)."""
    artist = clean_artist_name(raw_channel)
    title = (raw_title or "Без названия").strip()

    # Clean noisy brackets
    cleaned = re.sub(
        r"\s*[\(\[](?:official\s*(?:music\s*)?video|official\s*audio|lyric\s*video|lyrics|audio|hd|hq|4k|клип|премьера(?:\s*клипа)?|премьера\s*трека)[\)\]]",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()
    if cleaned:
        title = cleaned

    # Check common separators: " - ", " — ", " – "
    for sep in (" - ", " — ", " – "):
        if sep in title:
            parts = title.split(sep, 1)
            left, right = parts[0].strip(), parts[1].strip()
            if left and right and len(left) <= 60:
                artist = left
                title = right
            break

    return title, artist


def safe_filename(text: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|\r\n\t]+', "", text).strip()
    return cleaned[:120] or "aura_track"


def validate_video_id(video_id: str) -> str:
    if not re.match(r"^[a-zA-Z0-9_-]{6,20}$", video_id):
        raise HTTPException(status_code=400, detail="Некорректный ID трека")
    return video_id


def ytdlp_search_sync(query: str, limit: int = 15) -> list[dict]:
    opts = base_ydl_opts()
    opts.update({
        "extract_flat": True,
        "skip_download": True,
        "default_search": "ytsearch",
    })
    search_term = f"ytsearch{limit}:{query}"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(search_term, download=False)

    entries = info.get("entries") or [] if isinstance(info, dict) else []
    results = []
    seen = set()

    for entry in entries:
        if not entry:
            continue
        vid = entry.get("id")
        if not vid or vid in seen:
            continue
        duration = entry.get("duration")
        # Skip livestreams (None or 0) and ultra-long multi-hour compilations (> 20 min)
        if not duration or duration < 25 or duration > 1200:
            continue

        seen.add(vid)
        raw_title = entry.get("title") or ""
        raw_channel = entry.get("channel") or entry.get("uploader") or ""
        title, artist = split_title_artist(raw_title, raw_channel)

        results.append({
            "id": vid,
            "title": title,
            "artist": artist,
            "rawTitle": raw_title,
            "duration": int(duration),
            "cover": f"/api/thumb/{vid}",
            "source": "YouTube Music",
            "isFull": True,
        })

    return results


def ytdlp_extract_audio_sync(video_id: str) -> dict:
    now = time.time()
    cached = STREAM_CACHE.get(video_id)
    if cached and cached["expires"] > now:
        return cached

    url = f"https://www.youtube.com/watch?v={video_id}"
    opts = base_ydl_opts()
    opts.update({
        # Prefer progressive m4a/webm audio (avoid m3u8/HLS so HTTP Range seeking works cleanly)
        "format": "bestaudio[ext=m4a][protocol^=http]/bestaudio[ext=webm][protocol^=http]/bestaudio[protocol^=http]/bestaudio",
        "skip_download": True,
        "noplaylist": True,
    })

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    stream_url = info.get("url")
    if not stream_url:
        # Fallback: pick best audio format manually
        fmts = [
            f for f in (info.get("formats") or [])
            if f.get("acodec") not in (None, "none")
            and f.get("vcodec") in (None, "none")
            and f.get("url")
            and not str(f.get("protocol", "")).startswith("m3u8")
        ]
        if not fmts:
            raise RuntimeError("Не удалось получить аудиопоток для этого трека")
        fmts.sort(key=lambda f: (f.get("ext") == "m4a", f.get("abr") or 0), reverse=True)
        chosen = fmts[0]
        stream_url = chosen["url"]
        ext = chosen.get("ext", "m4a")
        headers = chosen.get("http_headers") or info.get("http_headers") or {}
    else:
        ext = info.get("ext", "m4a")
        headers = info.get("http_headers") or {}

    mime_map = {
        "m4a": "audio/mp4",
        "mp4": "audio/mp4",
        "webm": "audio/webm",
        "opus": "audio/webm",
        "mp3": "audio/mpeg",
        "ogg": "audio/ogg",
    }
    mime = mime_map.get(ext, "audio/mp4")

    raw_title = info.get("title") or ""
    raw_channel = info.get("channel") or info.get("uploader") or ""
    title, artist = split_title_artist(raw_title, raw_channel)

    result = {
        "url": stream_url,
        "ext": ext,
        "mime": mime,
        "headers": headers,
        "expires": now + STREAM_CACHE_TTL,
        "title": title,
        "artist": artist,
        "duration": int(info.get("duration") or 0),
    }
    STREAM_CACHE[video_id] = result
    return result


def ytdlp_download_file_sync(video_id: str, as_mp3: bool = True) -> tuple[Path, str, str]:
    """Downloads full audio to cache/audio and converts to MP3 if requested & ffmpeg is available."""
    target_ext = "mp3" if (as_mp3 and HAS_FFMPEG) else "m4a"
    existing_mp3 = AUDIO_CACHE_DIR / f"{video_id}.mp3"
    if as_mp3 and existing_mp3.exists() and existing_mp3.stat().st_size > 1024:
        return existing_mp3, "audio/mpeg", "mp3"

    # Check any cached non-mp3 file if mp3 not requested or no ffmpeg
    if not (as_mp3 and HAS_FFMPEG):
        for candidate in AUDIO_CACHE_DIR.glob(f"{video_id}.*"):
            if candidate.suffix.lower() in (".m4a", ".webm", ".mp3", ".opus") and candidate.stat().st_size > 1024:
                ext = candidate.suffix.lstrip(".").lower()
                mime = {"m4a": "audio/mp4", "webm": "audio/webm", "mp3": "audio/mpeg", "opus": "audio/ogg"}.get(ext, "audio/mp4")
                return candidate, mime, ext

    url = f"https://www.youtube.com/watch?v={video_id}"
    out_tmpl = str(AUDIO_CACHE_DIR / f"{video_id}.%(ext)s")
    opts = base_ydl_opts()
    opts.update({
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "overwrites": True,
    })

    if as_mp3 and HAS_FFMPEG:
        opts["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ]

    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.extract_info(url, download=True)

    if as_mp3 and HAS_FFMPEG and existing_mp3.exists():
        return existing_mp3, "audio/mpeg", "mp3"

    for candidate in sorted(AUDIO_CACHE_DIR.glob(f"{video_id}.*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if candidate.suffix.lower() in (".mp3", ".m4a", ".webm", ".opus", ".ogg"):
            ext = candidate.suffix.lstrip(".").lower()
            mime = {"m4a": "audio/mp4", "webm": "audio/webm", "mp3": "audio/mpeg", "opus": "audio/ogg", "ogg": "audio/ogg"}.get(ext, "audio/mp4")
            return candidate, mime, ext

    raise RuntimeError("Файл не найден после скачивания")


@app.get("/api/health")
async def api_health():
    cached_files = list(AUDIO_CACHE_DIR.glob("*"))
    cache_bytes = sum(f.stat().st_size for f in cached_files if f.is_file())
    return {
        "status": "ok",
        "engine": "yt-dlp",
        "ffmpeg": HAS_FFMPEG,
        "proxy": CONFIG.get("proxy", ""),
        "cachedTracks": len(cached_files),
        "cacheSizeMB": round(cache_bytes / (1024 * 1024), 2),
    }


@app.post("/api/config")
async def api_update_config(request: Request):
    body = await request.json()
    proxy = str(body.get("proxy", "")).strip()
    CONFIG["proxy"] = proxy
    save_config(CONFIG)
    STREAM_CACHE.clear()
    return {"status": "ok", "proxy": proxy}


@app.get("/api/search")
async def api_search(q: str = Query(..., min_length=1), limit: int = Query(15, ge=1, le=30)):
    try:
        items = await asyncio.to_thread(ytdlp_search_sync, q.strip(), limit)
        return {"query": q, "results": items}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ошибка поиска YouTube: {str(e)}")


@app.get("/api/artist")
async def api_artist(name: str = Query(..., min_length=1)):
    try:
        items = await asyncio.to_thread(ytdlp_search_sync, f"{name.strip()} audio", 14)
        return {"artist": name.strip(), "tracks": items}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ошибка загрузки артиста: {str(e)}")


@app.get("/api/thumb/{video_id}")
async def api_thumb(video_id: str):
    video_id = validate_video_id(video_id)
    cached_thumb = THUMB_CACHE_DIR / f"{video_id}.jpg"
    if cached_thumb.exists() and cached_thumb.stat().st_size > 500:
        return FileResponse(
            cached_thumb,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800"},
        )

    urls = [
        f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
        f"https://i.ytimg.com/vi/{video_id}/mqdefault.jpg",
    ]
    proxy = get_proxy()
    client_kwargs = {"timeout": 10.0, "follow_redirects": True}
    if proxy:
        client_kwargs["proxy"] = proxy

    async with httpx.AsyncClient(**client_kwargs) as client:
        for u in urls:
            try:
                r = await client.get(u)
                if r.status_code == 200 and len(r.content) > 500:
                    cached_thumb.write_bytes(r.content)
                    return Response(
                        content=r.content,
                        media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=604800"},
                    )
            except Exception:
                continue

    raise HTTPException(status_code=404, detail="Обложка недоступна")


@app.get("/api/stream/{video_id}")
async def api_stream(video_id: str, request: Request):
    video_id = validate_video_id(video_id)

    # If already cached locally on disk, serve with instant Range support!
    for ext, mime in (("mp3", "audio/mpeg"), ("m4a", "audio/mp4"), ("webm", "audio/webm")):
        local_file = AUDIO_CACHE_DIR / f"{video_id}.{ext}"
        if local_file.exists() and local_file.stat().st_size > 1024:
            return FileResponse(local_file, media_type=mime)

    # Resolve direct YouTube audio URL
    try:
        info = await asyncio.to_thread(ytdlp_extract_audio_sync, video_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Не удалось получить поток: {str(e)}")

    range_header = request.headers.get("range")
    req_headers = {
        "User-Agent": info["headers"].get(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        ),
        "Accept": "*/*",
    }
    if range_header:
        req_headers["Range"] = range_header

    proxy = get_proxy()
    client_kwargs = {"timeout": httpx.Timeout(20.0, read=60.0), "follow_redirects": True}
    if proxy:
        client_kwargs["proxy"] = proxy

    client = httpx.AsyncClient(**client_kwargs)
    try:
        upstream_req = client.build_request("GET", info["url"], headers=req_headers)
        upstream_resp = await client.send(upstream_req, stream=True)

        # Retry once if cached URL expired (403/410)
        if upstream_resp.status_code in (403, 410):
            await upstream_resp.aclose()
            STREAM_CACHE.pop(video_id, None)
            info = await asyncio.to_thread(ytdlp_extract_audio_sync, video_id)
            upstream_req = client.build_request("GET", info["url"], headers=req_headers)
            upstream_resp = await client.send(upstream_req, stream=True)

        if upstream_resp.status_code >= 400:
            code = upstream_resp.status_code
            await upstream_resp.aclose()
            await client.aclose()
            raise HTTPException(status_code=502, detail=f"YouTube вернул ошибку {code}")

        resp_headers = {
            "Accept-Ranges": "bytes",
            "Cache-Control": "public, max-age=3600",
        }
        for h in ("content-length", "content-range"):
            if h in upstream_resp.headers:
                resp_headers[h.title()] = upstream_resp.headers[h]

        async def stream_generator():
            try:
                async for chunk in upstream_resp.aiter_bytes(chunk_size=65536):
                    yield chunk
            except Exception:
                pass
            finally:
                await upstream_resp.aclose()
                await client.aclose()

        return StreamingResponse(
            stream_generator(),
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", info["mime"]),
            headers=resp_headers,
        )
    except HTTPException:
        raise
    except Exception as e:
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"Ошибка стриминга: {str(e)}")


@app.get("/api/offline-blob/{video_id}")
async def api_offline_blob(video_id: str, mp3: bool = Query(default=False)):
    """Downloads full audio to server cache and returns it cleanly for in-app IndexedDB offline storage."""
    video_id = validate_video_id(video_id)
    try:
        file_path, mime, ext = await asyncio.to_thread(ytdlp_download_file_sync, video_id, mp3)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Не удалось скачать трек: {str(e)}")

    return FileResponse(
        file_path,
        media_type=mime,
        headers={
            "X-Audio-Format": ext,
            "Cache-Control": "public, max-age=86400",
        },
    )



@app.delete("/api/cache")
async def api_clear_server_cache():
    removed = 0
    for folder in (AUDIO_CACHE_DIR, THUMB_CACHE_DIR):
        for f in folder.glob("*"):
            if f.is_file():
                try:
                    f.unlink()
                    removed += 1
                except Exception:
                    pass
    STREAM_CACHE.clear()
    return {"status": "ok", "removed": removed}


# Serve PWA & Frontend
@app.get("/")
async def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/manifest.json")
async def serve_manifest():
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
async def serve_sw():
    return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    local_ip = get_local_ip()
    print("\n" + "=" * 58)
    print("  AURA Music — YouTube Full-Track & Offline Engine")
    print("=" * 58)
    print(f"  На этом ПК:          http://localhost:{port}")
    print(f"  На телефоне (Wi-Fi): http://{local_ip}:{port}")
    print(f"  Конвертация в MP3:   {'Доступна (ffmpeg найден)' if HAS_FFMPEG else 'M4A режим (установите ffmpeg для MP3)'}")
    if get_proxy():
        print(f"  Прокси YouTube:      {get_proxy()}")
    print("=" * 58 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
