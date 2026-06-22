from __future__ import annotations

import json
import os
import socket
import subprocess
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

from flask import Flask, render_template, request, send_from_directory, url_for
from PIL import Image, ImageOps
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_FORMAT_MAP = {
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "png": "PNG",
    "webp": "WEBP",
    "bmp": "BMP",
    "tiff": "TIFF",
}

VIDEO_FORMAT_MAP = {
    "mp4": "mp4",
    "mov": "mov",
    "webm": "webm",
    "avi": "avi",
    "gif": "gif",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v", ".gif"}

RESOLUTION_PRESETS = {
    "original": None,
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
    "square": (1080, 1080),
    "portrait": (1080, 1920),
    "story720": (720, 1280),
}


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024


def best_lan_ip() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def detect_media_type(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError("Unsupported file type.")


def parse_optional_int(name: str) -> int | None:
    raw = request.form.get(name, "").strip()
    if not raw:
        return None
    return int(raw)


def parse_optional_float(name: str) -> float | None:
    raw = request.form.get(name, "").strip()
    if not raw:
        return None
    return float(raw)


def resolve_dimensions(
    original_width: int,
    original_height: int,
    width: int | None,
    height: int | None,
    preset: str,
) -> tuple[int, int]:
    preset_dimensions = RESOLUTION_PRESETS.get(preset)

    if preset_dimensions:
        width = width or preset_dimensions[0]
        height = height or preset_dimensions[1]

    if not width and not height:
        return original_width, original_height
    if width and not height:
        height = max(1, round(original_height * (width / original_width)))
    if height and not width:
        width = max(1, round(original_width * (height / original_height)))

    return width, height  # type: ignore[return-value]


def save_image_to_bytes(
    image: Image.Image,
    output_format: str,
    quality: int | None,
    dpi: int | None,
) -> bytes:
    buffer = BytesIO()
    save_kwargs: dict[str, Any] = {"format": output_format}

    if dpi:
        save_kwargs["dpi"] = (dpi, dpi)

    if output_format == "JPEG":
        image = image.convert("RGB")
        save_kwargs["optimize"] = True
        save_kwargs["quality"] = quality if quality is not None else 92
        save_kwargs["progressive"] = True
    elif output_format == "WEBP":
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA")
        save_kwargs["quality"] = quality if quality is not None else 90
        save_kwargs["method"] = 6
    elif output_format == "PNG":
        save_kwargs["optimize"] = True
        save_kwargs["compress_level"] = 9
    else:
        save_kwargs["quality"] = quality if quality is not None else 95

    image.save(buffer, **save_kwargs)
    return buffer.getvalue()


def compress_image_to_target(
    image: Image.Image,
    output_format: str,
    dpi: int | None,
    target_bytes: int | None,
) -> bytes:
    if not target_bytes:
        return save_image_to_bytes(image, output_format, None, dpi)

    if output_format in {"JPEG", "WEBP"}:
        low = 20
        high = 95
        best = save_image_to_bytes(image, output_format, high, dpi)

        while low <= high:
            quality = (low + high) // 2
            blob = save_image_to_bytes(image, output_format, quality, dpi)
            if len(blob) <= target_bytes:
                best = blob
                low = quality + 1
            else:
                high = quality - 1
        return best

    if output_format == "PNG":
        best = save_image_to_bytes(image, output_format, None, dpi)
        if len(best) <= target_bytes:
            return best
        for colors in (256, 128, 64, 32, 16):
            quantized = image.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors)
            blob = save_image_to_bytes(quantized, output_format, None, dpi)
            if len(blob) <= target_bytes:
                return blob
            if len(blob) < len(best):
                best = blob
        return best

    return save_image_to_bytes(image, output_format, None, dpi)


def process_image(
    input_path: Path,
    width: int | None,
    height: int | None,
    dpi: int | None,
    output_ext: str,
    preset: str,
    target_size_mb: float | None,
) -> dict[str, Any]:
    output_format = IMAGE_FORMAT_MAP[output_ext]

    with Image.open(input_path) as image:
        image = ImageOps.exif_transpose(image)
        final_width, final_height = resolve_dimensions(
            image.width,
            image.height,
            width,
            height,
            preset,
        )
        if (final_width, final_height) != image.size:
            image = image.resize((final_width, final_height), Image.Resampling.LANCZOS)

        target_bytes = int(target_size_mb * 1024 * 1024) if target_size_mb else None
        blob = compress_image_to_target(image, output_format, dpi, target_bytes)

    output_name = f"{input_path.stem}-{uuid.uuid4().hex[:8]}.{output_ext}"
    output_path = OUTPUT_DIR / output_name
    output_path.write_bytes(blob)

    return {
        "download_name": output_name,
        "media_type": "image",
        "width": final_width,
        "height": final_height,
        "output_size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "format": output_ext.upper(),
        "dpi": dpi or "Original",
    }


def ffprobe_json(input_path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(input_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def video_dimensions(input_path: Path) -> tuple[int, int]:
    metadata = ffprobe_json(input_path)
    for stream in metadata.get("streams", []):
        if stream.get("codec_type") == "video":
            return int(stream["width"]), int(stream["height"])
    raise ValueError("Unable to read video dimensions.")


def video_duration_seconds(input_path: Path) -> float:
    metadata = ffprobe_json(input_path)
    duration = metadata.get("format", {}).get("duration")
    if duration is None:
        return 0.0
    return float(duration)


def process_video(
    input_path: Path,
    width: int | None,
    height: int | None,
    output_ext: str,
    preset: str,
    target_size_mb: float | None,
) -> dict[str, Any]:
    original_width, original_height = video_dimensions(input_path)
    final_width, final_height = resolve_dimensions(
        original_width,
        original_height,
        width,
        height,
        preset,
    )

    output_name = f"{input_path.stem}-{uuid.uuid4().hex[:8]}.{output_ext}"
    output_path = OUTPUT_DIR / output_name

    filters: list[str] = []
    if (final_width, final_height) != (original_width, original_height):
        filters.append(f"scale={final_width}:{final_height}:flags=lanczos")

    command = ["ffmpeg", "-y", "-i", str(input_path), "-map", "0:v:0", "-map", "0:a?"]

    if filters:
        command.extend(["-vf", ",".join(filters)])

    if output_ext == "gif":
        command.extend(["-an", "-loop", "0"])
    elif output_ext == "webm":
        command.extend(["-c:v", "libvpx-vp9", "-c:a", "libopus", "-b:a", "96k"])
    elif output_ext == "avi":
        command.extend(["-c:v", "mpeg4", "-c:a", "mp3"])
    else:
        command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k"])
        if output_ext == "mp4":
            command.extend(["-movflags", "+faststart"])

    duration = video_duration_seconds(input_path)
    if target_size_mb and duration > 0:
        target_bits = target_size_mb * 1024 * 1024 * 8
        if output_ext == "gif":
            video_bitrate = max(int(target_bits / duration), 250_000)
        else:
            audio_bitrate = 96_000 if output_ext == "webm" else 128_000
            video_bitrate = max(int(target_bits / duration) - audio_bitrate, 300_000)
        command.extend(["-b:v", str(video_bitrate)])
    else:
        if output_ext == "webm":
            command.extend(["-crf", "32", "-b:v", "0"])
        elif output_ext != "gif":
            command.extend(["-crf", "23", "-preset", "medium"])

    command.append(str(output_path))
    subprocess.run(command, capture_output=True, text=True, check=True)

    return {
        "download_name": output_name,
        "media_type": "video",
        "width": final_width,
        "height": final_height,
        "output_size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "format": output_ext.upper(),
        "dpi": "Not applicable",
    }


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        results=[],
        error=None,
        presets=RESOLUTION_PRESETS.keys(),
        image_formats=sorted(IMAGE_FORMAT_MAP.keys()),
        video_formats=sorted(VIDEO_FORMAT_MAP.keys()),
        local_url="http://127.0.0.1:5080",
        lan_url=f"http://{best_lan_ip()}:5080",
    )


@app.route("/process", methods=["POST"])
def process_media():
    uploaded_files = [file for file in request.files.getlist("media_file") if file and file.filename]
    if not uploaded_files:
        return render_template(
            "index.html",
            error="Please choose an image or video file.",
            results=[],
            presets=RESOLUTION_PRESETS.keys(),
            image_formats=sorted(IMAGE_FORMAT_MAP.keys()),
            video_formats=sorted(VIDEO_FORMAT_MAP.keys()),
            local_url="http://127.0.0.1:5080",
            lan_url=f"http://{best_lan_ip()}:5080",
        )

    try:
        width = parse_optional_int("width")
        height = parse_optional_int("height")
        dpi = parse_optional_int("dpi")
        target_size_mb = parse_optional_float("target_size_mb")
        preset = request.form.get("resolution_preset", "original")
        results: list[dict[str, Any]] = []
        input_paths: list[Path] = []

        for uploaded in uploaded_files:
            safe_name = secure_filename(uploaded.filename)
            unique_name = f"{uuid.uuid4().hex[:8]}-{safe_name}"
            input_path = UPLOAD_DIR / unique_name
            input_paths.append(input_path)
            uploaded.save(input_path)

            media_type = detect_media_type(input_path)

            if media_type == "image":
                output_ext = request.form.get("image_format", "jpg").lower()
                result = process_image(input_path, width, height, dpi, output_ext, preset, target_size_mb)
            else:
                output_ext = request.form.get("video_format", "mp4").lower()
                result = process_video(input_path, width, height, output_ext, preset, target_size_mb)

            result["download_url"] = url_for("download_file", filename=result["download_name"])
            result["original_name"] = safe_name
            result["requested_width"] = width or "Auto"
            result["requested_height"] = height or "Auto"
            result["target_size_mb"] = target_size_mb or "Not set"
            results.append(result)

        return render_template(
            "index.html",
            results=results,
            error=None,
            presets=RESOLUTION_PRESETS.keys(),
            image_formats=sorted(IMAGE_FORMAT_MAP.keys()),
            video_formats=sorted(VIDEO_FORMAT_MAP.keys()),
            local_url="http://127.0.0.1:5080",
            lan_url=f"http://{best_lan_ip()}:5080",
        )
    except subprocess.CalledProcessError as exc:
        error_message = exc.stderr.strip() or str(exc)
        return render_template(
            "index.html",
            error=f"Processing failed: {error_message}",
            results=[],
            presets=RESOLUTION_PRESETS.keys(),
            image_formats=sorted(IMAGE_FORMAT_MAP.keys()),
            video_formats=sorted(VIDEO_FORMAT_MAP.keys()),
            local_url="http://127.0.0.1:5080",
            lan_url=f"http://{best_lan_ip()}:5080",
        )
    except Exception as exc:  # noqa: BLE001
        return render_template(
            "index.html",
            error=f"Processing failed: {exc}",
            results=[],
            presets=RESOLUTION_PRESETS.keys(),
            image_formats=sorted(IMAGE_FORMAT_MAP.keys()),
            video_formats=sorted(VIDEO_FORMAT_MAP.keys()),
            local_url="http://127.0.0.1:5080",
            lan_url=f"http://{best_lan_ip()}:5080",
        )
    finally:
        for temp_path in locals().get("input_paths", []):
            temp_path.unlink(missing_ok=True)


@app.route("/download/<path:filename>", methods=["GET"])
def download_file(filename: str):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


@app.route("/health", methods=["GET"])
def health():
    return {"ok": True}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5080"))
    lan_ip = best_lan_ip()
    print(f"Local access: http://127.0.0.1:{port}")
    print(f"LAN access:   http://{lan_ip}:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
