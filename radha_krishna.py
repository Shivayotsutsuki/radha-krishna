import math
import os
import shutil
import subprocess
import sys
import threading
import numpy as np
from PIL import Image, ImageOps
import pygame

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FILENAME = "KRISHNA WALLPAPERS_2.jpg"
SONG_URL = "https://youtu.be/Feoea8FQTI0?si=PbMkGvaGMOCI19Do"
FFPLAY_CUSTOM_PATH = ""  # Optional: e.g. r"C:\ffmpeg\bin\ffplay.exe"

FULLSCREEN = False
WINDOW_WIDTH, WINDOW_HEIGHT = 1280, 720
ROTATE_DEGREES = 0

FPS = 60
ROW_STEP = 5
BAR_THICKNESS = 4
SEG_WIDTH = 5
REVEAL_SPEED = 0.75
GAZE_STRENGTH = 18.0


def find_image_path(filename: str) -> str | None:
    candidates = [
        os.path.join(os.getcwd(), filename),
        os.path.join(SCRIPT_DIR, filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def resolve_ffplay() -> str | None:
    if FFPLAY_CUSTOM_PATH and os.path.exists(FFPLAY_CUSTOM_PATH):
        return FFPLAY_CUSTOM_PATH
    found = shutil.which("ffplay")
    if found:
        return found
    common_paths = [
        r"C:\ffmpeg\bin\ffplay.exe",
        r"C:\Program Files\ffmpeg\bin\ffplay.exe",
    ]
    for p in common_paths:
        if os.path.exists(p):
            return p
    return None


def _stream_audio_worker(url: str, holder: dict):
    ffplay_exe = resolve_ffplay()
    if not ffplay_exe:
        print("[Audio] ffplay not found. Install FFmpeg (e.g. 'winget install Gyan.FFmpeg') to stream YouTube audio.")
        return
    if yt_dlp is None:
        print("[Audio] yt-dlp not installed. Run: pip install -U yt-dlp")
        return

    print("[Audio] Fetching audio stream from YouTube...")
    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            stream_url = info.get("url")
            if not stream_url:
                print("[Audio] Could not get stream URL.")
                return

        proc = subprocess.Popen(
            [ffplay_exe, "-nodisp", "-autoexit", "-loglevel", "quiet", stream_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        holder["proc"] = proc
        print("[Audio] Playing in background.")
    except Exception as err:
        print(f"[Audio] Stream failed: {err}")


def start_background_song(url: str = SONG_URL) -> dict:
    holder = {"proc": None}
    threading.Thread(target=_stream_audio_worker, args=(url, holder), daemon=True).start()
    return holder


def stop_background_song(holder: dict | None):
    if holder and holder.get("proc") is not None:
        proc = holder["proc"]
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass


def load_frame_data(img_path: str, w: int, h: int, rot_deg: int) -> tuple[np.ndarray, np.ndarray]:
    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    if rot_deg % 360 != 0:
        img = img.rotate(-rot_deg, expand=True)

    src_w, src_h = img.size
    scale = min(w / src_w, h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (w, h), (8, 10, 16))
    canvas.paste(resized, ((w - new_w) // 2, (h - new_h) // 2))

    rgb = np.asarray(canvas, dtype=np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return rgb, luma


def build_scanline_surface(
    rgb: np.ndarray,
    luma: np.ndarray,
    t: float,
    reveal: float,
    gaze_x: float,
    gaze_y: float,
) -> pygame.Surface:
    h, w, _ = rgb.shape
    frame = np.zeros((h, w, 3), dtype=np.float32)
    frame[:, :, 0] = 8.0
    frame[:, :, 1] = 10.0
    frame[:, :, 2] = 16.0

    max_y = int(h * reveal)
    if max_y <= 0:
        # Pygame surfarray expects (width, height, 3)
        return pygame.surfarray.make_surface(np.transpose(frame.astype(np.uint8), (1, 0, 2)))

    yy = np.arange(0, max_y, ROW_STEP)
    row_idx = yy // ROW_STEP
    ny = yy / max(1, h)

    eye_band = np.exp(-((ny - 0.34) / 0.22) ** 2)
    row_gx = gaze_x * eye_band
    row_gy = gaze_y * eye_band

    wave_x = np.sin(t * 2.1 + row_idx * 0.22) * 2.0 + row_gx
    row_pulse = 0.94 + 0.06 * np.sin(t * 3.4 + row_idx * 0.35)
    edge_glow = np.where((max_y - yy) < ROW_STEP * 2, 1.25, 1.0)

    xx = np.arange(0, w, SEG_WIDTH)
    shimmer = 0.96 + 0.04 * np.sin(t * 4.2 + xx[None, :] * 0.04 + row_idx[:, None] * 0.2)

    sy = np.clip((yy + BAR_THICKNESS // 2 + row_gy).astype(np.int32), 0, h - 1)
    sx = np.clip((xx[None, :] + wave_x[:, None]).astype(np.int32), 0, w - 1)

    sampled_rgb = rgb[sy[:, None], sx]  # shape: (n_rows, n_cols, 3)
    sampled_lum = luma[sy[:, None], sx] / 255.0

    gain = (row_pulse[:, None] * edge_glow[:, None] * shimmer) * (0.72 + 0.52 * sampled_lum)
    bar_rgb = np.clip(sampled_rgb * gain[:, :, None], 0, 255).astype(np.uint8)

    bar_h = np.clip(
        np.round(BAR_THICKNESS * (0.65 + 0.35 * sampled_lum)).astype(np.int32),
        2,
        BAR_THICKNESS,
    )

    for r_i, y0 in enumerate(yy):
        bh = int(bar_h[r_i, 0])
        y_start = y0 + (ROW_STEP - bh) // 2
        y_end = min(max_y, y_start + bh)
        if y_end <= y_start:
            continue

        row_colors = bar_rgb[r_i]
        for c_i, x0 in enumerate(xx):
            x_end = min(w, x0 + max(1, SEG_WIDTH - 1))
            frame[y_start:y_end, x0:x_end] = row_colors[c_i]

    return pygame.surfarray.make_surface(np.transpose(frame.astype(np.uint8), (1, 0, 2)))


def main():
    img_path = find_image_path(IMAGE_FILENAME)
    if not img_path:
        print(f"[Error] Could not find '{IMAGE_FILENAME}' in '{os.getcwd()}' or '{SCRIPT_DIR}'.")
        sys.exit(1)
    print(f"[Image] Loaded '{img_path}'")

    rot = ROTATE_DEGREES
    if len(sys.argv) > 1:
        try:
            rot = int(sys.argv[1])
        except ValueError:
            pass

    pygame.init()
    audio_holder = start_background_song(SONG_URL)

    if FULLSCREEN:
        info = pygame.display.Info()
        width = info.current_w if info.current_w > 0 else 1920
        height = info.current_h if info.current_h > 0 else 1080
        screen = pygame.display.set_mode((width, height), pygame.FULLSCREEN)
    else:
        width, height = WINDOW_WIDTH, WINDOW_HEIGHT
        screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)

    pygame.display.set_caption("Radha Krishna Scanline Art")
    clock = pygame.time.Clock()

    rgb, luma = load_frame_data(img_path, width, height, rot)

    t = 0.0
    reveal = 0.0
    gaze_x = 0.0
    gaze_y = 0.0

    running = True
    try:
        while running:
            dt = min(0.05, clock.tick(FPS) / 1000.0)
            t += dt
            reveal = min(1.0, reveal + dt * REVEAL_SPEED)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE and not FULLSCREEN:
                    width, height = max(400, event.w), max(300, event.h)
                    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
                    rgb, luma = load_frame_data(img_path, width, height, rot)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        reveal = 0.0
                    elif event.key == pygame.K_s:
                        pygame.image.save(screen, "scanline_frame.png")
                        print("Saved scanline_frame.png")
                    elif event.key in (pygame.K_e, pygame.K_q):
                        rot = (rot + (90 if event.key == pygame.K_e else -90)) % 360
                        rgb, luma = load_frame_data(img_path, width, height, rot)
                        reveal = 0.0

            mx, my = pygame.mouse.get_pos()
            target_gx = ((mx / max(1, width)) - 0.5) * 2.0 * GAZE_STRENGTH
            target_gy = ((my / max(1, height)) - 0.5) * 2.0 * (GAZE_STRENGTH * 0.65)

            smooth = min(1.0, dt * 8.0)
            gaze_x += (target_gx - gaze_x) * smooth
            gaze_y += (target_gy - gaze_y) * smooth

            surf = build_scanline_surface(rgb, luma, t, reveal, gaze_x, gaze_y)
            screen.blit(surf, (0, 0))
            pygame.display.flip()
    finally:
        stop_background_song(audio_holder)
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    main()