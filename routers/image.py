"""
AI image generation for costumes and backdrops (OpenAI Images API).

- mode "sprite": the selected costume is sent as a reference image and the
  model redraws the same character doing something else ("running").
  By default the result is an SVG (vector) costume, so it stays sharp at any
  size; the editor fits it to 120px. Each SVG candidate is its own request
  (the API allows n=1 for SVG). If SVG output fails, it falls back to a
  transparent PNG trimmed to its content, longest side 240px, used as a
  bitmapResolution 2 costume (shown at 120px like the built-in Zappy).
- mode "backdrop": a landscape picture is generated, center-cropped to 4:3
  and resized to 960x720 (a bitmapResolution 2 backdrop).

Only signed-in users can call it (the editor already requires sign-in).
Each user gets a daily allowance and the whole service a daily cap, both
counted in memory and reset at midnight in Korea; a restart resets them.
"""

import asyncio
import base64
import io
import logging
import os
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Dict, List, Literal, Optional, Tuple

import httpx
from fastapi import APIRouter, Depends, HTTPException
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from auth import get_current_user_id

router = APIRouter()
# uvicorn configures this logger at INFO, so these lines reach the Railway logs
log = logging.getLogger("uvicorn.error")

OPENAI_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/images"
OPENAI_TIMEOUT_S = 180

SPRITE_LONGEST_SIDE = 240
BACKDROP_SIZE = (960, 720)
# Pixels at or below this alpha count as background when trimming a sprite
ALPHA_THRESHOLD = 8

# Reference costumes larger than this are refused (base64 of a PNG)
MAX_REFERENCE_B64 = 8_000_000

# Fixed offset: Korea has no daylight saving, and this needs no tz database on the server
KST = timezone(timedelta(hours=9))

# Words that are never sent to the image model. The model also applies its
# own safety checks; this only catches the obvious cases early with a
# friendlier message.
BLOCKED_WORDS = [
    "nude", "naked", "sex", "porn", "blood", "gore", "kill", "gun", "drug",
    "알몸", "누드", "야한", "섹스", "피범벅", "죽이", "살인", "총을", "마약", "자살",
]


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class ImageRequest(BaseModel):
    mode: Literal["sprite", "backdrop"]
    prompt: str = Field(min_length=1, max_length=200)
    # Base64 PNG of the selected costume (sprite mode only); a data: URL prefix is allowed
    reference_png: Optional[str] = None
    # Backdrop mode: keep the lower middle free so a sprite can stand there
    keep_center_empty: bool = True


class GeneratedImage(BaseModel):
    image_base64: str
    # "svg": UTF-8 SVG text, which the editor fits and centers itself (sizes are 0)
    format: Literal["png", "svg"] = "png"
    width: int
    height: int
    rotation_center_x: int
    rotation_center_y: int


class ImageResponse(BaseModel):
    images: List[GeneratedImage]
    remaining: int


class _DailyQuota:
    """Per-user and service-wide counters that reset every day (Korean time)."""

    def __init__(self):
        self._lock = Lock()
        self._day = None
        self._per_user: Dict[str, int] = {}
        self._total = 0

    def _roll(self):
        today = datetime.now(KST).date()
        if today != self._day:
            self._day = today
            self._per_user = {}
            self._total = 0

    def take(self, user_id: str, user_limit: int, total_limit: int) -> int:
        """Reserve one request; returns how many the user has left afterwards."""
        with self._lock:
            self._roll()
            used = self._per_user.get(user_id, 0)
            if used >= user_limit:
                raise HTTPException(status_code=429, detail="daily_limit")
            if self._total >= total_limit:
                raise HTTPException(status_code=429, detail="service_limit")
            self._per_user[user_id] = used + 1
            self._total += 1
            return user_limit - used - 1

    def give_back(self, user_id: str):
        """Undo a reservation when generation failed, so failures are free."""
        with self._lock:
            if self._per_user.get(user_id, 0) > 0:
                self._per_user[user_id] -= 1
                self._total = max(0, self._total - 1)

    def remaining(self, user_id: str, user_limit: int) -> int:
        with self._lock:
            self._roll()
            return max(0, user_limit - self._per_user.get(user_id, 0))


quota = _DailyQuota()


def _limits() -> Tuple[int, int]:
    return _env_int("IMAGE_DAILY_LIMIT_PER_USER", 20), _env_int("IMAGE_DAILY_LIMIT_TOTAL", 500)


def _is_blocked(prompt: str) -> bool:
    text = prompt.lower()
    return any(word in text for word in BLOCKED_WORDS)


def sprite_prompt(action: str) -> str:
    return (
        "Redraw the exact same character from the reference image, now: "
        f"{action}. Keep the same character design, body shape, face, colors, "
        "outline thickness and art style, as if it were another frame of the same cartoon. "
        "Keep every part and accessory the character already has (for example rings, hats, "
        "clothes, badges and straps) exactly as in the reference; only add or change what "
        "the description asks for. "
        "One character only, full body, centered. No background: nothing behind the character, "
        "no ground, no shadow, no text."
    )


def backdrop_prompt(description: str, keep_center_empty: bool) -> str:
    prompt = (
        f"A background scene for a children's coding game stage: {description}. "
        "Cute flat cartoon illustration with thick soft brown outlines and gentle pastel colors, "
        "landscape composition filled edge to edge. "
        "No people, characters or animals unless the description asks for them; "
        "no words or letters unless the description asks for them."
    )
    if keep_center_empty:
        prompt += " Keep the lower middle of the picture open and uncluttered so a character can stand there."
    return prompt


def _decode_reference(data: Optional[str]) -> bytes:
    if not data:
        raise HTTPException(status_code=400, detail="missing_reference")
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    if len(data) > MAX_REFERENCE_B64:
        raise HTTPException(status_code=400, detail="reference_too_large")
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="bad_reference")
    return raw


def _clear_opaque_background(img: Image.Image) -> Image.Image:
    """If the model returned a solid background anyway, flood-fill it from the corners to transparent."""
    w, h = img.size
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    if any(img.getpixel(c)[3] <= ALPHA_THRESHOLD for c in corners):
        return img
    for corner in corners:
        if img.getpixel(corner)[3] > ALPHA_THRESHOLD:
            ImageDraw.floodfill(img, corner, (0, 0, 0, 0), thresh=40)
    return img


def process_sprite(png: bytes) -> GeneratedImage:
    img = Image.open(io.BytesIO(png)).convert("RGBA")
    img = _clear_opaque_background(img)
    alpha = img.getchannel("A").point(lambda a: 255 if a > ALPHA_THRESHOLD else 0)
    bbox = alpha.getbbox()
    if bbox:
        img = img.crop(bbox)
    scale = SPRITE_LONGEST_SIDE / max(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    img = img.resize(size, Image.LANCZOS)
    return _encode(img, img.width // 2, img.height // 2)


def process_backdrop(png: bytes) -> GeneratedImage:
    img = Image.open(io.BytesIO(png)).convert("RGB")
    target_ratio = BACKDROP_SIZE[0] / BACKDROP_SIZE[1]
    if img.width / img.height > target_ratio:
        new_w = round(img.height * target_ratio)
        left = (img.width - new_w) // 2
        img = img.crop((left, 0, left + new_w, img.height))
    else:
        new_h = round(img.width / target_ratio)
        top = (img.height - new_h) // 2
        img = img.crop((0, top, img.width, top + new_h))
    img = img.resize(BACKDROP_SIZE, Image.LANCZOS)
    return _encode(img, BACKDROP_SIZE[0] // 2, BACKDROP_SIZE[1] // 2)


def process_svg(data: bytes) -> GeneratedImage:
    """Check the model returned an SVG document; the editor sanitizes, fits and centers it."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("SVG output is not UTF-8")
    if "<svg" not in text[:2000]:
        raise ValueError("SVG output has no <svg> element")
    return GeneratedImage(
        image_base64=base64.b64encode(data).decode("ascii"),
        format="svg",
        width=0,
        height=0,
        rotation_center_x=0,
        rotation_center_y=0,
    )


def _encode(img: Image.Image, cx: int, cy: int) -> GeneratedImage:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return GeneratedImage(
        image_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
        width=img.width,
        height=img.height,
        rotation_center_x=cx,
        rotation_center_y=cy,
    )


async def call_openai(mode: str, prompt: str, n: int, reference: Optional[bytes],
                      output_format: str = "png") -> List[bytes]:
    """Call the OpenAI Images API and return the bytes (PNG, or SVG text) of each image."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise HTTPException(status_code=503, detail="not_configured")
    # gpt-image-1 was shut down in October 2026; Flare is OpenAI's fast default image model
    model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2.6-flare")
    quality = os.environ.get("OPENAI_IMAGE_QUALITY", "medium")
    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(timeout=OPENAI_TIMEOUT_S) as client:
        if mode == "sprite":
            data = {
                "model": model,
                "prompt": prompt,
                "n": str(n),
                "size": "1024x1024",
                "quality": quality,
                "output_format": output_format,
            }
            # Transparency is a raster option; SVG output simply has no background shapes
            if output_format == "png":
                data["background"] = "transparent"
            response = await client.post(
                f"{OPENAI_URL}/edits",
                headers=headers,
                data=data,
                files=[("image[]", ("costume.png", reference, "image/png"))],
            )
        else:
            response = await client.post(
                f"{OPENAI_URL}/generations",
                headers=headers,
                json={
                    "model": model,
                    "prompt": prompt,
                    "n": n,
                    "size": "1536x1024",
                    "quality": quality,
                    "output_format": "png",
                },
            )

    if response.status_code != 200:
        try:
            error = response.json().get("error", {})
        except ValueError:
            error = {}
        log.warning("OpenAI image error %s: %s", response.status_code, error)
        if error.get("code") == "moderation_blocked":
            raise HTTPException(status_code=422, detail="moderation_blocked")
        raise HTTPException(status_code=502, detail="generation_failed")

    return [base64.b64decode(item["b64_json"]) for item in response.json().get("data", [])]


async def generate_sprites(prompt: str, n: int, reference: bytes) -> List[GeneratedImage]:
    """Vector costumes by default; raster ones if SVG output is turned off or fails."""
    if os.environ.get("IMAGE_SPRITE_FORMAT", "svg") == "svg":
        results = await asyncio.gather(
            *[call_openai("sprite", prompt, 1, reference, output_format="svg") for _ in range(n)],
            return_exceptions=True,
        )
        images = []
        for result in results:
            if isinstance(result, HTTPException) and result.detail == "moderation_blocked":
                raise result
            if isinstance(result, BaseException):
                log.warning("SVG sprite failed: %r", result)
                continue
            for data in result:
                try:
                    images.append(process_svg(data))
                except ValueError as e:
                    log.warning("SVG sprite unusable: %s", e)
        if images:
            return images
        log.warning("No SVG sprite came back; falling back to PNG")
    return [process_sprite(png) for png in await call_openai("sprite", prompt, n, reference)]


@router.get("/api/image/quota")
async def image_quota(user_id: str = Depends(get_current_user_id)):
    user_limit, _ = _limits()
    return {"remaining": quota.remaining(user_id, user_limit), "limit": user_limit}


@router.post("/api/image/generate", response_model=ImageResponse)
async def generate_image(request: ImageRequest, user_id: str = Depends(get_current_user_id)):
    prompt_text = request.prompt.strip()
    if not prompt_text:
        raise HTTPException(status_code=400, detail="empty_prompt")
    if _is_blocked(prompt_text):
        raise HTTPException(status_code=422, detail="blocked_prompt")

    reference = _decode_reference(request.reference_png) if request.mode == "sprite" else None
    if request.mode == "sprite":
        prompt = sprite_prompt(prompt_text)
        n = _env_int("IMAGE_SPRITE_CANDIDATES", 2)
    else:
        prompt = backdrop_prompt(prompt_text, request.keep_center_empty)
        n = _env_int("IMAGE_BACKDROP_CANDIDATES", 1)

    user_limit, total_limit = _limits()
    remaining = quota.take(user_id, user_limit, total_limit)
    # Kept so a teacher's question about an image can be traced back to its request
    log.info("image generate user=%s mode=%s prompt=%r", user_id, request.mode, prompt_text)
    try:
        if request.mode == "sprite":
            images = await generate_sprites(prompt, n, reference)
        else:
            images = [process_backdrop(png) for png in await call_openai("backdrop", prompt, n, None)]
    except HTTPException:
        quota.give_back(user_id)
        raise
    except Exception:
        log.exception("image generation failed")
        quota.give_back(user_id)
        raise HTTPException(status_code=502, detail="generation_failed")
    if not images:
        quota.give_back(user_id)
        raise HTTPException(status_code=502, detail="generation_failed")

    return ImageResponse(images=images, remaining=remaining)
