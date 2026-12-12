"""Tests for the AI image endpoint, with the OpenAI call replaced by a fake."""

import base64
import io
import unittest
from unittest import mock

import asyncio

from fastapi import HTTPException
from PIL import Image

from routers import image


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sprite_png(background=(0, 0, 0, 0)) -> bytes:
    """1024x1024 picture with a 200x400 red figure in the middle."""
    img = Image.new("RGBA", (1024, 1024), background)
    img.paste((255, 0, 0, 255), (412, 312, 612, 712))
    return _png(img)


def _decode(item) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(item["image_base64"])))


REFERENCE = base64.b64encode(_sprite_png()).decode()


class ImageEndpointTest(unittest.TestCase):
    def setUp(self):
        image.quota = image._DailyQuota()
        self.calls = []

    def generate(self, **fields):
        """Call the endpoint as user-1; returns (status, body) like an HTTP response would."""
        try:
            res = asyncio.run(image.generate_image(image.ImageRequest(**fields), user_id="user-1"))
            return 200, res.model_dump()
        except HTTPException as e:
            return e.status_code, {"detail": e.detail}

    def quota_left(self):
        return asyncio.run(image.image_quota(user_id="user-1"))

    def fake_openai(self, pngs, svg=None):
        """PNG requests get `pngs`; SVG requests get `svg` (bytes), or fail when it is an exception."""
        async def fake(mode, prompt, n, reference, output_format="png"):
            self.calls.append({"mode": mode, "prompt": prompt, "n": n, "reference": reference,
                               "format": output_format})
            if output_format == "svg":
                if isinstance(svg, Exception) or svg is None:
                    raise svg or HTTPException(status_code=502, detail="generation_failed")
                return [svg] * n
            return pngs[:n]
        return mock.patch.object(image, "call_openai", fake)

    def test_sprite_is_trimmed_to_240px_with_transparent_background(self):
        with self.fake_openai([_sprite_png(), _sprite_png()]):
            status, body = self.generate(**{
                "mode": "sprite", "prompt": "뛰는 모습", "reference_png": "data:image/png;base64," + REFERENCE,
            })
        self.assertEqual(status, 200, body)
        self.assertEqual(len(body["images"]), 2)
        self.assertEqual(body["remaining"], 19)
        first = body["images"][0]
        self.assertEqual((first["width"], first["height"]), (120, 240))
        self.assertEqual((first["rotation_center_x"], first["rotation_center_y"]), (60, 120))
        self.assertEqual(_decode(first).mode, "RGBA")
        self.assertIn("뛰는 모습", self.calls[0]["prompt"])
        self.assertIsNotNone(self.calls[0]["reference"])

    def test_sprite_with_white_background_is_made_transparent(self):
        with self.fake_openai([_sprite_png(background=(255, 255, 255, 255))]):
            status, body = self.generate(**{
                "mode": "sprite", "prompt": "jumping", "reference_png": REFERENCE,
            })
        first = body["images"][0]
        self.assertEqual((first["width"], first["height"]), (120, 240))
        self.assertEqual(_decode(first).getpixel((0, 0))[0], 255)  # the figure fills the trimmed box

    def test_backdrop_is_960x720(self):
        wide = _png(Image.new("RGB", (1536, 1024), (100, 150, 200)))
        with self.fake_openai([wide]):
            status, body = self.generate(**{"mode": "backdrop", "prompt": "snowy park"})
        self.assertEqual(status, 200, body)
        first = body["images"][0]
        self.assertEqual((first["width"], first["height"]), (960, 720))
        self.assertEqual((first["rotation_center_x"], first["rotation_center_y"]), (480, 360))
        self.assertIn("character can stand there", self.calls[0]["prompt"])

    def test_sprite_needs_a_reference(self):
        status, body = self.generate(**{"mode": "sprite", "prompt": "running"})
        self.assertEqual(status, 400)
        self.assertEqual(body["detail"], "missing_reference")

    def test_blocked_words_are_refused_before_calling_openai(self):
        with self.fake_openai([]):
            status, body = self.generate(**{"mode": "backdrop", "prompt": "피범벅 교실"})
        self.assertEqual(status, 422)
        self.assertEqual(body["detail"], "blocked_prompt")
        self.assertEqual(self.calls, [])

    def test_daily_limit(self):
        wide = _png(Image.new("RGB", (1536, 1024)))
        with mock.patch.dict("os.environ", {"IMAGE_DAILY_LIMIT_PER_USER": "2"}), self.fake_openai([wide]):
            codes = [self.generate(**{"mode": "backdrop", "prompt": "sea"})[0]
                     for _ in range(3)]
            quota = self.quota_left()
        self.assertEqual(codes, [200, 200, 429])
        self.assertEqual(quota, {"remaining": 0, "limit": 2})

    def test_failed_generation_does_not_use_up_the_allowance(self):
        async def failing(*args):
            raise HTTPException(status_code=502, detail="generation_failed")
        with mock.patch.object(image, "call_openai", failing):
            status, body = self.generate(**{"mode": "backdrop", "prompt": "sea"})
        self.assertEqual(status, 502)
        self.assertEqual(self.quota_left()["remaining"], 20)

    def test_missing_api_key_reports_not_configured(self):
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            status, body = self.generate(**{"mode": "backdrop", "prompt": "sea"})
        self.assertEqual(status, 503)
        self.assertEqual(body["detail"], "not_configured")


if __name__ == "__main__":
    unittest.main()


SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><circle cx="512" cy="512" r="200"/></svg>'


class SvgSpriteTest(ImageEndpointTest):
    """Sprites are vector by default, one request per candidate, with a PNG fallback."""

    def test_sprite_is_svg_by_default(self):
        with self.fake_openai([_sprite_png()], svg=SVG):
            status, body = self.generate(mode="sprite", prompt="running", reference_png=REFERENCE)
        self.assertEqual(status, 200, body)
        self.assertEqual([i["format"] for i in body["images"]], ["svg", "svg"])
        self.assertEqual(base64.b64decode(body["images"][0]["image_base64"]), SVG)
        self.assertEqual([(c["format"], c["n"]) for c in self.calls], [("svg", 1), ("svg", 1)])

    def test_falls_back_to_png_when_svg_fails(self):
        with self.fake_openai([_sprite_png(), _sprite_png()], svg=None):
            status, body = self.generate(mode="sprite", prompt="running", reference_png=REFERENCE)
        self.assertEqual(status, 200, body)
        self.assertEqual([i["format"] for i in body["images"]], ["png", "png"])
        self.assertEqual(self.calls[-1]["format"], "png")

    def test_falls_back_to_png_when_svg_is_not_svg(self):
        with self.fake_openai([_sprite_png(), _sprite_png()], svg=b"not an svg"):
            status, body = self.generate(mode="sprite", prompt="running", reference_png=REFERENCE)
        self.assertEqual([i["format"] for i in body["images"]], ["png", "png"])

    def test_moderation_in_svg_is_not_retried_as_png(self):
        blocked = HTTPException(status_code=422, detail="moderation_blocked")
        with self.fake_openai([_sprite_png()], svg=blocked):
            status, body = self.generate(mode="sprite", prompt="running", reference_png=REFERENCE)
        self.assertEqual((status, body["detail"]), (422, "moderation_blocked"))
        self.assertTrue(all(c["format"] == "svg" for c in self.calls))
