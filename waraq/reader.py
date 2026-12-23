import base64
import io
import json
import math
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps


PROMPT = "Transcribe the Urdu text in this image exactly. Output only the text."
MAX_PIXELS = 1_254_400
MIN_PIXELS = 65_536
MAX_TOKENS = 2048
CONTEXT = 4096
GLYPH = 48.0
MAX_SCALE = 4.0
CELL = 32
URDU_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
FENCE_OPEN = re.compile(r"^\s*```[^\n]*\n?")
FENCE_CLOSE = re.compile(r"\n?```\s*$")
CHAR_REPEAT = re.compile(r"(.)\1{29,}")
DIGITS = re.compile(r"[0-9٠-٩۰-۹]")
DIGIT_RUN = re.compile(r"(.{2,24}?)\1{7,}")


def glyph_height(image):
    gray = np.array(image.convert("L"))
    if gray.size == 0:
        return float(image.height)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    height, width = gray.shape
    rows = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 8), 1))
    columns = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, height // 4)))
    rules = cv2.bitwise_or(cv2.morphologyEx(binary, cv2.MORPH_OPEN, rows),
                           cv2.morphologyEx(binary, cv2.MORPH_OPEN, columns))
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.subtract(binary, rules), connectivity=8)
    heights = []
    for index in range(1, count):
        w, h, area = (int(stats[index, key]) for key in (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        if area >= 4 and h >= 3 and w >= 2 and not (h > height * 0.9 and w > width * 0.9):
            heights.append(h)
    return float(np.percentile(heights, 80)) if heights else float(image.height)


def pad_long(image):
    image = image.convert("RGB")
    w, h = image.size
    if max(w, h) <= 150 * min(w, h):
        return image
    fill = (int(np.percentile(np.asarray(image.convert("L")), 80)),) * 3
    if w > h:
        extra = math.ceil(w / 150) - h
        return ImageOps.expand(image, (0, extra // 2, 0, extra - extra // 2), fill=fill)
    extra = math.ceil(h / 150) - w
    return ImageOps.expand(image, (extra // 2, 0, extra - extra // 2, 0), fill=fill)


def shrink(width, height):
    if width * height <= MAX_PIXELS:
        return width, height
    ratio = math.sqrt(MAX_PIXELS / (width * height))
    w, h = max(1, math.floor(width * ratio)), max(1, math.floor(height * ratio))
    while w * h > MAX_PIXELS and max(w, h) > 1:
        if w >= h:
            w -= 1
        else:
            h -= 1
    return w, h


def enlarge(image):
    image = pad_long(image)
    size = image.size
    glyph = glyph_height(image)
    if 0 < glyph < GLYPH:
        scale = min(MAX_SCALE, GLYPH / glyph)
        if scale > 1.02:
            size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    size = shrink(*size)
    return image if size == image.size else image.resize(size, Image.Resampling.LANCZOS)


def grid(width, height):
    w, h = max(CELL, round(width / CELL) * CELL), max(CELL, round(height / CELL) * CELL)
    if w * h < MIN_PIXELS:
        ratio = math.sqrt(MIN_PIXELS / (width * height))
        w, h = math.ceil(width * ratio / CELL) * CELL, math.ceil(height * ratio / CELL) * CELL
    return w, h


def prepare(image):
    image = enlarge(image)
    size = grid(*image.size)
    return image if size == image.size else image.resize(size, Image.Resampling.BICUBIC)


def threshold(gray):
    counts = np.bincount(gray.ravel(), minlength=256).astype(float)
    weights = counts.cumsum()[:-1]
    moments = (counts * np.arange(256)).cumsum()
    below = weights * (gray.size - weights)
    score = np.zeros_like(weights)
    np.divide((moments[-1] * weights - moments[:-1] * gray.size) ** 2, below, out=score, where=below > 0)
    return int(score.argmax()) + 1


def split_bands(image):
    gray = np.asarray(image.convert("L"))
    if not gray.size or gray.min() == gray.max():
        return []
    counts = np.count_nonzero(gray < threshold(gray), axis=1)
    inked = np.flatnonzero(counts > 0.02 * counts.max())
    cuts = np.flatnonzero(np.diff(inked) >= 3) + 1
    spans = [(int(rows[0]), int(rows[-1]) + 1) for rows in np.split(inked, cuts)]
    short = 0.4 * np.median([bottom - top for top, bottom in spans])
    i = 0
    while len(spans) > 1 and i < len(spans):
        top, bottom = spans[i]
        if bottom - top >= short:
            i += 1
            continue
        above = top - spans[i - 1][1] if i else float("inf")
        below = spans[i + 1][0] - bottom if i + 1 < len(spans) else float("inf")
        if above <= below:
            i -= 1
        spans[i:i + 2] = [(spans[i][0], spans[i + 1][1])]
    boxes = [(0, max(0, top - 4), image.width, min(image.height, bottom + 4)) for top, bottom in spans]
    while len(boxes) > 60:
        n = min(len(boxes) // 2, len(boxes) - 60) * 2
        boxes = [(0, boxes[i][1], image.width, boxes[i + 1][3]) for i in range(0, n, 2)] + boxes[n:]
    return boxes


def digit_runs(text):
    masked = DIGITS.sub("#", text)
    start = 0
    while (digit := masked.find("#", start)) >= 0:
        match = DIGIT_RUN.search(masked, max(start, digit - 23))
        if match is None:
            return
        if "#" in match[1]:
            yield match
            start = match.end()
        else:
            start = match.start() + 1


def digit_loop(text):
    return any(digit_runs(text[-400:]))


def trim_digit_loop(text):
    pieces, start = [], 0
    for match in digit_runs(text):
        pieces.append(text[start:match.end(1)])
        start = match.end()
    return "".join(pieces) + text[start:]


def collapse(words):
    changed = False
    again = True
    while again:
        again = False
        for n in range(1, 13):
            if len(words) < n * 4:
                continue
            out, i, found = [], 0, False
            while i < len(words):
                if i + n * 4 <= len(words):
                    chunk, k = words[i:i + n], 1
                    while i + (k + 1) * n <= len(words) and words[i + k * n:i + (k + 1) * n] == chunk:
                        k += 1
                    if k >= 4:
                        out.extend(chunk)
                        i += k * n
                        found = True
                        continue
                out.append(words[i])
                i += 1
            if found:
                words, changed, again = out, True, True
                break
    return words, changed


def clean(text):
    text = text.strip()
    if text.startswith("```"):
        text = FENCE_CLOSE.sub("", FENCE_OPEN.sub("", text)).strip()
    short = CHAR_REPEAT.sub(lambda match: match[1], text)
    looped = short != text
    text = short
    lines = text.splitlines()
    if len(lines) > 1:
        results = [(line, *collapse(line.split())) for line in lines]
        if any(changed for _, _, changed in results):
            text = "\n".join(" ".join(words) if changed else line for line, words, changed in results)
            looped = True
    words, changed = collapse(text.split())
    if changed:
        text, looped = " ".join(words), True
    return text.strip(), looped


def repeats(steps):
    if len(steps) >= 12 and len(set(steps[-12:])) == 1:
        return True
    for n in range(2, 17):
        if len(steps) >= 4 * n and all(steps[-(k + 1) * n:-k * n] == steps[-n:] for k in range(1, 4)):
            return True
    return False


class Reader:
    def __init__(self, server, model, projector, port=0, log=None, options=()):
        self.command = [str(server), "-m", str(model), "--mmproj", str(projector), "-c", str(CONTEXT),
                        "-np", "1", "-ngl", "99", "--host", "127.0.0.1", *options]
        self.port = port
        self.log = log
        self.client = requests.Session()
        self.client.trust_env = False
        self.process = None

    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", self.port))
            self.port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        stream = open(self.log, "ab") if self.log else subprocess.DEVNULL
        try:
            self.process = subprocess.Popen(self.command + ["--port", str(self.port)], stdin=subprocess.DEVNULL,
                                            stdout=stream, stderr=subprocess.STDOUT,
                                            env={"LLAMA_ARG_CACHE_RAM": "0", **os.environ})
        finally:
            if self.log:
                stream.close()
        try:
            self.marker = self.wait()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def wait(self, seconds=600):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server stopped with code {self.process.returncode}. See {self.log}")
            try:
                if self.client.get(self.url + "/health", timeout=5).ok:
                    return self.client.get(self.url + "/props", timeout=30).json()["media_marker"]
            except (requests.ConnectionError, requests.Timeout):
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server did not start")

    def close(self):
        self.client.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def generate(self, image, band=False):
        buffer = io.BytesIO()
        image.save(buffer, "PNG", compress_level=1)
        prompt = f"<|im_start|>user\n{self.marker}{PROMPT}<|im_end|>\n<|im_start|>assistant\n"
        body = dict(prompt=dict(prompt_string=prompt,
                                multimodal_data=[base64.b64encode(buffer.getvalue()).decode("ascii")]),
                    n_predict=MAX_TOKENS, temperature=0, top_k=1, stream=True, cache_prompt=False)
        steps, pieces, tokens = [], [], 0
        with self.client.post(self.url + "/completion", json=body, stream=True, timeout=(30, 900)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=None):
                if not line.startswith(b"data: "):
                    if line.startswith(b"error"):
                        raise RuntimeError(line.decode("utf-8", "replace"))
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(event["error"].get("message", "llama-server error"))
                tokens = event.get("tokens_predicted", tokens)
                if event.get("stop"):
                    if event.get("truncated"):
                        raise RuntimeError("Reading ran out of context")
                    self.prompt_tokens = event["tokens_evaluated"]
                    return "".join(pieces), tokens, False, event["stop_type"] == "limit"
                if not event.get("tokens"):
                    continue
                steps.extend(event["tokens"])
                pieces.append(event["content"])
                if repeats(steps) or (len(steps) >= 24 and len(steps) % 8 == 0 and self.looped(pieces, band)):
                    return "".join(pieces), tokens, True, False
        raise RuntimeError("llama-server closed the reading early")

    def looped(self, pieces, band):
        if clean("".join(pieces[-160:]))[1]:
            return True
        return band and digit_loop("".join(pieces))

    def decode(self, image, band=False):
        raw, tokens, stopped, capped = self.generate(prepare(image), band)
        text, looped = clean(raw)
        looped |= stopped
        if band:
            looped |= digit_loop(raw)
            if looped or capped:
                text, _ = clean(trim_digit_loop(raw))
        return text, tokens, looped, capped

    def read(self, image):
        page = image.convert("RGB")
        text, tokens, looped, capped = self.decode(page)
        result = dict(tokens=tokens, looped=looped, capped=capped, bands=0)
        if looped or capped or digit_loop(text):
            boxes = split_bands(page)
            if len(boxes) < 2:
                text, _ = clean(trim_digit_loop(text))
            else:
                pieces = [self.decode(page.crop(box), band=True) for box in boxes]
                text = "\n".join(piece[0] for piece in pieces if piece[0])
                result.update(tokens=tokens + sum(piece[1] for piece in pieces), bands=len(boxes))
        return dict(result, text=text.translate(URDU_DIGITS))


def read_file(reader, path):
    with Image.open(Path(path)) as image:
        return reader.read(ImageOps.exif_transpose(image))
