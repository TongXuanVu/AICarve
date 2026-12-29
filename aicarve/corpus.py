"""Sinh corpus tep de dung anh dia thuc nghiem.

Du lieu tu sinh chu khong tai govdocs1, vi hai ly do. Mot la de do an chay
duoc ngay tren may khac ma khong can tai 300 GB. Hai la de biet chac khong co
tep nao vua nam trong tap huan luyen vua nam trong anh dia dem do.

Muon doi sang govdocs1 that thi thay ham build_corpus bang ham doc thu muc,
giu nguyen cau truc tra ve.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import random
import struct
import wave
import zipfile
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

WORDS = (
    "du lieu khoi phuc phan manh cluster header footer validator entropy byte "
    "anh dia bang cap phat he thong tep bao mat kiem tra mo hinh hoc may carving "
    "ground truth chinh xac thu hang cong cu danh gia thuc nghiem bao cao"
).split()

TARGET_TYPES = ("jpg", "pdf", "zip")
FILLER_TYPES = ("txt", "csv", "html", "bmp", "wav")


@dataclass
class CorpusFile:
    name: str
    ftype: str
    data: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def _sentence(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def _photo(rng: random.Random, w: int, h: int) -> Image.Image:
    """Anh giong anh chup: nen gradient, vai hinh khoi, nhieu hat."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    c0 = [rng.randrange(256) for _ in range(3)]
    c1 = [rng.randrange(256) for _ in range(3)]
    for y in range(h):
        t = y / max(1, h - 1)
        row = tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))
        for x in range(w):
            px[x, y] = row
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randrange(4, 12)):
        x0, y0 = rng.randrange(w), rng.randrange(h)
        x1, y1 = x0 + rng.randrange(10, w // 2), y0 + rng.randrange(10, h // 2)
        fill = tuple(rng.randrange(256) for _ in range(3))
        if rng.random() < 0.5:
            draw.ellipse([x0, y0, x1, y1], fill=fill)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=fill)
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.5)))
    px = img.load()
    for _ in range((w * h) // 6):
        x, y = rng.randrange(w), rng.randrange(h)
        r, g, b = px[x, y]
        d = rng.randrange(-28, 29)
        px[x, y] = (max(0, min(255, r + d)), max(0, min(255, g + d)),
                    max(0, min(255, b + d)))
    return img


def make_jpg(rng: random.Random, idx: int) -> CorpusFile:
    w = rng.choice((320, 480, 640, 800))
    h = rng.choice((240, 360, 480, 600))
    buf = io.BytesIO()
    _photo(rng, w, h).save(buf, format="JPEG", quality=rng.choice((62, 75, 85, 92)))
    return CorpusFile(f"IMG{idx:04d}.JPG", "jpg", buf.getvalue())


def make_pdf(rng: random.Random, idx: int) -> CorpusFile:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for _ in range(rng.randrange(1, 6)):
        c.setFont("Helvetica-Bold", 14)
        c.drawString(56, 780, _sentence(rng, 5))
        c.setFont("Helvetica", 10)
        y = 750
        for _ in range(rng.randrange(14, 34)):
            c.drawString(56, y, _sentence(rng, rng.randrange(7, 13)))
            y -= 14
            if y < 70:
                break
        if rng.random() < 0.5:
            img = _photo(rng, 240, 160)
            tmp = io.BytesIO()
            img.save(tmp, format="PNG")
            tmp.seek(0)
            c.drawImage(__import__("reportlab.lib.utils", fromlist=["ImageReader"])
                        .ImageReader(tmp), 300, 90, width=240, height=160)
        c.showPage()
    c.save()
    return CorpusFile(f"DOC{idx:04d}.PDF", "pdf", buf.getvalue())


def make_zip(rng: random.Random, idx: int) -> CorpusFile:
    """Goi OOXML rut gon, tuc la mot file ZIP that su nhu .docx."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.'
                   'org/package/2006/content-types"><Default Extension="xml" '
                   'ContentType="application/xml"/></Types>')
        body = "".join(f"<w:p><w:r><w:t>{_sentence(rng, 12)}</w:t></w:r></w:p>"
                       for _ in range(rng.randrange(30, 160)))
        z.writestr("word/document.xml",
                   '<?xml version="1.0"?><w:document xmlns:w="http://schemas.'
                   f'openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}'
                   "</w:body></w:document>")
        for k in range(rng.randrange(0, 3)):
            img = _photo(rng, 200, 150)
            tmp = io.BytesIO()
            img.save(tmp, format="JPEG", quality=80)
            z.writestr(f"word/media/image{k}.jpeg", tmp.getvalue())
    return CorpusFile(f"RPT{idx:04d}.ZIP", "zip", buf.getvalue())


def make_filler(rng: random.Random, idx: int, ftype: str) -> CorpusFile:
    if ftype == "txt":
        text = "\n".join(_sentence(rng, rng.randrange(8, 20))
                         for _ in range(rng.randrange(40, 300)))
        return CorpusFile(f"NOTE{idx:04d}.TXT", "txt", text.encode("utf-8"))
    if ftype == "csv":
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["id", "offset", "length", "type", "note"])
        for i in range(rng.randrange(60, 400)):
            w.writerow([i, rng.randrange(10 ** 7), rng.randrange(10 ** 5),
                        rng.choice(TARGET_TYPES), _sentence(rng, 3)])
        return CorpusFile(f"DATA{idx:04d}.CSV", "csv", out.getvalue().encode())
    if ftype == "html":
        rows = "".join(f"<li>{_sentence(rng, 9)}</li>" for _ in range(rng.randrange(20, 120)))
        html = f"<!doctype html><html><head><title>{_sentence(rng, 3)}</title></head>" \
               f"<body><h1>{_sentence(rng, 4)}</h1><ul>{rows}</ul></body></html>"
        return CorpusFile(f"PAGE{idx:04d}.HTM", "html", html.encode())
    if ftype == "bmp":
        buf = io.BytesIO()
        _photo(rng, rng.choice((120, 160)), rng.choice((90, 120))).save(buf, format="BMP")
        return CorpusFile(f"PIC{idx:04d}.BMP", "bmp", buf.getvalue())
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wv:
        wv.setnchannels(1)
        wv.setsampwidth(2)
        wv.setframerate(8000)
        n = rng.randrange(8000, 40000)
        freq = rng.uniform(120, 900)
        frames = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / 8000)
                                                + rng.randrange(-900, 900)))
                          for i in range(n))
        wv.writeframes(frames)
    return CorpusFile(f"SND{idx:04d}.WAV", "wav", buf.getvalue())


def build_corpus(seed: int, n_per_target: int, n_filler: int) -> list[CorpusFile]:
    rng = random.Random(seed)
    files: list[CorpusFile] = []
    for i in range(n_per_target):
        files.append(make_jpg(rng, i))
        files.append(make_pdf(rng, i))
        files.append(make_zip(rng, i))
    for i in range(n_filler):
        files.append(make_filler(rng, i, FILLER_TYPES[i % len(FILLER_TYPES)]))
    rng.shuffle(files)
    return files
