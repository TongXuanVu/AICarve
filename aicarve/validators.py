"""Validator cho ba dinh dang. Day la trong tai cuoi cung cua carver.

Mot phuong an ghep chi duoc chap nhan khi validator giai ma duoc, khong phai
khi mo hinh tu tin. Y nay lay tu fast object validation cua Garfinkel: phai co
cach kiem chung nhanh va chat thi viec thu nhieu phuong an ghep moi co nghia.

Chat o day nghia la ba dieu: dung dau file, giai ma duoc toan bo, va ket thuc
dung tai cuoi du lieu. Thieu dieu thu ba thi mot ban thua duoi rac van lot,
va do la cach so lieu bi thoi phong.
"""

from __future__ import annotations

import io
import logging
import re
import struct
import warnings
import zipfile

from PIL import Image

for _name in ("pypdf", "PyPDF2", "pypdf._reader", "PIL"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

SIGNATURES = {
    "jpg": (b"\xFF\xD8\xFF", b"\xFF\xD9"),
    "pdf": (b"%PDF-", b"%%EOF"),
    "zip": (b"PK\x03\x04", b"PK\x05\x06"),
}

FOOTER_TAIL = {"jpg": 2, "pdf": 6, "zip": 22}
MAX_SIZE = {"jpg": 4 << 20, "pdf": 8 << 20, "zip": 8 << 20}

STANDALONE = {0x01, *range(0xD0, 0xD8)}


def jpeg_structure_ok(data: bytes) -> bool:
    """Di qua tung marker JPEG, xem EOI co nam dung cuoi du lieu khong."""
    if len(data) < 4 or not data.startswith(b"\xFF\xD8"):
        return False
    pos = 2
    n = len(data)
    while pos < n:
        if data[pos] != 0xFF:
            return False
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return False
        marker = data[pos]
        pos += 1
        if marker == 0xD9:                      # EOI
            return pos == n
        if marker in STANDALONE:
            continue
        if pos + 2 > n:
            return False
        seglen = struct.unpack(">H", data[pos:pos + 2])[0]
        if seglen < 2 or pos + seglen > n:
            return False
        if marker == 0xDA:                      # SOS, sau do la du lieu nen
            pos += seglen
            # Trong du lieu nen, moi byte 0xFF chi duoc di kem 0x00 (byte don),
            # 0xFF (byte dem), restart marker D0-D7, hoac mot marker hop le
            # mo doan moi. Gap bat ky thu gi khac la du lieu da bi ghep nham.
            # Day la cho loc manh nhat: rac ngau nhien hau nhu luon co 0xFF
            # dung truoc mot byte vo nghia.
            while pos < n - 1:
                if data[pos] != 0xFF:
                    pos += 1
                    continue
                nxt = data[pos + 1]
                if nxt == 0x00 or nxt == 0xFF or 0xD0 <= nxt <= 0xD7:
                    pos += 2
                    continue
                if nxt in (0xC4, 0xDA, 0xDD, 0xD9, 0xDB, 0xDC):
                    break
                return False
            else:
                return False
        else:
            pos += seglen
    return False


SEAM_LIMIT = 8.0


def jpeg_seam_score(im) -> float:
    """Do vet noi tren anh da giai ma.

    Hai manh JPEG cua hai anh khac nhau ghep lai van la mot JPEG hop le ve mat
    cau truc, vi du lieu nen khong co checksum. Cho duy nhat nhin ra duoc la
    anh giai ma bi rach ngang tai cho noi, va tu do tro di mau thuong lech han
    do bo du doan DC bi sai. Chi so nay lay do lech hang lon nhat chia cho do
    lech trung vi, nen anh binh thuong cho so nho con anh bi rach cho so lon.
    """
    import numpy as np

    a = np.asarray(im.convert("L"), dtype=np.float32)
    if a.shape[0] < 8:
        return 0.0
    d = np.abs(np.diff(a, axis=0)).mean(axis=1)
    return float(d.max() / (float(np.median(d)) + 1e-3))


def validate_jpg(data: bytes) -> bool:
    if not data.startswith(b"\xFF\xD8\xFF") or not jpeg_structure_ok(data):
        return False
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return jpeg_seam_score(im) <= SEAM_LIMIT
    except Exception:
        return False


def validate_zip(data: bytes) -> bool:
    if not data.startswith(b"PK\x03\x04"):
        return False
    idx = data.rfind(b"PK\x05\x06")
    if idx < 0 or idx + 22 > len(data):
        return False
    comment_len = struct.unpack("<H", data[idx + 20:idx + 22])[0]
    if idx + 22 + comment_len != len(data):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.testzip() is not None:
                return False
            return len(z.namelist()) > 0
    except Exception:
        return False


def pdf_startxref_ok(data: bytes) -> bool:
    """startxref phai tro toi dung cho bang xref hoac mot doi tuong.

    Day la cho bat duoc ban ghep nham: offset ghi trong duoi file duoc tinh
    theo file goc, nen khi dau file bi thay bang manh cua file khac co do dai
    khac thi no tro vao giua hu khong.
    """
    idx = data.rfind(b"startxref")
    if idx < 0:
        return False
    tok = data[idx + 9:idx + 40].strip().split()
    if not tok or not tok[0].isdigit():
        return False
    pos = int(tok[0])
    if not (0 < pos < len(data)):
        return False
    window = data[pos:pos + 40].lstrip()
    if window.startswith(b"xref"):
        return True
    return re.match(rb"\d+\s+\d+\s+obj", window) is not None


def validate_pdf(data: bytes) -> bool:
    if not data.startswith(b"%PDF-"):
        return False
    if data.rstrip(b"\r\n \t")[-5:] != b"%%EOF":
        return False
    if not pdf_startxref_ok(data):
        return False
    try:
        from pypdf import PdfReader

        r = PdfReader(io.BytesIO(data), strict=False)
        n = len(r.pages)
        if n == 0:
            return False
        r.pages[0].extract_text()
        return True
    except Exception:
        return False


VALIDATORS = {"jpg": validate_jpg, "pdf": validate_pdf, "zip": validate_zip}


def validate(ftype: str, data: bytes) -> bool:
    return VALIDATORS[ftype](data)


def weak_check(ftype: str, data: bytes) -> bool:
    head, foot = SIGNATURES[ftype]
    return data.startswith(head) and foot in data[-4096:]
