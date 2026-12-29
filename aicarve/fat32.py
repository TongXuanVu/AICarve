"""Bo tao anh dia FAT32 toi gian, co kiem soat vi tri tung cluster.

Vi sao tu viet thay vi dung mkfs.vfat: can quyet dinh chinh xac file nao nam o
cluster nao de dung bon kich ban phan manh, va can biet truoc tung byte de lam
ground truth. mkfs khong cho dieu do.

Chi ho tro ten 8.3, khong co LFN. Du cho muc dich thuc nghiem carving.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field


SECTOR = 512


@dataclass
class Extent:
    """Mot doan lien tuc cua file tren anh dia."""

    offset: int  # byte offset trong anh dia
    length: int  # so byte thuc su cua file nam trong doan nay


@dataclass
class PlacedFile:
    name: str
    ftype: str
    size: int
    sha256: str
    clusters: list[int] = field(default_factory=list)
    extents: list[Extent] = field(default_factory=list)


class Fat32Image:
    def __init__(self, size_bytes: int, sectors_per_cluster: int = 8,
                 label: str = "CARVELAB"):
        if size_bytes % SECTOR:
            raise ValueError("kich thuoc anh dia phai chia het cho 512")
        self.size = size_bytes
        self.spc = sectors_per_cluster
        self.cluster_size = SECTOR * sectors_per_cluster
        self.label = label[:11].ljust(11)

        self.total_sectors = size_bytes // SECTOR
        self.reserved = 32
        self.num_fats = 2
        self._compute_geometry()

        self.data = bytearray(size_bytes)
        # FAT trong bo nho: chi so cluster -> gia tri
        self.fat = [0] * (self.cluster_count + 2)
        self.fat[0] = 0x0FFFFFF8
        self.fat[1] = 0x0FFFFFFF
        self.next_free = 3  # cluster 2 danh cho thu muc goc
        self.fat[2] = 0x0FFFFFFF
        self.root_entries: list[bytes] = []
        self.files: list[PlacedFile] = []

    # ---------- hinh hoc ----------

    def _compute_geometry(self) -> None:
        spc = self.spc
        fat_size = 1
        while True:
            data_sectors = self.total_sectors - self.reserved - self.num_fats * fat_size
            clusters = data_sectors // spc
            need_bytes = (clusters + 2) * 4
            need_sectors = (need_bytes + SECTOR - 1) // SECTOR
            if need_sectors <= fat_size:
                break
            fat_size = need_sectors
        self.fat_size = fat_size
        self.cluster_count = (self.total_sectors - self.reserved
                              - self.num_fats * fat_size) // spc
        self.data_start_sector = self.reserved + self.num_fats * fat_size

    def cluster_offset(self, cluster: int) -> int:
        """Byte offset cua cluster trong anh dia. Cluster dau tien la 2."""
        sector = self.data_start_sector + (cluster - 2) * self.spc
        return sector * SECTOR

    # ---------- cap phat ----------

    def alloc_specific(self, clusters: list[int]) -> None:
        for c in clusters:
            if not (2 <= c < self.cluster_count + 2):
                raise ValueError(f"cluster {c} nam ngoai vung du lieu")
            if self.fat[c] != 0:
                raise ValueError(f"cluster {c} da bi chiem")
        for a, b in zip(clusters, clusters[1:]):
            self.fat[a] = b
        self.fat[clusters[-1]] = 0x0FFFFFFF

    def free_clusters_from(self, start: int, count: int) -> list[int]:
        """Tim count cluster trong lien tiep tu vi tri start tro di."""
        out: list[int] = []
        c = start
        while len(out) < count:
            if c >= self.cluster_count + 2:
                raise RuntimeError("het cho trong anh dia")
            if self.fat[c] == 0:
                out.append(c)
            c += 1
        return out

    # ---------- ghi file ----------

    def write_file(self, name: str, content: bytes, clusters: list[int],
                   ftype: str, sha256: str) -> PlacedFile:
        need = max(1, (len(content) + self.cluster_size - 1) // self.cluster_size)
        if len(clusters) != need:
            raise ValueError(f"{name}: can {need} cluster, nhan {len(clusters)}")
        self.alloc_specific(clusters)

        extents: list[Extent] = []
        pos = 0
        for c in clusters:
            off = self.cluster_offset(c)
            chunk = content[pos:pos + self.cluster_size]
            self.data[off:off + len(chunk)] = chunk
            extents.append(Extent(off, len(chunk)))
            pos += len(chunk)

        # gop cac extent lien ke thanh mot doan de ground truth gon hon
        merged: list[Extent] = []
        for e in extents:
            if merged and merged[-1].offset + self._padded(merged[-1].length) == e.offset:
                merged[-1] = Extent(merged[-1].offset, merged[-1].length + e.length)
            else:
                merged.append(e)

        self.root_entries.append(self._dir_entry(name, clusters[0], len(content)))
        pf = PlacedFile(name=name, ftype=ftype, size=len(content),
                        sha256=sha256, clusters=clusters, extents=merged)
        self.files.append(pf)
        return pf

    def _padded(self, length: int) -> int:
        """Lam tron len boi so cluster, de biet doan ke tiep bat dau o dau."""
        cs = self.cluster_size
        return ((length + cs - 1) // cs) * cs

    def _dir_entry(self, name: str, first_cluster: int, size: int) -> bytes:
        base, _, ext = name.partition(".")
        short = base.upper()[:8].ljust(8) + ext.upper()[:3].ljust(3)
        return struct.pack(
            "<11sBBBHHHHHHHI",
            short.encode("ascii"), 0x20, 0, 0,
            0, 0x4E21,          # gio/ngay tao
            0x4E21,             # ngay truy cap
            (first_cluster >> 16) & 0xFFFF,
            0, 0x4E21,          # gio/ngay ghi
            first_cluster & 0xFFFF,
            size,
        )

    # ---------- ket xuat ----------

    def _boot_sector(self) -> bytes:
        bs = bytearray(SECTOR)
        bs[0:3] = b"\xEB\x58\x90"
        bs[3:11] = b"MSWIN4.1"
        struct.pack_into("<H", bs, 11, SECTOR)
        bs[13] = self.spc
        struct.pack_into("<H", bs, 14, self.reserved)
        bs[16] = self.num_fats
        struct.pack_into("<H", bs, 17, 0)
        struct.pack_into("<H", bs, 19, 0)
        bs[21] = 0xF8
        struct.pack_into("<H", bs, 22, 0)
        struct.pack_into("<H", bs, 24, 63)
        struct.pack_into("<H", bs, 26, 255)
        struct.pack_into("<I", bs, 28, 0)
        struct.pack_into("<I", bs, 32, self.total_sectors)
        struct.pack_into("<I", bs, 36, self.fat_size)
        struct.pack_into("<H", bs, 40, 0)
        struct.pack_into("<H", bs, 42, 0)
        struct.pack_into("<I", bs, 44, 2)
        struct.pack_into("<H", bs, 48, 1)
        struct.pack_into("<H", bs, 50, 6)
        bs[64] = 0x80
        bs[66] = 0x29
        struct.pack_into("<I", bs, 67, 0x43415256)
        bs[71:82] = self.label.encode("ascii")
        bs[82:90] = b"FAT32   "
        bs[510:512] = b"\x55\xAA"
        return bytes(bs)

    def _fsinfo_sector(self) -> bytes:
        fs = bytearray(SECTOR)
        fs[0:4] = b"RRaA"
        fs[484:488] = b"rrAa"
        free = sum(1 for c in range(2, self.cluster_count + 2) if self.fat[c] == 0)
        struct.pack_into("<I", fs, 488, free)
        struct.pack_into("<I", fs, 492, self.next_free)
        fs[510:512] = b"\x55\xAA"
        return bytes(fs)

    def _fat_bytes(self) -> bytes:
        raw = bytearray(self.fat_size * SECTOR)
        for i, v in enumerate(self.fat):
            struct.pack_into("<I", raw, i * 4, v & 0x0FFFFFFF)
        return bytes(raw)

    def _root_dir_bytes(self) -> bytes:
        label = bytearray(32)
        label[0:11] = self.label.encode("ascii")
        label[11] = 0x08
        entries = bytes(label) + b"".join(self.root_entries)
        pad = (-len(entries)) % self.cluster_size
        return entries + b"\x00" * pad

    def build(self) -> bytes:
        img = bytearray(self.data)
        img[0:SECTOR] = self._boot_sector()
        img[SECTOR:2 * SECTOR] = self._fsinfo_sector()
        img[6 * SECTOR:7 * SECTOR] = self._boot_sector()
        img[7 * SECTOR:8 * SECTOR] = self._fsinfo_sector()

        fat = self._fat_bytes()
        for i in range(self.num_fats):
            off = (self.reserved + i * self.fat_size) * SECTOR
            img[off:off + len(fat)] = fat

        root = self._root_dir_bytes()
        need = max(1, len(root) // self.cluster_size)
        chain = [2] + self.free_clusters_from(self.next_free, need - 1)
        if need > 1:
            self.alloc_specific(chain[1:])
            for a, b in zip(chain, chain[1:]):
                self.fat[a] = b
            self.fat[chain[-1]] = 0x0FFFFFFF
            fat = self._fat_bytes()
            for i in range(self.num_fats):
                off = (self.reserved + i * self.fat_size) * SECTOR
                img[off:off + len(fat)] = fat
        for i, c in enumerate(chain):
            off = self.cluster_offset(c)
            img[off:off + self.cluster_size] = root[i * self.cluster_size:(i + 1) * self.cluster_size]
        self._root_chain = chain
        return bytes(img)

    def build_wiped(self) -> bytes:
        """Anh dia da mat metadata: xoa sach boot sector, FAT va thu muc goc.

        Day moi la thu dem di carve. Du lieu trong vung data van nguyen ven,
        dung nhu tinh huong format nhanh hoac hong bang cap phat.
        """
        img = bytearray(self.build())
        zero_until = self.data_start_sector * SECTOR
        img[0:zero_until] = b"\x00" * zero_until
        for c in getattr(self, "_root_chain", [2]):
            off = self.cluster_offset(c)
            img[off:off + self.cluster_size] = b"\x00" * self.cluster_size
        return bytes(img)
