"""Fetch the CORe50 frames this module uses straight out of the official zip.

The official server streams at ~20 KB/s per connection, so the full 5.9 GB
core50_128x128.zip takes days. The zip format keeps a central directory at the
end of the file, which lets us read the member list with HTTP range requests
and then pull only the members we need, in parallel. Each extracted file is
checked against the CRC32 stored in the archive, so the bytes on disk are
identical to what a full download + unzip would produce, in the same layout:

    data/raw/core50_128x128/s{S}/o{O}/C_{SS}_{OO}_{FFF}.png

If the full archive is unzipped there instead, this script is not needed.

Usage:  python scripts/fetch_core50_subset.py [--threads 24]
"""
import argparse
import csv
import http.client
import io
import os
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.config import load_config  # noqa: E402
from src.data import select_frames  # noqa: E402

HOST = "bias.csr.unibo.it"
PATH = "/maltoni/download/core50/core50_128x128.zip"
CHUNK = 512 * 1024

_local = threading.local()


def _conn():
    if getattr(_local, "conn", None) is None:
        _local.conn = http.client.HTTPConnection(HOST, timeout=120)
    return _local.conn


def get_range(start, end, retries=8):
    """Return bytes [start, end] (inclusive) of the remote zip."""
    for attempt in range(retries):
        try:
            c = _conn()
            c.request("GET", PATH, headers={"Range": f"bytes={start}-{end}"})
            r = c.getresponse()
            body = r.read()
            if r.status != 206 or len(body) != end - start + 1:
                raise IOError(f"status {r.status}, got {len(body)} bytes")
            return body
        except Exception:
            _local.conn = None
            time.sleep(2 * (attempt + 1))
    raise IOError(f"range {start}-{end} failed after {retries} attempts")


def remote_size():
    c = http.client.HTTPConnection(HOST, timeout=60)
    c.request("HEAD", PATH)
    r = c.getresponse()
    r.read()
    return int(r.getheader("Content-Length"))


class RemoteZip(io.RawIOBase):
    """Seekable read-only view of the remote zip; large reads go in parallel."""

    def __init__(self, size, threads):
        self.size, self.pos, self.threads = size, 0, threads

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        starts = list(range(self.pos, self.pos + n, CHUNK))
        if len(starts) == 1:
            data = get_range(self.pos, self.pos + n - 1)
        else:
            with ThreadPoolExecutor(self.threads) as ex:
                parts = ex.map(lambda s: get_range(s, min(s + CHUNK, self.pos + n) - 1), starts)
                data = b"".join(parts)
        self.pos += n
        return data


def extract_member(info, out_path):
    """Range-fetch one member, inflate it, check CRC32 and write it."""
    slack = 30 + len(info.filename.encode()) + 512
    buf = get_range(info.header_offset, info.header_offset + slack + info.compress_size - 1)
    if buf[:4] != b"PK\x03\x04":
        raise IOError(f"bad local header for {info.filename}")
    nlen, xlen = struct.unpack("<HH", buf[26:30])
    start = 30 + nlen + xlen
    raw = buf[start:start + info.compress_size]
    if len(raw) != info.compress_size:
        raise IOError(f"short read for {info.filename}")
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    elif info.compress_type == zipfile.ZIP_STORED:
        data = raw
    else:
        raise IOError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) != info.CRC or len(data) != info.file_size:
        raise IOError(f"CRC/size mismatch for {info.filename}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, out_path)
    return len(data)


def crc_ok(path, info):
    if not os.path.exists(path) or os.path.getsize(path) != info.file_size:
        return False
    with open(path, "rb") as f:
        return zlib.crc32(f.read()) == info.CRC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    cfg = load_config()
    raw_dir = os.path.join(ROOT, cfg["data"]["raw_dir"])
    os.makedirs(raw_dir, exist_ok=True)

    size = remote_size()
    print(f"remote zip: {size:,} bytes; reading central directory ...")
    t0 = time.time()
    zf = zipfile.ZipFile(RemoteZip(size, args.threads))
    infos = [i for i in zf.infolist() if not i.is_dir()]
    print(f"{len(infos):,} members listed in {time.time() - t0:.0f}s")

    # Keep the full archive listing so the selection is auditable.
    listing = os.path.join(os.path.dirname(raw_dir), "core50_128x128_listing.csv")
    with open(listing, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["member", "crc32", "file_size", "compress_size"])
        for i in infos:
            w.writerow([i.filename, f"{i.CRC:08x}", i.file_size, i.compress_size])

    by_name = {i.filename: i for i in infos}
    wanted = select_frames([i.filename for i in infos], cfg["data"]["sessions"],
                           cfg["data"]["frame_step"])
    print(f"selected {len(wanted):,} frames from sessions {cfg['data']['sessions']}")

    # Member names look like core50_128x128/s1/o1/C_01_01_000.png.
    jobs = []
    for name in wanted:
        rel = name.split("core50_128x128/", 1)[1]
        out = os.path.join(raw_dir, *rel.split("/"))
        if not crc_ok(out, by_name[name]):
            jobs.append((by_name[name], out))
    print(f"{len(wanted) - len(jobs):,} already present and verified; fetching {len(jobs):,}")

    done, nbytes, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        futs = [ex.submit(extract_member, info, out) for info, out in jobs]
        for fut in as_completed(futs):
            nbytes += fut.result()
            done += 1
            if done % 250 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done:,}/{len(jobs):,}  {nbytes / 1e6:.1f} MB  {nbytes / 1e3 / max(el, 1e-9):.0f} KB/s",
                      flush=True)
    print("done; every file matched its archive CRC32")


if __name__ == "__main__":
    main()
