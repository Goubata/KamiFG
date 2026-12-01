#!/usr/bin/env python3
"""Fetches the Qualcomm AI Runtime (QAIRT) headers and HTP runtime libraries used by KamiFG
from Qualcomm's public SDK download, extracting only the needed files (HTTP range requests,
no full 1.6 GB download). Output: third_party/qairt/."""
import os, pathlib, re, struct, sys, urllib.request, zlib

VER = '2.45.0.260326'
URL = f'https://apigwx-aws.qualcomm.com/qsc/public/v1/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/{VER}/v{VER}.zip'
WANT = re.compile(r'^qairt/' + re.escape(VER) + r'/((include/QNN/(Qnn[A-Za-z]*\.h|System/[^/]+\.h|HTP/QnnHtp[A-Za-z]*\.h))'
                  r'|lib/aarch64-android/libQnn(Htp|HtpPrepare|System|HtpV(73|75|79|81)Stub)\.so'
                  r'|lib/hexagon-v(73|75|79|81)/unsigned/libQnnHtpV(73|75|79|81)Skel\.so|LICENSE\.pdf)$')
out = pathlib.Path(__file__).resolve().parent.parent / 'third_party/qairt'


def rng(a, b):
    r = urllib.request.Request(URL, headers={'Range': f'bytes={a}-{b}'})
    with urllib.request.urlopen(r, timeout=600) as f:
        return f.read(), f.headers.get('Content-Range', '')


_, cr = rng(0, 0)
size = int(cr.split('/')[-1])
tail, _ = rng(size - 65536 - 22, size - 1)
i = tail.rfind(b'PK\x05\x06')
cd_size, cd_off = struct.unpack_from('<II', tail, i + 12)
if cd_off == 0xffffffff:
    j = tail.rfind(b'PK\x06\x06')
    cd_size, cd_off = struct.unpack_from('<QQ', tail, j + 40)
cd, _ = rng(cd_off, cd_off + cd_size - 1)
p = n = 0
while p < len(cd) and cd[p:p + 4] == b'PK\x01\x02':
    meth = struct.unpack_from('<H', cd, p + 10)[0]
    csz, usz = struct.unpack_from('<II', cd, p + 20)
    nl, el, cl = struct.unpack_from('<HHH', cd, p + 28)
    lho = struct.unpack_from('<I', cd, p + 42)[0]
    name = cd[p + 46:p + 46 + nl].decode()
    ex = cd[p + 46 + nl:p + 46 + nl + el]
    q = 0
    while q < len(ex):
        hid, hl = struct.unpack_from('<HH', ex, q)
        if hid == 1:
            vals = list(struct.unpack_from('<' + 'Q' * (hl // 8), ex, q + 4)); k = 0
            if usz == 0xffffffff: usz = vals[k]; k += 1
            if csz == 0xffffffff: csz = vals[k]; k += 1
            if lho == 0xffffffff: lho = vals[k]; k += 1
        q += 4 + hl
    p += 46 + nl + el + cl
    m = WANT.search(name)
    if not m:
        continue
    h, _ = rng(lho, lho + 29)
    nl2, el2 = struct.unpack_from('<HH', h, 26)
    d, _ = rng(lho + 30 + nl2 + el2, lho + 30 + nl2 + el2 + csz - 1)
    if meth == 8:
        d = zlib.decompress(d, -15)
    dst = out / m.group(1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(d)
    n += 1
print(f'fetched {n} files into {out}')
