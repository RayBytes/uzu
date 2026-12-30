#!/usr/bin/env python3
"""Pack Tencent DSpine2-b8 v2 against the Mirai-M or Spellbreak Qwen4 target."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np

REVISION = "8b1d19b17fe6ca9231eee11a6302c3782d5c97b7"
SHA256 = "a2fce3be9c800aac4d8e429abcf5898e362614666bbd4d1337a045e5ee6b1af2"
H = 2048
V = 248320


def require(test, reason):
    if not test:
        raise ValueError(reason)


def bf(x):
    u = np.asarray(x, dtype="<f4").view("<u4")
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2")


def fp(x):
    return (x.astype("<u4") << 16).view("<f4")


def unpack(x):
    return np.stack([x & 15, x >> 4], axis=-1).reshape(len(x), -1)


def hadamard(x, n):
    mat = np.ones((1, 1), dtype="f")
    while len(mat) < n:
        mat = np.block([[mat, mat], [mat, -mat]])
    return (x.reshape(-1, n) @ mat).reshape(x.shape) / np.sqrt(np.float32(n))


class Tensors:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            require(0 < size < 64 * 1024**2, "bad safetensors header size")
            self.h = json.loads(f.read(size))
            self.start = f.tell()
        self.meta = self.h.pop("__metadata__", {})
        self.used = set()

    def __call__(self, key):
        spec = self.h[key]
        self.used.add(key)
        dtype = {"BF16": "<u2", "I64": "<i8", "F32": "<f4", "I32": "<i4", "U32": "<u4", "U8": "u1"}
        start, end = spec["data_offsets"]
        data = np.memmap(self.path, dtype[spec["dtype"]], "r", self.start + start, tuple(spec["shape"]))
        require(data.nbytes == end - start, f"unexpected shape: {key}")
        return fp(data) if spec["dtype"] == "BF16" else data


def target_rows(target, ids, output):
    # Physical rows use two different bit widths. Demix the actual stored
    # target, not a higher-precision or differently ordered vocabulary.
    base = "decoder.embedding." + ("output_embedding." if output else "input_embedding.")
    q = base if output else base + "quantized."
    out = np.empty((len(ids), H), dtype=np.float32)
    for i in (0, 1):
        which = np.flatnonzero((ids >= 12416) == i)
        if not len(which):
            continue
        off = ids[which] - i * 12416
        p = q + f"parts.{i}."
        tab = p + "quantized." if output else p
        codes = target(tab + "weights")[off]
        scales = target(tab + "scales")
        scales = scales.T[off] if output else scales[off]
        if i:
            codes = unpack(codes)
            zeros = target(tab + "zero_points")
            zp = unpack(zeros).T[off] if output else unpack(zeros[off])
            zp = zp[:, :, None]
        else:
            zp = 128.0
        raw = (codes.astype("f").reshape(-1, 32, 64) - zp) * scales[:, :, None]
        skey = p + "incoherence_signs.input_signs" if output else base + "incoherence_signs.output_signs"
        block = 32 if output and i else 128
        out[which] = hadamard(raw.reshape(-1, H), block) * target(skey).astype("f")
    return out


def gguf_rows(target, ids, output):
    # The Q5_K_M companion stores signed Q8_0 rows as offset bytes.
    # Only the readout is permuted. Neither matrix has a basis rotation.
    key = "decoder.embedding." + ("output_embedding.parts.0." if output else "input_embedding.")
    spec = json.loads(target.meta[key + "spec"])
    require(spec == dict(type="IntSpec", bits=8, group_size=32, is_symmetric=True,
                         layout="output_input" if output else "input_output"),
            "expected Qwen4 GGUF adapter Q8_0 embeddings")
    codes = target(key + "weights")[ids].astype("f") - 128
    scales = target(key + "scales")
    scales = scales.T[ids] if output else scales[ids]
    return (codes.reshape(len(ids), H // 32, 32) * scales[:, :, None]).reshape(len(ids), H)


def quantize(x, bits, refine):
    if bits == 8:
        g = x.reshape(len(x), -1, 64)
        scales = np.maximum(np.max(abs(g), axis=2) / 127, 1e-14)
        codes = (np.clip(np.rint(g / scales[:, :, None]), -127, 127) + 128).astype("u1")
        return codes.reshape(x.shape), scales.T, None
    g = x.reshape(-1, 64)
    lo = g.min(-1, keepdims=True)
    hi = g.max(-1, keepdims=True)
    s = np.maximum((hi - lo) / 15, 1e-14)
    b = lo
    codes = np.rint((g - b) / s).clip(0, 15)
    if refine:
        # Least squares at fixed codes, then requantize using stored scales.
        mean = g.mean(axis=-1, keepdims=True)
        for _ in range(3):
            cm = codes.mean(axis=-1, keepdims=True)
            u = codes - cm
            slope = (u * (g - mean)).sum(-1, keepdims=True) / np.maximum((u * u).sum(-1, keepdims=True), 1e-14)
            s = fp(bf(np.maximum(slope, 1e-14)))
            b = fp(bf(mean - cm * s))
            codes = np.rint((g - b) / s).clip(0, 15)
    codes = codes.astype("u1").reshape(x.shape)
    return codes[:, ::2] | (codes[:, 1::2] << 4), s.reshape(len(x), -1).T, b.reshape(len(x), -1).T


class Pack:
    reserved = 256 * 1024

    def __init__(self, f, args):
        self.f = f
        self.args = args
        self.meta = {}
        self.h = {"__metadata__": self.meta}
        f.seek(self.reserved)

    def write(self, key, data, dtype="BF16"):
        require(key not in self.h, f"duplicate tensor: {key}")
        if dtype == "BF16":
            data = bf(data)
        else:
            data = np.asarray(data, dtype={"F32": "<f4", "U32": "<u4", "U8": "u1"}[dtype])
        start = self.f.tell() - self.reserved
        self.f.write(np.ascontiguousarray(data).data)
        self.h[key] = dict(dtype=dtype, shape=data.shape, data_offsets=[start, start + data.nbytes])

    def lin(self, key, x, bits=None):
        n, k = x.shape
        require(k % 64 == 0 and n % 32 == 0 and np.isfinite(x).all(), f"bad matrix: {key}")
        key += ".weights."
        if bits is None:
            bits = self.args.bits if x.size >= self.args.threshold else 16
        if bits == 16:
            spec = dict(type="FullPrecisionSpec", layout="output_input")
            self.write(key + "weights", x)
        else:
            spec = dict(type="MLXSpec", bits=bits, group_size=64, layout="output_input")
            if bits == 8:
                spec.update(type="IntSpec", is_symmetric=True)
            parts = [quantize(x[s:s + 512], bits, self.args.refine) for s in range(0, n, 512)]
            vals, scales, biases = zip(*parts)
            self.write(key + "weights", np.concatenate(vals), "U8")
            self.write(key + "scales", np.concatenate(scales, axis=1))
            if bits == 4:
                self.write(key + "biases", np.concatenate(biases, axis=1))
        self.meta[key + "spec"] = json.dumps(spec)

    def finish(self):
        size = self.reserved - 8
        header = json.dumps(self.h, separators=(",", ":")).encode()
        require(len(header) <= size, "safetensors header full")
        self.f.seek(0)
        self.f.write(struct.pack("<Q", size))
        self.f.write(header.ljust(size, b" "))


def convert(w, read, target):
    rows = w.args.rows
    put, lin = w.write, w.lin
    ids = read("bridge.core_ids")
    require(ids.shape == (8192,) and np.all((ids >= 0) & (ids < V)), "unexpected core ids")
    op = target("decoder.embedding.output_embedding.row_positions")
    gguf = "uzu.gguf.v1" in target.meta
    read_rows = gguf_rows if gguf else target_rows
    ip = np.arange(V) if gguf else target("decoder.embedding.input_embedding.quantized.row_positions")
    for positions in (ip, op):
        require(np.array_equal(np.sort(positions), np.arange(V)), "invalid row permutation")
    put("tokens", np.argsort(op)[:rows], "U32")
    put("emb_core", read_rows(target, ip[ids], False))
    lin("lm_core", read_rows(target, op[ids], True), 8 if w.args.bits < 16 else 16)
    # Sparse second-pass scoring only touches the shortlisted columns.
    print(f"Packing {rows} physical rows of the target readout", flush=True)
    head = np.empty((rows, H), dtype=np.uint16)
    for s in range(0, rows, 8192):
        head[s:s+8192] = bf(read_rows(target, np.arange(s, min(s+8192, rows)), True))
    put("tail_head", head.view("u1"), "U8")
    del head
    put("aux_norm", np.stack([read(f"aux_fusion.norms.{i}.weight") for i in range(5)]))
    lin("aux_down", read("aux_fusion.down.weight"))
    lin("aux_up", read("aux_fusion.up.weight"))
    put("eh_norm", np.stack([read(k + "." + part + "norm.weight")
                             for k in ("mtp_slot0", "slot_init") for part in ("e", "h")]))
    lin("mtp", read("mtp_slot0.eh_proj.weight") * read("mtp_slot0.gate")[:, None])
    lin("slots", read("slot_init.down.weight"))
    for i, x in enumerate(read("slot_init.up")):
        lin(f"slot{i}", x.T)
    put("slot_embed", read("slot_init.slot_embed"))
    lin("context", read("context_proj.weight"))
    put("ctx_norm", read("context_norm.weight"))
    fusion = read("layer_fusion_weights")
    p = np.exp(fusion - fusion.max(axis=1, keepdims=True))
    put("fusion", p / p.sum(axis=1, keepdims=True))
    for i in range(5):
        p = f"layers.{i}."
        t = f"layer{i}."
        print(f"Packing {t}", flush=True)
        lin(t + "inject", read(p + "ctx_inject_proj.weight") * read(p + "ctx_inject_gate")[:, None])
        for name, norm in (("attn", "input"), ("mlp", "post_attention")):
            put(t + name + "_norm", read(p + norm + "_layernorm.weight"))
            put(t + name + "_base", read(p + name + "_conv.base_kernel"))
            lin(t + name + "_conv", read(p + name + "_conv.kernel_projection.weight"))
        q = p + "qsa_reader."
        query, gate = read(q + "q_proj.weight").reshape(16, 2, 256, H).transpose(1, 0, 2, 3)
        lin(t + "qkvg", np.concatenate([query.reshape(-1, H), read(q + "k_proj.weight"),
                                        read(q + "v_proj.weight"), gate.reshape(-1, H)]))
        lin(t + "out", read(q + "o_proj.weight"))
        lin(t + "adapt_d", read(q + "o_adapt_down.weight"))
        lin(t + "adapt_u", read(q + "o_adapt_up.weight"))
        put(t + "qk_norm", np.stack([1 + read(q + c + "_norm.weight") for c in "qk"]), "F32")
        put(t + "q_scale", 1 + read(q + "q_scale"))
        put(t + "sinks", read(q + "sink_logits"))
        lin(t + "gu", np.concatenate([read(p + "mlp." + c + "_proj.weight") for c in ("gate", "up")]))
        lin(t + "down", read(p + "mlp.down_proj.weight"))
        if i >= 2:
            g = p + "gdn_reader."
            qkv = [read(g + "q_proj.weight")]
            conv = [read(g + "conv_q_weight")]
            zab = [read(g + "in_proj_z.weight")]
            if i >= 3:
                qkv.append(read(g + "kv_proj.weight"))
                conv.append(read(g + "conv_kv_weight"))
                zab.extend([read(g + "in_proj_" + c + ".weight") for c in "ab"])
                put(t + "decay", np.stack([-np.exp(read(g + "A_log")), read(g + "dt_bias")]), "F32")
            put(t + "gconv", np.concatenate(conv))
            put(t + "gnorm", read(g + "norm.weight"))
            lin(t + "gqkv", np.concatenate(qkv))
            lin(t + "gzab", np.concatenate(zab))
            lin(t + "gout", read(g + "out_proj.weight") * read(p + "clsm_gate.base_scale")[:, None])

    put("final_norm", read("norm.weight"))
    lin("pfx_q", read("bridge.pfx_q.weight"))
    lin("pfx_kv", np.concatenate([read("bridge.pfx_" + c + ".weight") for c in "kv"]))
    beta = 0.5 + 11.5 / (1 + np.exp(-read("bridge.raw_inv_temp")))
    put("beta", beta, "F32")
    for i in range(2):
        t = f"hop{i}."
        for k in ("read", "emb", "state"):
            put(t + k + "_norm", read(f"bridge.{k}_norms.{i}.weight"))
        lin(t + "gu", np.concatenate([read(f"bridge.read_{k}.{i}.weight") for k in ("gate", "down")]))
        lin(t + "up", read(f"bridge.read_up.{i}.weight") * read("bridge.read_res_scales")[i])
        lin(t + "write", read(f"bridge.write_projs.{i}.weight") * read("bridge.write_scales")[i])
    put("tail_norm", np.stack([read("tail_corrector." + c + "_norm.weight") for c in ("h", "embed")]))
    lin("tail_gu", np.concatenate([read("tail_corrector." + c + "_proj.weight") for c in ("gate", "up")]))
    lin("tail_down", read("tail_corrector.down_proj.weight"))
    require(not read.h.keys() - read.used, f"unused weights: {read.h.keys() - read.used}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bits", type=int, choices=[4, 8, 16], default=4)
    parser.add_argument("--rows", type=int, default=97920)
    parser.add_argument("--threshold", type=int, default=0)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    require(12416 <= args.rows <= V and args.rows % 128 == 0, "bad physical readout width")
    require(not args.out.exists(), "choose a fresh destination")
    src = args.source / "model.safetensors"
    license_file = args.source / "LICENSE.txt"
    require(license_file.is_file(), "include LICENSE.txt from the Tencent checkpoint")
    cfg = json.loads((args.source / "config.json").read_text())
    require(cfg["dspine2_config"]["version"] == 2, "expected v2 checkpoint")
    with src.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            sha.update(chunk)
    require(sha.hexdigest() == SHA256, f"Expected Tencent revision {REVISION}")
    target = Tensors(args.target / "model.safetensors")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        packed = Path(tmp) / "spine"
        packed.mkdir()
        with (packed / "model.safetensors").open("xb") as f:
            w = Pack(f, args)
            convert(w, Tensors(src), target)
            w.finish()
        manifest = dict(revision=REVISION, sha256=SHA256, format=1,
                        rows=args.rows, bits=args.bits, threshold=args.threshold, refine=args.refine)
        if "uzu.gguf.v1" in target.meta:
            info = target.path.stat()
            manifest.update(gguf_adapter_bytes=info.st_size, gguf_adapter_mtime_ns=info.st_mtime_ns)
        (packed / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
        shutil.copyfile(license_file, packed / "LICENSE.txt")
        os.rename(packed, args.out)
    print("Ready:", args.out)


if __name__ == "__main__":
    main()
