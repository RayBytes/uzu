#!/usr/bin/env python3
"""Build a text-only Uzu adapter for Qwen4-35B-A3B Q5_K_M. Never rewrite the GGUF."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import gguf
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode_json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def bf16(values):
    bits = np.ascontiguousarray(values, dtype="<f4").view("<u4")
    # Round to nearest, ties to even, rather than truncating a dequantized value.
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def token_positions(reference):
    # This is a permutation of token IDs, not an embedding. Reusing it lets the
    # two existing DFlash heads read their usual hot rows from the new LM head.
    key = "decoder.embedding.output_embedding.row_positions"
    with (reference / "model.safetensors").open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        desc = json.loads(f.read(size))[key]
        require(desc["shape"] == [248320] and desc["dtype"] == "U32", "bad output token map")
        f.seek(8 + size + desc["data_offsets"][0])
        rows = np.fromfile(f, dtype="<u4", count=248320)
    require(np.array_equal(np.sort(rows), np.arange(248320)), "invalid output token permutation")
    return rows


def validate(reader, reference):
    config = json.loads((reference / "config.json").read_text())
    dec = config["decoder_config"]
    layers = dec["transformer_config"]["layer_configs"]
    require(len(layers) == 40 and dec["vocab_size"] == 248320, "expected Qwen4 35B Uzu layout")
    config["vision_config"] = None
    h = layers[1]["prologue_configs"][0]["hash_config"]

    def field(key):
        f = reader.get_field(key)
        require(f is not None, f"missing GGUF field {key}")
        return f.contents()

    require(field("general.architecture") == "qwen4exp", "expected qwen4exp")
    for key, expected in {
        "block_count": 41,
        "nextn_predict_layers": 1,
        "embedding_length": 2048,
        "expert_count": 256,
        "expert_used_count": 8,
        "expert_feed_forward_length": 512,
        "full_attention_interval": 4,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": 256,
        "rope.freq_base": 10000000,
        "rope.dimension_count": 64,
        "ssm.time_step_rank": 32,
        "ssm.group_count": 16,
        "ssm.state_size": 128,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 256,
        "attention.indexer.top_k": 2048,
        "ple.layers": [1],
        "ple.ngram_size": h["ngram_size"],
        "ple.layer_multipliers": h["multipliers"],
        "ple.head_vocab_sizes": h["head_vocab_sizes"],
        "ple.heads_per_ngram": h["heads_per_ngram"],
        "ple.eos_token_id": h["eos_token_id"],
        "ple.head_offsets": np.cumsum([0] + h["head_vocab_sizes"][:-1]).tolist(),
    }.items():
        require(field("qwen4exp." + key) == expected, "unsupported or mismatched " + key)
    t = json.loads((reference / "tokenizer.json").read_text())
    vocab = field("tokenizer.ggml.tokens")
    require(len(vocab) == 248320, "vocabulary size mismatch")
    for tok, idx in t["model"]["vocab"].items():
        require(tok == vocab[idx], f"vocabulary mismatch at {idx}")
    for item in t["added_tokens"]:
        require(item["content"] == vocab[item["id"]], "special token mismatch")
    return config, sum(h["head_vocab_sizes"])


class Writer:
    """Stream conventional dense tensors, referencing packed blocks by absolute byte range."""

    RESERVED = 1 << 20

    def __init__(self, f, reader, size, w8):
        self.w8 = w8
        self.file = f
        f.seek(self.RESERVED)
        self.meta = {}
        self.header = {"__metadata__": self.meta}
        self.tensors = {t.name: t for t in reader.tensors}
        require(len(self.tensors) == len(reader.tensors), "duplicated GGUF tensor")
        self.external = {"file_bytes": size, "tensors": {}}
        self.used = set()

    def get(self, name):
        self.used.add(name)
        return self.tensors[name]

    def dense(self, name):
        t = self.get(name)
        require(t.n_elements < 100_000_000, f"refusing dense expansion of {name}")
        return gguf.quants.dequantize(t.data, t.tensor_type).reshape(tuple(map(int, t.shape[::-1])))

    def write(self, key, values, dtype="F32"):
        if dtype == "BF16":
            values = bf16(values)
        else:
            values = np.ascontiguousarray(values, dtype={"U8": "u1", "U32": "<u4", "F32": "<f4"}[dtype])
        start = self.file.tell() - self.RESERVED
        require(key not in self.header, f"duplicate output key {key}")
        self.header[key] = {
            "dtype": dtype,
            "shape": values.shape,
            "data_offsets": [start, start + values.nbytes],
        }
        values.tofile(self.file)

    def spec(self, key, **spec):
        self.meta[key + ".spec"] = encode_json(spec)
        return spec

    def linear(self, key, values):
        self.spec(key + ".weights", type="FullPrecisionSpec", layout="output_input")
        self.write(key + ".weights.weights", values, "BF16")

    def q8(self, name):
        t = self.get(name)
        require(t.tensor_type.name == "Q8_0", f"expected Q8_0 blocks for {name}")
        return t.data.reshape(int(t.shape[1]), -1, 34)

    def projection(self, key, *parts):
        # Keep Q8_0 codes intact, even for fused projections: the small
        # beta/alpha and indexer weights occupy their own BF16 output ranges.
        if not self.w8:

            def as_float(part):
                if part.ndim == 2:
                    return part
                return gguf.quants.dequantize(part.reshape(len(part), -1), gguf.GGMLQuantizationType.Q8_0)

            self.linear(key, np.concatenate([as_float(p) for p in parts]))
            return
        key += ".weights"
        stack = []
        for index, part in enumerate(parts):
            subkey = f"{key}.parts.{index}" if len(parts) > 1 else key
            if part.ndim == 2:
                spec = self.spec(subkey, type="FullPrecisionSpec", layout="output_input")
                self.write(subkey + ".weights", part, "BF16")
            else:
                spec = self.spec(
                    subkey, type="IntSpec", bits=8, group_size=32, is_symmetric=True, layout="output_input"
                )
                scales = part[:, :, :2].copy().view("<f2").reshape(len(part), -1)
                self.write(subkey + ".weights", (part[:, :, 2:] ^ np.uint8(128)).reshape(len(part), -1), "U8")
                self.write(subkey + ".scales", scales.T, "BF16")
            stack.append(dict(rows=len(part), spec=spec))
        if len(parts) > 1:
            self.spec(key, type="OutputStackSpec", has_row_positions=False, parts=stack)

    def external_tensor(self, key, name, kind, shape, rows=None):
        t = self.get(name)
        require(t.tensor_type.name == kind, f"{name}: expected {kind}, found {t.tensor_type.name}")
        actual = tuple(map(int, t.shape[::-1]))
        if len(shape) == 3 and shape[0] == 1:
            actual = (1,) + actual
        require(actual == shape, f"{name}: got {actual} not {shape}")
        block, size = gguf.GGML_QUANT_SIZES[t.tensor_type]
        require(shape[-1] % block == 0, "unaligned block")
        goal = list(shape)
        goal[-1] = (shape[-1] // block) * size
        if rows is not None:
            require(0 < rows <= goal[0], "invalid PLE row count")
            goal[0] = rows
        length = int(np.prod(goal))
        start = int(t.data_offset)
        require(length <= t.n_bytes and start + length <= self.external["file_bytes"], f"bad range: {name}")
        self.external["tensors"][key] = {
            "dtype": "U8",
            "shape": goal,
            "data_offsets": [start, start + length],
        }

    def embeddings(self, rows):
        for path, src, layout in (
            ("input", "token_embd", "input_output"),
            ("output", "output", "output_input"),
        ):
            key = "decoder.embedding." + path + "_embedding"
            t = self.get(src + ".weight")
            require(t.tensor_type.name == "Q8_0" and tuple(t.shape) == (2048, 248320), f"unsupported {src}")
            blocks = t.data.reshape(248320, 64, 34)
            data = blocks[:, :, 2:]
            scales = blocks[:, :, :2].copy().view("<f2").reshape(248320, 64)
            spec = dict(type="IntSpec", bits=8, group_size=32, is_symmetric=True, layout=layout)
            if path == "output":
                self.write(key + ".row_positions", rows, "U32")
                self.spec(
                    key,
                    type="OutputStackSpec",
                    has_row_positions=True,
                    parts=[{"rows": len(rows), "spec": spec}],
                )
                key += ".parts.0"
                order = np.argsort(rows)
                data = data[order]
                scales = scales[order].T
            self.spec(key, **spec)
            # GGML stores signed bytes, Uzu's symmetric W8 stores code + 128.
            codes = np.bitwise_xor(data, np.uint8(128)).reshape(248320, 2048)
            self.write(key + ".weights", codes, "U8")
            self.write(key + ".scales", scales, "BF16")
            del codes, data

    def residual(self, key, prefix, head=False):
        self.write(key + ".reader.norm.scales", self.dense(prefix + "_norm.weight").reshape(4, 2048) - 1)
        down = self.dense(prefix + ("_down.weight" if head else "_down_inject.weight"))
        self.linear(key + ".reader.down_projection", down[:256])
        if not head:
            self.linear(key + ".injection", down[256:])
        self.linear(key + ".reader.up_projection", self.dense(prefix + "_up.weight"))

    def gdn(self, key, prefix):
        # GGML stores the two V heads of each group in separate planes.
        # Restore adjacent pairs on BOTH sides of the recurrent state.
        heads = np.arange(32).reshape(2, 16).T.ravel()
        v = np.arange(4096).reshape(32, 128)[heads].ravel()
        qkv = np.r_[np.arange(4096), 4096 + v]
        fused = self.q8(prefix + "attn_qkv_gate.weight")
        ba = self.dense(prefix + "ssm_beta_alpha.weight")
        self.projection(key + ".in_proj", fused[np.r_[qkv, 8192 + v]], ba[np.r_[heads, 32 + heads]])
        self.projection(key + ".out_proj", self.q8(prefix + "ssm_out.weight")[:, v[::32] // 32])
        self.write(key + ".conv.weights", self.dense(prefix + "ssm_conv1d.weight")[qkv])
        a = self.dense(prefix + "ssm_a")[heads]
        require(np.all(a < 0), "expected folded -exp(A_log)")
        self.write(key + ".a_log", np.log(-a))
        self.write(key + ".dt_bias", self.dense(prefix + "ssm_dt.bias")[heads])
        self.write(key + ".norm.scales", self.dense(prefix + "ssm_norm.weight"))

    def attention(self, key, prefix):
        # Q and gate alternate per head. Uzu expects [Q,K,V,index-Q,index-K,gate].
        q, gate = (
            self.q8(prefix + "attn_q.weight")
            .reshape(16, 2, 256, 64, 34)
            .swapaxes(0, 1)
            .reshape(2, 4096, 64, 34)
        )
        kv = [self.q8(prefix + name + ".weight") for name in ("attn_k", "attn_v")]
        indexer = [self.dense(prefix + "indexer." + name + "_proj.weight") for name in ("q", "k")]
        self.projection(
            key + ".attention.qkvg_projection", np.concatenate([q, *kv]), np.concatenate(indexer), gate
        )
        self.projection(key + ".attention.out_projection", self.q8(prefix + "attn_output.weight"))
        for short, full in (("attn_", "attention"), ("indexer.", "indexer")):
            for letter, axis in (("q", "query"), ("k", "key")):
                self.write(
                    f"{key}.{full}.{axis}_norm.scales", self.dense(f"{prefix}{short}{letter}_norm.weight") - 1
                )

    def ple(self, key, prefix, rows):
        for name in ("key", "value"):
            self.projection(key + "." + name + "_projection", self.q8(prefix + "ple_" + name + ".weight"))
        for name in ("key", "query", "conv"):
            norm = self.dense(prefix + "ple_norm_" + name + ".weight")
            self.write(key + "." + name + "_norm.scales", norm.reshape(4, 2048) - 1)
        conv = np.zeros((8192, 10), dtype="<f4")
        conv[:, ::3] = self.dense(prefix + "ple_conv1d.weight")
        self.write(key + ".conv.weights", conv)
        self.spec(
            key + ".ngram_embedding",
            type="InterleavedRowsSpec",
            quantization_spec=None,
            float_dtype="bfloat16",
        )
        self.external_tensor(
            key + ".ngram_embedding.records", "per_layer_token_embd.weight", "Q5_0", (160003584, 128), rows
        )

    def moe(self, key, prefix):
        self.linear(key + ".router", self.dense(prefix + "ffn_gate_inp.weight"))
        self.linear(key + ".gate", self.dense(prefix + "ffn_gate_inp_shexp.weight").reshape(1, 2048))
        for name, suffix, count in (("routed_experts", "exps", 256), ("shared_experts", "shexp", 1)):
            for role in ("up", "gate", "down"):
                src = f"{prefix}ffn_{role}_{suffix}.weight"
                down = role == "down"
                kind = "Q8_0" if count == 1 else "Q5_K"
                if count == 256 and down and self.tensors[src].tensor_type.name == "Q6_K":
                    kind = "Q6_K"
                shape = (count, 2048, 512) if down else (count, 512, 2048)
                self.external_tensor(f"{key}.{name}.{role}_{kind}", src, kind, shape)

    def finish(self):
        unused = [name for name in self.tensors if name not in self.used and not name.startswith("blk.40.")]
        require(not unused, f"unmapped target tensors: {unused}")
        self.meta["uzu.gguf.v1"] = encode_json(self.external)
        header = encode_json(self.header).encode()
        length = self.RESERVED - 8
        require(len(header) <= length, "increase header reservation")
        self.file.seek(0)
        self.file.write(struct.pack("<Q", length))
        self.file.write(header.ljust(length, b" "))


def prepare(args):
    path = args.gguf.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    out = args.output.absolute()
    require(not out.exists(), "output exists; choose a new directory")
    reader = gguf.GGUFReader(str(path))
    config, rows = validate(reader, reference)
    positions = token_positions(reference)
    size = path.stat().st_size
    out.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(out.parent).free > 8 * 1024**3, "need 8 GiB of free space")
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=out.parent) as tmp:
        tmp = Path(tmp)
        primary, secondary, plain = tmp / path.stem, tmp / "weaver", tmp / "plain"
        primary.mkdir()
        secondary.mkdir()
        plain.mkdir()
        with (primary / "model.safetensors").open("wb") as f:
            w = Writer(f, reader, size, args.w8)
            w.embeddings(positions)
            w.residual("decoder.transformer.residual_head", "output_hc", head=True)
            for i in range(40):
                prefix = f"blk.{i}."
                key = f"decoder.transformer.layers.{i}"
                if i == 1:
                    w.ple(key + ".prologue.0", prefix, rows)
                fn = w.attention if i % 4 == 3 else w.gdn
                fn(key + ".mixer.body", prefix)
                w.residual(key + ".mixer.connection", prefix + "hc_attn")
                w.residual(key + ".mlp.connection", prefix + "hc_ffn")
                w.moe(key + ".mlp.body", prefix)
                if i % 5 == 4:
                    print(f"Mapped {i+1}/40 layers", flush=True)
            w.finish()
        (primary / "model.gguf").symlink_to(path)
        (primary / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        for name in ("tokenizer.json", "encoding.json"):
            (primary / name).symlink_to((reference / name).resolve(strict=True))
        for p in primary.iterdir():
            (secondary / p.name).symlink_to(Path("../inco") / p.name)
            (plain / p.name).symlink_to(Path("../inco") / p.name)
        (tmp / "inco").symlink_to(primary.name, target_is_directory=True)
        for folder, source in ((primary, args.inco), (secondary, reference)):
            (folder / "speculator").symlink_to(
                (source / "speculator").resolve(strict=True), target_is_directory=True
            )
        manifest = {
            "source": str(path),
            "size": size,
            "mtime_ns": path.stat().st_mtime_ns,
            "header_bytes": int(reader.data_offset),
            "header_sha256": hashlib.sha256(reader.data[: reader.data_offset]).hexdigest(),
            "target_tensors": len(w.used),
            "external_tensors": len(w.external["tensors"]),
            "adapter_bytes": (primary / "model.safetensors").stat().st_size,
            "w8_projections": args.w8,
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(tmp, out)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--w8", action="store_true", help="use the original Q8 codes for non-expert projections"
    )
    for flag in ("gguf", "reference", "inco", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    prepare(parser.parse_args())
