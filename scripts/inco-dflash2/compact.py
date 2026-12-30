"""Make a separate, fixed-prefix Inco draft. The target and source files are read-only."""
import argparse
import json
import mmap
import struct
import sys
from array import array
from pathlib import Path


def header(file):
    size, = struct.unpack("<Q", file.read(8))
    if size > 100_000_000:
        raise ValueError("unexpected tensor header size")
    return json.loads(file.read(size)), 8 + size


def columns(file, count):
    tensors, start = header(file)
    item = tensors["decoder.embedding.output_embedding.row_positions"]
    vocab, = item["shape"]
    begin, end = item["data_offsets"]
    if item["dtype"] != "U32" or end - begin != vocab * 4 or not 0 < count <= vocab:
        raise ValueError("invalid vocabulary layout or prefix")
    file.seek(start + begin)
    positions = array("I")
    positions.fromfile(file, vocab)
    if sys.byteorder != "little":
        positions.byteswap()
    if sorted(positions) != list(range(vocab)):
        raise ValueError("row_positions is not a permutation")
    tokens = [0] * count
    for token, column in enumerate(positions):
        if column < count:
            tokens[column] = token
    return tokens, vocab


def quantize_rows(words):
    """Signed Q8, symmetric per row, with round-to-nearest-even BF16 scale."""
    import numpy as np

    values = (words.astype("<u4") << 16).view("<f4")
    if not np.isfinite(values).all():
        raise ValueError("non-finite selector weight")
    peak = np.abs(values).max(axis=1, keepdims=True)
    scale = np.where(peak == 0, np.float32(1), peak / 127)
    bits = scale.view("<u4")
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    scale = (rounded.astype("<u4") << 16).view("<f4")
    if not (scale > 0).all():
        raise ValueError("selector scale underflow")
    codes = np.rint(values / scale).clip(-127, 127).astype("i1")
    return np.hstack([codes.view("u1"), rounded.view("u1")])


def pack(source, dest, tokens, vocab, q8=False):
    tensors, start = header(source)
    key = "adapter.successor_codebook"
    book = tensors[key]
    rows, rank = book["shape"]
    begin, end = book["data_offsets"]
    stride = rank * 2
    if book["dtype"] != "BF16" or rows != vocab or end - begin != rows * stride:
        raise ValueError("unexpected selector format")
    pred = "adapter.predecessor_codebook"
    if q8:
        import numpy as np

        p = tensors[pred]
        lo, hi = p["data_offsets"]
        if rank % 2 or p["dtype"] != "BF16" or p["shape"] != [vocab, rank] or hi - lo != vocab * stride:
            raise ValueError("invalid Q8 predecessor table or odd selector rank")
    info = {"__metadata__": tensors.pop("__metadata__", {})}
    size = 4 * len(tokens)
    info["adapter.physical_successor_tokens"] = dict(dtype="U32", shape=[len(tokens)], data_offsets=[0, size])
    ordered = sorted(tensors.items(), key=lambda pair: pair[1]["data_offsets"][0])
    for name, spec in ordered:
        lo, hi = spec["data_offsets"]
        if q8 and name in (key, pred):
            n = len(tokens) if name == key else vocab
            name = "adapter.physical_successor_q8" if name == key else "adapter.predecessor_q8"
            spec = dict(dtype="U8", shape=[n, rank + 2])
            hi = lo + (rank + 2) * n
        elif name == key:
            name = "adapter.physical_successor_codebook"
            spec = dict(dtype="BF16", shape=[len(tokens), rank])
            hi = lo + stride * len(tokens)
        info[name] = dict(spec, data_offsets=[size, size + hi - lo])
        size += hi - lo
    raw = json.dumps(info, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data, dest.open("xb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        out.write(struct.pack(f"<{len(tokens)}I", *tokens))
        for name, spec in ordered:
            lo, hi = spec["data_offsets"]
            if q8 and name in (key, pred):
                table = np.ndarray((vocab, rank), "<u2", data, start + lo)
                order = np.asarray(tokens) if name == key else np.arange(vocab)
                for i in range(0, len(order), 4096):
                    out.write(quantize_rows(table[order[i:i + 4096]]).tobytes())
                del table
            elif name == key:
                for token in tokens:
                    offset = start + lo + token * stride
                    out.write(data[offset:offset + stride])
            else:
                out.write(memoryview(data)[start + lo:start + hi])
        if out.tell() != size + len(raw) + 8:
            raise ValueError("short tensor data")
        print(f"Draft: {len(data):,} -> {out.tell():,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--q8", action="store_true", help="Quantize both selector tables (requires NumPy)")
    args = parser.parse_args()
    src = args.model.resolve(strict=True)
    shape = json.loads(Path(__file__).with_name("coding.json").read_text())
    with (src / "model.safetensors").open("rb") as file:
        tokens, vocab = columns(file, shape["draft_rows"])
    args.dest.mkdir()
    spec = args.dest / "speculator"
    spec.mkdir()
    with (src / "speculator/model.safetensors").open("rb") as file:
        pack(file, spec / "model.safetensors", tokens, vocab, args.q8)
    (spec / "shapes.json").write_text(json.dumps({"default": shape}) + "\n")
    (spec / "config.json").write_bytes((src / "speculator/config.json").read_bytes())
    for name in ("assets", "tokenizer.json", "config.json", "encoding.json", "model.safetensors"):
        (args.dest / name).symlink_to((src / name).resolve(strict=True))


if __name__ == "__main__":
    main()
