"""Tiny CPU-only pack checks. No real checkpoint or GPU required."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from pack import H, Pack, Tensors, bf, fp, gguf_rows, hadamard, quantize, target_rows, unpack


class PackTests(unittest.TestCase):
    def test_stored_group_layout_and_rounding(self):
        rng = np.random.default_rng(13)
        # Include a partial second 512-row conversion chunk, constant groups
        # and two different scales along the input dimension.
        x = rng.normal(size=(544, 128)).astype("f")
        x[:, 64:] *= 0.01
        x[1, :64] = 0
        x[513, 64:] = 0.25
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            with path.open("xb") as f:
                pack = Pack(f, SimpleNamespace(bits=4, threshold=0, refine=True))
                pack.lin("proj", x)
                pack.lin("core", x, 8)
                pack.lin("dense", x, 16)
                pack.finish()
            data = Tensors(path)
            dense = data("dense.weights.weights")
            np.testing.assert_array_equal(dense, fp(bf(x)))
            for key, bits, limit in [("proj", 4, 0.10), ("core", 8, 0.008)]:
                with self.subTest(bits=bits):
                    name = key + ".weights."
                    spec = json.loads(data.meta[name + "spec"])
                    self.assertEqual((spec["group_size"], spec["bits"]), (64, bits))
                    codes = data(name + "weights")
                    scales = data(name + "scales")
                    self.assertEqual(scales.shape, (2, len(x)))
                    groups = (len(x), 2, 64)
                    if bits == 4:
                        q = unpack(codes).reshape(groups)
                        y = q * scales.T[:, :, None] + data(name + "biases").T[:, :, None]
                    else:
                        q = codes.reshape(groups).astype("f") - 128
                        y = q * scales.T[:, :, None]
                    self.assertTrue(np.isfinite(y).all())
                    np.testing.assert_allclose(y[1, 0], 0, atol=1e-8)
                    np.testing.assert_allclose(y[513, 1], 0.25, atol=0.001)
                    rel = np.linalg.norm(y.reshape(x.shape)-x)/np.linalg.norm(x)
                    self.assertLess(rel, limit)
            self.assertEqual(set(data.h), data.used)

    def test_affine_nibbles_and_refinement(self):
        x = np.random.default_rng(7).normal(size=(32, 256)).astype("f")
        errors = []
        for refine in (False, True):
            codes, s, b = quantize(x, 4, refine)
            self.assertEqual(codes.shape, (32, 128))
            y = unpack(codes).reshape(32, 4, 64) * fp(bf(s)).T[:, :, None] + fp(bf(b)).T[:, :, None]
            errors.append(np.mean((x-y.reshape(x.shape))**2))
        self.assertLess(errors[1], errors[0])
        np.testing.assert_array_equal(unpack(np.array([[0x12, 0xfa]], dtype="u1")), [[2, 1, 10, 15]])

    def test_target_part_boundary_and_signs(self):
        signs = np.tile(np.array([1, -1], dtype="f"), H//2)
        scales = np.arange(1, 33, dtype="f")[None, :] / 32
        # Row 0 in the first partition: byte 130 - 128. Row 1 in the
        # second partition: nibble 9 - zero 6. Zeroes for output are
        # packed along vocab, for input along groups.
        ids = np.array([12417, 0, 12417])
        for output in (False, True):
            base = "decoder.embedding." + ("output_embedding." if output else "input_embedding.")
            table = {}
            for i in range(2):
                p = base + ("" if output else "quantized.") + f"parts.{i}."
                key = p + ("quantized." if output else "")
                table[key+"weights"] = np.full((2, H//(1+i)), 0x99 if i else 130, dtype="u1")
                values = np.concatenate([scales, scales/2])
                table[key+"scales"] = values.T if output else values
                if i:
                    z = np.full((32, 1), 0x62, dtype="u1") if output else np.full((2, 16), 0x66, dtype="u1")
                    table[key+"zero_points"] = z
                skey = p+"incoherence_signs.input_signs" if output else base+"incoherence_signs.output_signs"
                table[skey] = signs
            y = target_rows(table.__getitem__, ids, output)
            # A second normalized Hadamard inverts the first.
            for j, (factor, block) in enumerate([(1.5, 32 if output else 128), (2, 128), (1.5, 32 if output else 128)]):
                raw = hadamard(y[j]*signs, block)
                np.testing.assert_allclose(raw, np.repeat(scales[0]*factor, 64), atol=1e-5)

    def test_reject_duplicate_or_invalid_tensor(self):
        with tempfile.TemporaryFile() as file:
            pack = Pack(file, SimpleNamespace(bits=4, threshold=0, refine=False))
            pack.write("one", np.array([1.], dtype="f"))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                pack.write("one", np.array([1.], dtype="f"))
            for x in (np.zeros((32, 63)), np.full((32, 64), np.inf)):
                with self.assertRaisesRegex(ValueError, "bad matrix"):
                    pack.lin("bad", x)

    def test_spellbreak_q8_rows(self):
        # Q8_0: codes are offset by 128, scales transposed only on readout.
        codes = np.repeat(np.array([0, 128, 255], dtype="u1")[:, None], H, axis=1)
        scales = np.arange(1, 193, dtype="f").reshape(3, H // 32) / 256
        ids = np.array([2, 0, 1, 2])
        for output in (False, True):
            key = "decoder.embedding." + ("output_embedding.parts.0." if output else "input_embedding.")
            spec = dict(type="IntSpec", bits=8, group_size=32, is_symmetric=True,
                        layout="output_input" if output else "input_output")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.safetensors"
                with path.open("xb") as f:
                    pack = Pack(f, None)
                    pack.meta[key + "spec"] = json.dumps(spec)
                    pack.write(key + "weights", codes, "U8")
                    pack.write(key + "scales", scales.T if output else scales)
                    pack.finish()
                target = Tensors(path)
                expected = np.repeat(scales[ids], 32, axis=1) * np.array([127, -128, 0, 127])[:, None]
                np.testing.assert_array_equal(gguf_rows(target, ids, output), expected)
                target.meta[key + "spec"] = json.dumps(dict(spec, group_size=64))
                with self.assertRaisesRegex(ValueError, "Q8_0"):
                    gguf_rows(target, ids, output)


if __name__ == "__main__":
    unittest.main()
