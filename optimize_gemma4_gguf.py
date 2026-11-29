import argparse
import os
import time
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType


def copy_metadata(reader: GGUFReader, writer: GGUFWriter, patch_token50: bool = True, extra_kv: dict | None = None):
    for key, field in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        if key == "general.architecture":
            continue  # already set by GGUFWriter(arch=...)
        vtype = field.types[0]
        sub_type = field.types[1] if vtype == GGUFValueType.ARRAY else None
        val = field.contents()
        if patch_token50 and key == "tokenizer.ggml.token_type":
            val = list(val)
            if len(val) > 50 and val[50] != 3:
                old_t = val[50]
                val[50] = 3  # <|tool_response> -> CONTROL
                print(f"  [patch] tokenizer.ggml.token_type[50] (<|tool_response>): {old_t} -> 3 (CONTROL)")
        writer.add_key_value(key, val, vtype, sub_type=sub_type)
    if extra_kv:
        for k, (v, vt) in extra_kv.items():
            writer.add_key_value(k, v, vt)


def fold_down_exps_scale(t_weight, scales: np.ndarray) -> np.ndarray:
    """Fold per-expert F32 scale [n_expert] into Q8_0 or Q5_1 FP16 block headers."""
    qtype = t_weight.tensor_type
    raw = np.array(t_weight.data, dtype=np.uint8, copy=True)  # [n_expert, ne1, row_bytes]
    n_exp = raw.shape[0]
    assert len(scales) == n_exp, f"scale len {len(scales)} != n_exp {n_exp}"
    scales_f32 = scales.astype(np.float32)

    if qtype == GGMLQuantizationType.Q8_0:
        # block_q8_0: 34 bytes = [ggml_half d (2B), int8 qs[32] (32B)]
        blocks = raw.reshape(n_exp, -1, 34)
        d = blocks[:, :, 0:2].view(np.float16).astype(np.float32)
        d_new = (d * scales_f32[:, None, None]).astype(np.float16)
        blocks[:, :, 0:2] = d_new.view(np.uint8)
    elif qtype == GGMLQuantizationType.Q5_1:
        # block_q5_1: 24 bytes = [ggml_half d (2B), ggml_half m (2B), uint8 qh[4], uint8 qs[16]]
        blocks = raw.reshape(n_exp, -1, 24)
        dm = blocks[:, :, 0:4].view(np.float16).astype(np.float32)  # [n_exp, n_blk, 2]
        dm_new = (dm * scales_f32[:, None, None]).astype(np.float16)
        blocks[:, :, 0:4] = dm_new.view(np.uint8)
    else:
        raise ValueError(f"Unsupported qtype for scale folding: {qtype}")
    return raw


def permute_rows_qk_global(t_weight, d_head: int = 512, n_rot: int = 128) -> np.ndarray:
    """Lossless byte-level row permutation of wq/wk for compact K=V: [A|B|C|D] -> [A|C|B|D]."""
    raw = np.array(t_weight.data, dtype=np.uint8, copy=False)  # [n_heads * d_head, row_bytes]
    assert raw.ndim == 2 and raw.shape[0] % d_head == 0
    n_heads = raw.shape[0] // d_head
    half_head = d_head // 2
    half_rot = n_rot // 2
    idx = np.concatenate([
        np.arange(0, half_rot),
        np.arange(half_head, half_head + half_rot),
        np.arange(half_rot, half_head),
        np.arange(half_head + half_rot, d_head),
    ])
    reshaped = raw.reshape(n_heads, d_head, raw.shape[1])
    permuted = np.ascontiguousarray(reshaped[:, idx, :]).reshape(raw.shape)
    return permuted


def permute_cols_wo_global(t_weight, d_head: int = 512, n_rot: int = 128):
    """Column permutation of global wo for compact K=V: [A|B|C|D] -> [B|D|A|C].
    If Q8_0 (block size 32), does 100% lossless block-level copy!
    If Q5_K (block size 256), dequantizes and re-encodes to Q8_0 (preserving >99.99% fidelity).
    """
    qtype = t_weight.tensor_type
    half_head = d_head // 2
    half_rot = n_rot // 2
    idx = np.concatenate([
        np.arange(half_rot, half_head),
        np.arange(half_head + half_rot, d_head),
        np.arange(0, half_rot),
        np.arange(half_head, half_head + half_rot),
    ])

    if qtype == GGMLQuantizationType.Q8_0:
        # 64 and 192 are exact multiples of 32 (QK8_0): 100% lossless block copy!
        raw = np.array(t_weight.data, dtype=np.uint8, copy=False)  # [n_embd, n_heads*d_head/32 * 34]
        n_rows = raw.shape[0]
        n_blk_per_head = d_head // 32
        n_heads = (raw.shape[1] // 34) // n_blk_per_head
        idx_blk = np.concatenate([
            np.arange(half_rot // 32, half_head // 32),
            np.arange((half_head + half_rot) // 32, d_head // 32),
            np.arange(0, half_rot // 32),
            np.arange(half_head // 32, (half_head + half_rot) // 32),
        ])
        blocks = raw.reshape(n_rows, n_heads, n_blk_per_head, 34)
        permuted = np.ascontiguousarray(blocks[:, :, idx_blk, :]).reshape(raw.shape)
        return permuted, GGMLQuantizationType.Q8_0
    else:
        w = gguf.quants.dequantize(t_weight.data, qtype).astype(np.float32)  # [n_embd, n_heads * d_head]
        n_rows, n_cols = w.shape
        n_heads = n_cols // d_head
        w_perm = np.ascontiguousarray(w.reshape(n_rows, n_heads, d_head)[:, :, idx]).reshape(n_rows, n_cols)
        q = gguf.quants.quantize(w_perm, GGMLQuantizationType.Q8_0)
        return q, GGMLQuantizationType.Q8_0


def optimize_main_gemma4(in_path: str, out_path: str):
    t0 = time.time()
    print(f"Opening {in_path} ...")
    reader = GGUFReader(in_path, "r")
    tensors = {t.name: t for t in reader.tensors}

    arch = reader.fields["general.architecture"].contents()
    assert arch == "gemma4", f"Expected gemma4, got {arch}"
    n_layer = int(reader.fields["gemma4.block_count"].contents())
    n_embd = int(reader.fields["gemma4.embedding_length"].contents())
    swa_pattern = list(reader.fields["gemma4.attention.sliding_window_pattern"].contents())
    d_head_full = int(reader.fields["gemma4.attention.key_length"].contents())
    n_rot_compact = d_head_full // 4

    # Plan tensor transformations
    skip_tensors = set()
    fuse_qkv_layers = set()
    global_layers = {i for i in range(n_layer) if not swa_pattern[i]}

    for i in range(n_layer):
        if i in global_layers:
            continue
        kq, kk, kv = f"blk.{i}.attn_q.weight", f"blk.{i}.attn_k.weight", f"blk.{i}.attn_v.weight"
        if kq in tensors and kk in tensors and kv in tensors:
            if tensors[kq].tensor_type == tensors[kk].tensor_type == tensors[kv].tensor_type:
                fuse_qkv_layers.add(i)
                skip_tensors.update([kq, kk, kv])

    # Fold router scales and down_exps scales, omit rope_freqs.weight
    if "rope_freqs.weight" in tensors:
        skip_tensors.add("rope_freqs.weight")
    for i in range(n_layer):
        if f"blk.{i}.ffn_gate_inp.scale" in tensors:
            skip_tensors.add(f"blk.{i}.ffn_gate_inp.scale")
        if f"blk.{i}.ffn_down_exps.scale" in tensors:
            skip_tensors.add(f"blk.{i}.ffn_down_exps.scale")

    print(f"Plan: {len(fuse_qkv_layers)} SWA QKV-fused layers, {len(global_layers)} pre-permuted global layers, "
          f"{n_layer} folded router scales, {n_layer} folded down_exps scales")

    writer = GGUFWriter(out_path, arch=arch)
    copy_metadata(
        reader, writer, patch_token50=True,
        extra_kv={"gemma4.attention.compact_kv_prepermuted": (True, GGUFValueType.BOOL)},
    )

    # Build ordered write plan: list of (name, producer_callable, shape, dtype, nbytes, raw_dtype)
    plan = []

    def add_plan_entry(name, shape, dtype, nbytes, raw_dtype, fn):
        writer.add_tensor_info(name, shape, dtype, nbytes, raw_dtype=raw_dtype)
        plan.append((name, fn))

    # First add fused QKV tensors right where attn_q appeared, and keep original tensor order for everything else
    emitted_qkv = set()
    for t in reader.tensors:
        name = t.name
        if name in skip_tensors:
            # Check if this is attn_q of a fused QKV layer -> emit fused attn_qkv here
            if name.startswith("blk.") and name.endswith(".attn_q.weight"):
                il = int(name.split(".")[1])
                if il in fuse_qkv_layers and il not in emitted_qkv:
                    emitted_qkv.add(il)
                    tq = tensors[f"blk.{il}.attn_q.weight"]
                    tk = tensors[f"blk.{il}.attn_k.weight"]
                    tv = tensors[f"blk.{il}.attn_v.weight"]
                    qtype = tq.tensor_type
                    row_bytes = tq.data.shape[1]
                    tot_rows = tq.data.shape[0] + tk.data.shape[0] + tv.data.shape[0]
                    tot_bytes = tq.n_bytes + tk.n_bytes + tv.n_bytes
                    def make_qkv(tq=tq, tk=tk, tv=tv):
                        return np.concatenate([
                            np.array(tq.data, dtype=np.uint8, copy=False),
                            np.array(tk.data, dtype=np.uint8, copy=False),
                            np.array(tv.data, dtype=np.uint8, copy=False),
                        ], axis=0)
                    add_plan_entry(f"blk.{il}.attn_qkv.weight", (tot_rows, row_bytes), np.dtype(np.uint8), tot_bytes, qtype, make_qkv)
            continue

        # Handle global layer pre-permutations
        if name.startswith("blk."):
            parts = name.split(".")
            il = int(parts[1])
            suffix = ".".join(parts[2:])

            if il in global_layers and suffix in ("attn_q.weight", "attn_k.weight"):
                add_plan_entry(name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type,
                               lambda t=t: permute_rows_qk_global(t, d_head_full, n_rot_compact))
                continue

            if il in global_layers and suffix == "attn_output.weight":
                # Re-encode Q5_K -> Q8_0 for exact column permutation
                n_rows = int(t.shape[1])
                n_cols = int(t.shape[0])
                q8_row_bytes = (n_cols // 32) * 34
                add_plan_entry(name, (n_rows, q8_row_bytes), np.dtype(np.uint8), n_rows * q8_row_bytes,
                               GGMLQuantizationType.Q8_0,
                               lambda t=t: permute_cols_wo_global(t, d_head_full, n_rot_compact)[0])
                continue

            if suffix == "ffn_gate_inp.weight" and f"blk.{il}.ffn_gate_inp.scale" in tensors:
                ts = tensors[f"blk.{il}.ffn_gate_inp.scale"]
                def make_router(tw=t, ts=ts):
                    w = np.array(tw.data, dtype=np.float32, copy=False).astype(np.float64)
                    s = np.array(ts.data, dtype=np.float32, copy=False).astype(np.float64) / np.sqrt(float(n_embd))
                    return (w * s[None, :]).astype(np.float32)
                add_plan_entry(name, t.data.shape, np.dtype(np.float32), t.n_bytes, None, make_router)
                continue

            if suffix == "ffn_down_exps.weight" and f"blk.{il}.ffn_down_exps.scale" in tensors:
                ts = tensors[f"blk.{il}.ffn_down_exps.scale"]
                def make_down_exps(tw=t, ts=ts):
                    s = np.array(ts.data, dtype=np.float32, copy=False)
                    return fold_down_exps_scale(tw, s)
                add_plan_entry(name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type, make_down_exps)
                continue

        # Passthrough tensor
        raw_dt = None if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16) else t.tensor_type
        add_plan_entry(name, t.data.shape, t.data.dtype, t.n_bytes, raw_dt, lambda t=t: t.data)

    print(f"Writing header & tensor info ({len(plan)} tensors, down from {len(reader.tensors)}) ...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    bytes_written = 0
    for idx, (name, fn) in enumerate(plan):
        arr = fn()
        writer.write_tensor_data(arr)
        bytes_written += arr.nbytes
        if (idx + 1) % 100 == 0 or idx + 1 == len(plan):
            dt = time.time() - t0
            print(f"  [{idx+1:3d}/{len(plan)}] {bytes_written/1024**3:6.2f} GiB written ({dt:.1f}s)")

    writer.close()
    print(f"Done: {out_path} ({os.path.getsize(out_path)/1024**3:.3f} GiB) in {time.time()-t0:.1f}s")


def optimize_mtp(in_path: str, out_path: str, quantize_embd: bool = True):
    t0 = time.time()
    print(f"Optimizing MTP {in_path} -> {out_path} ...")
    reader = GGUFReader(in_path, "r")
    arch = reader.fields["general.architecture"].contents()
    assert arch == "gemma4-assistant", f"Expected gemma4-assistant, got {arch}"
    swa_pattern = list(reader.fields["gemma4-assistant.attention.sliding_window_pattern"].contents())
    d_head_full = int(reader.fields["gemma4-assistant.attention.key_length"].contents())
    n_rot_compact = d_head_full // 4
    global_layers = {i for i, is_swa in enumerate(swa_pattern) if not is_swa}

    writer = GGUFWriter(out_path, arch=arch)
    copy_metadata(
        reader, writer, patch_token50=True,
        extra_kv={"gemma4-assistant.attention.compact_kv_prepermuted": (True, GGUFValueType.BOOL)},
    )

    plan = []
    for t in reader.tensors:
        name = t.name
        if name == "rope_freqs.weight":
            continue
        if name.startswith("blk."):
            parts = name.split(".")
            il = int(parts[1])
            suffix = ".".join(parts[2:])
            if il in global_layers and suffix == "attn_q.weight":
                writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.n_bytes, raw_dtype=t.tensor_type)
                plan.append((name, lambda t=t: permute_rows_qk_global(t, d_head_full, n_rot_compact)))
                continue
            if il in global_layers and suffix == "attn_output.weight":
                writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.n_bytes, raw_dtype=t.tensor_type)
                plan.append((name, lambda t=t: permute_cols_wo_global(t, d_head_full, n_rot_compact)[0]))
                continue
        if quantize_embd and name == "token_embd.weight" and t.tensor_type == GGMLQuantizationType.Q8_0:
            # Quantize MTP output/embd Q8_0 (272 MB) -> Q5_0 (176 MB): faster draft, 0 target quality loss!
            n_rows = int(t.shape[1])
            n_cols = int(t.shape[0])  # 1024, divisible by 32!
            q50_row_bytes = (n_cols // 32) * 22
            writer.add_tensor_info(name, (n_rows, q50_row_bytes), np.dtype(np.uint8), n_rows * q50_row_bytes,
                                   raw_dtype=GGMLQuantizationType.Q5_0)
            def make_embd(t=t):
                w = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
                return gguf.quants.quantize(w, GGMLQuantizationType.Q5_0)
            plan.append((name, make_embd))
            continue

        raw_dt = None if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16) else t.tensor_type
        writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.n_bytes, raw_dtype=raw_dt)
        plan.append((name, lambda t=t: t.data))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for name, fn in plan:
        writer.write_tensor_data(fn())
    writer.close()
    print(f"Done MTP: {out_path} ({os.path.getsize(out_path)/1024**2:.1f} MiB) in {time.time()-t0:.1f}s")


def optimize_mmproj(in_path: str, out_path: str):
    t0 = time.time()
    print(f"Optimizing mmproj {in_path} -> {out_path} ...")
    reader = GGUFReader(in_path, "r")
    arch = reader.fields["general.architecture"].contents()
    writer = GGUFWriter(out_path, arch=arch)
    copy_metadata(reader, writer, patch_token50=False)

    plan = []
    for t in reader.tensors:
        name = t.name
        if t.tensor_type == GGMLQuantizationType.F16 and len(t.shape) == 2 and int(t.shape[0]) % 32 == 0 and (
            name.startswith("v.blk.") or name == "mm.input_projection.weight"
        ):
            n_rows = int(t.shape[1])
            n_cols = int(t.shape[0])
            q8_row_bytes = (n_cols // 32) * 34
            writer.add_tensor_info(name, (n_rows, q8_row_bytes), np.dtype(np.uint8), n_rows * q8_row_bytes,
                                   raw_dtype=GGMLQuantizationType.Q8_0)
            def make_q8(t=t):
                w = np.array(t.data, dtype=np.float16, copy=False).astype(np.float32)
                return gguf.quants.quantize(w, GGMLQuantizationType.Q8_0)
            plan.append((name, make_q8))
            continue
        if name == "v.position_embd.weight" and t.tensor_type == GGMLQuantizationType.F32:
            writer.add_tensor_info(name, t.data.shape, np.dtype(np.float16), t.n_bytes // 2, raw_dtype=None)
            plan.append((name, lambda t=t: np.array(t.data, dtype=np.float32, copy=False).astype(np.float16)))
            continue

        raw_dt = None if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16) else t.tensor_type
        writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.n_bytes, raw_dtype=raw_dt)
        plan.append((name, lambda t=t: t.data))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for name, fn in plan:
        writer.write_tensor_data(fn())
    writer.close()
    print(f"Done mmproj: {out_path} ({os.path.getsize(out_path)/1024**2:.1f} MiB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in-main", type=str, default="Gemma4-26B-A4B-Q4_K_M.gguf")
    p.add_argument("--out-main", type=str, default="Gemma4-26B-A4B-Q4_K_M-opt.gguf")
    p.add_argument("--in-mtp", type=str, default="mtp-gemma-4-26B-A4B-it-Q8_0.gguf")
    p.add_argument("--out-mtp", type=str, default="mtp-gemma-4-26B-A4B-it-opt.gguf")
    p.add_argument("--in-mmproj", type=str, default="mmproj-gemma4-26b-F16.gguf")
    p.add_argument("--out-mmproj", type=str, default="mmproj-gemma4-26b-Q8_0.gguf")
    p.add_argument("--all", action="store_true", help="Optimize all three GGUF files")
    p.add_argument("--mtp", action="store_true", help="Optimize MTP GGUF file")
    p.add_argument("--mmproj", action="store_true", help="Optimize mmproj GGUF file")
    args = p.parse_args()
    if args.in_main and args.out_main:
        optimize_main_gemma4(
            args.in_main,
            args.out_main
        )
    if args.all or args.mtp:
        optimize_mtp(
            args.in_mtp,
            args.out_mtp
        )
    if args.all or args.mmproj:
        optimize_mmproj(
            args.in_mmproj,
            args.out_mmproj
        )
