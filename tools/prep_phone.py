"""Stage a model (Ling-mini-2.0, Gemma 4) for the iPhone app (copied into the app's Documents/ling):
  nonexpert.safetensors  every tensor except the routed experts (switch_mlp), byte-copied
  pack/                  the 16 KiB-aligned expert pack + index.json (same files the Mac engine reads)
  config.json, tokenizer.json, tokenizer_config.json
  reference.json         frozen input ids + greedy tokens of the Mac engine (bit-identical to stock mlx-lm)
usage: python3 ios/prep_ling_phone.py ling_mini_2_0_4bit pack_ling_mini review/iphone13pro/refpure_ling.json ios/stage/ling"""
import glob, json, os, shutil, struct, sys

src, pack, ref, dst = sys.argv[1:5]
os.makedirs(os.path.join(dst, "pack"), exist_ok=True)
for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
    shutil.copy2(os.path.join(src, f), dst)
for f in glob.glob(os.path.join(pack, "*")):
    d = os.path.join(dst, "pack", os.path.basename(f))
    if not (os.path.exists(d) and os.path.getsize(d) == os.path.getsize(f)):
        shutil.copy2(f, d)
shutil.copy2(ref, os.path.join(dst, "reference.json"))

names, hdrs = [], []
for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
    for k, v in hd.items():
        if k != "__metadata__" and ".switch_mlp." not in k and ".switch_glu." not in k and not k.startswith(("vision_tower", "embed_vision")):
            names.append((path, 8 + n, k, v))
off, out = 0, {"__metadata__": {"format": "mlx"}}
for path, base, k, v in names:
    s, e = v["data_offsets"]
    out[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + e - s]}
    off += e - s
hb = json.dumps(out, separators=(",", ":")).encode(); hb += b" " * ((8 - len(hb) % 8) % 8)
with open(os.path.join(dst, "nonexpert.safetensors"), "wb") as o:
    o.write(struct.pack("<Q", len(hb))); o.write(hb)
    for path, base, k, v in names:
        s, e = v["data_offsets"]
        with open(path, "rb") as h:
            h.seek(base + s); o.write(h.read(e - s))
print(f"[stage] {len(names)} non-expert tensors, {off / 1e9:.2f} GB; pack {sum(os.path.getsize(f) for f in glob.glob(os.path.join(dst, 'pack', '*'))) / 1e9:.2f} GB -> {dst}")
