import hashlib
import os
import re
import sys
from collections import defaultdict
import numpy as np
from gguf import GGUFReader


def print_help():
    print(
        """Použití:
  python gguf_suite_audit.py <model.gguf | model-00001-of-0000N.gguf> [--auto]

Popis:
  Zkontroluje hlavní GGUF soubor (včetně všech shardů při zadání prvního shardu)
  na duplicity, nevyužité bajty, samé nuly, velké nekvantované vrstvy, NaN/Inf,
  verze formátu a klíčová metadata.

Volby:
  --auto      Najde ve stejné složce další .gguf soubory (předpokládá, že patří
              k danému kořenovému modelu jako mtp, dflash, mmproj, lora nebo qlora)
              a otestuje jejich strukturu, metadata, tenzory a kompatibilitu.
  -h, --help  Vypíše tuto nápovědu.
"""
    )


def get_kv_raw(reader: GGUFReader, key: str):
    field = reader.fields.get(key)
    if field is None or not getattr(field, "parts", None):
        return None
    try:
        idx = field.data[0] if getattr(field, "data", None) else -1
        val = field.parts[idx]
        if isinstance(val, (bytes, bytearray, np.ndarray)):
            # Pokud jde o pole bytů reprezentující řetězec
            if getattr(field, "types", None) and len(field.types) > 0:
                pass
            raw_b = bytes(val)
            try:
                return raw_b.decode("utf-8")
            except UnicodeDecodeError:
                pass
        if isinstance(val, np.ndarray) and val.size == 1:
            return val.item()
        return val
    except Exception:
        return None


def get_kv_str(reader: GGUFReader, key: str):
    field = reader.fields.get(key)
    if field is None or not getattr(field, "parts", None):
        return None
    try:
        idx = field.data[0] if getattr(field, "data", None) else -1
        val = field.parts[idx]
        if isinstance(val, (bytes, bytearray, np.ndarray)):
            return bytes(val).decode("utf-8", errors="replace").rstrip("\x00")
        return str(val)
    except Exception:
        return None


def get_kv_int(reader: GGUFReader, key: str):
    field = reader.fields.get(key)
    if field is None or not getattr(field, "parts", None):
        return None
    try:
        val = field.parts[-1][0]
        return int(val)
    except Exception:
        return None


def get_kv_float(reader: GGUFReader, key: str):
    field = reader.fields.get(key)
    if field is None or not getattr(field, "parts", None):
        return None
    try:
        val = field.parts[-1][0]
        return float(val)
    except Exception:
        return None


def resolve_shard_paths(first_path: str):
    abs_path = os.path.abspath(first_path)
    directory = os.path.dirname(abs_path)
    filename = os.path.basename(abs_path)

    match = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", filename, re.IGNORECASE)
    if not match:
        return [abs_path], None, []

    prefix, _, total_str = match.groups()
    first_reader = GGUFReader(abs_path, "r")
    expected_total = get_kv_int(first_reader, "split.count") or int(total_str)

    shard_paths = []
    missing = []
    for i in range(1, expected_total + 1):
        candidate = os.path.join(directory, f"{prefix}-{i:05d}-of-{total_str}.gguf")
        shard_paths.append(candidate)
        if not os.path.exists(candidate):
            missing.append(candidate)

    return shard_paths, expected_total, missing


def tensor_to_float32_array(t, mv: memoryview):
    ttype_upper = str(t.tensor_type).upper()
    if "F32" in ttype_upper:
        arr = np.frombuffer(mv, dtype="<f4")
        return arr.astype(np.float32, copy=False)
    if "BF16" in ttype_upper:
        u16 = np.frombuffer(mv, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view("<f4")
    if "F16" in ttype_upper:
        arr = np.frombuffer(mv, dtype="<f2")
        return arr.astype(np.float32)
    return None


def inspect_metadata_and_version(reader: GGUFReader, role: str):
    gguf_ver = getattr(reader, "version", None)
    meta = {
        "gguf_version": gguf_ver,
        "arch": get_kv_str(reader, "general.architecture"),
        "gen_type": get_kv_str(reader, "general.type"),
        "file_type": get_kv_int(reader, "general.file_type"),
        "quant_ver": get_kv_int(reader, "general.quantization_version"),
        "adapter_type": get_kv_str(reader, "adapter.type"),
        "adapter_alpha": get_kv_float(reader, "adapter.alpha"),
        "split_count": get_kv_int(reader, "split.count"),
    }

    notes = []
    errors = []

    if gguf_ver is None:
        errors.append("Chybí verze GGUF hlavičky.")
    elif gguf_ver < 2 or gguf_ver > 3:
        notes.append(f"Neobvyklá verze GGUF kontejneru: v{gguf_ver}")

    if role == "MAIN":
        if not meta["arch"]:
            errors.append("Chybí klíč 'general.architecture'.")
        if meta["file_type"] is None:
            notes.append("Chybí klíč 'general.file_type'.")
    elif role in ("LORA", "QLORA"):
        if meta["gen_type"] != "adapter":
            notes.append(f"general.type='{meta['gen_type']}' (očekáváno 'adapter').")
        if meta["adapter_type"] and meta["adapter_type"].lower() != "lora":
            notes.append(f"adapter.type='{meta['adapter_type']}'.")
        if meta["adapter_alpha"] is None:
            notes.append("Chybí klíč 'adapter.alpha'.")
    elif role == "MMPROJ":
        if not meta["gen_type"] and not meta["arch"]:
            notes.append("Chybí 'general.type' i 'general.architecture'.")

    return meta, notes, errors


def detect_companion_kind(path: str, reader: GGUFReader) -> str:
    fname = os.path.basename(path).lower()
    gtype = (get_kv_str(reader, "general.type") or "").lower()
    atype = (get_kv_str(reader, "adapter.type") or "").lower()
    arch = (get_kv_str(reader, "general.architecture") or "").lower()
    t_names = " ".join(t.name.lower() for t in reader.tensors[:40])

    has_quant = any(
        k in str(t.tensor_type).upper()
        for t in reader.tensors
        for k in ("Q4", "Q5", "Q6", "Q8", "IQ")
    )

    if "qlora" in fname or (("lora" in fname or atype == "lora" or gtype == "adapter") and has_quant):
        return "QLORA"
    if gtype == "adapter" or atype == "lora" or "lora" in fname or "lora" in t_names:
        return "LORA"
    if gtype == "mmproj" or arch == "clip" or "mmproj" in fname or "vision" in fname:
        return "MMPROJ"
    if "dflash" in fname or "dflash" in t_names:
        return "DFLASH"
    if "mtp" in fname or "mtp" in t_names:
        return "MTP"
    return "COMPANION_GGUF"


def analyze_lora_tensors(comp_tensor_map: dict, base_tensor_map: dict):
    """Podrobnější kontrola tenzorů LoRA/QLoRA proti základním vahám."""
    matched = 0
    unmatched = 0
    dim_mismatches = []
    ranks_found = defaultdict(int)
    role_counts = defaultdict(int)
    dtypes_found = defaultdict(int)

    for tname, (tshape, ttype_str, _) in comp_tensor_map.items():
        dtypes_found[ttype_str] += 1
        lower_name = tname.lower()

        if re.search(r"(\.lora_a|\.a|_a)(\.weight)?$", lower_name):
            role = "A"
        elif re.search(r"(\.lora_b|\.b|_b)(\.weight)?$", lower_name):
            role = "B"
        else:
            role = "OTHER"
        role_counts[role] += 1

        # Odvození názvu tenzoru v základním modelu
        target = re.sub(
            r"(\.lora_[ab]|\.a|\.b|_a|_b)(?=\.weight$|$)",
            "",
            tname,
            flags=re.IGNORECASE,
        )
        # Pokud název nekončí na .weight a v base existuje varianta s .weight
        candidates = [target]
        if not target.endswith(".weight"):
            candidates.append(f"{target}.weight")

        base_match = next((c for c in candidates if c in base_tensor_map), None)
        if base_match is None:
            unmatched += 1
            continue

        matched += 1
        bshape = base_tensor_map[base_match][0]

        if len(tshape) >= 2 and len(bshape) >= 2:
            # U LoRA matic bývá jeden rozměr rank (typicky menší) a druhý odpovídá rozměru cílové matice
            min_dim = min(tshape)
            max_dim = max(tshape)
            ranks_found[min_dim] += 1

            if min_dim <= 0:
                dim_mismatches.append((tname, tshape, base_match, bshape, "rank <= 0"))
            elif max_dim not in bshape:
                dim_mismatches.append((tname, tshape, base_match, bshape, "max rozměr nesedí na cíl"))
        elif len(tshape) == 1:
            ranks_found[tshape[0]] += 1
            if tshape[0] not in bshape:
                dim_mismatches.append((tname, tshape, base_match, bshape, "1D rozměr nesedí"))

    return {
        "matched": matched,
        "unmatched": unmatched,
        "dim_mismatches": dim_mismatches,
        "ranks_found": dict(ranks_found),
        "role_counts": dict(role_counts),
        "dtypes_found": dict(dtypes_found),
    }


def audit_single_gguf(path: str, outlier_threshold: float = 1e4):
    file_size = os.path.getsize(path)
    reader = GGUFReader(path, "r")
    data_start = int(reader.data_offset)

    names = defaultdict(int)
    hashes = defaultdict(list)
    tensor_map = {}
    total_tensor_bytes = 0
    zero_tensors = []
    bad_floats = []

    for t in reader.tensors:
        size = int(t.data.nbytes)
        total_tensor_bytes += size
        names[t.name] += 1
        shape = tuple(int(x) for x in t.shape)
        ttype_str = str(t.tensor_type)
        tensor_map[t.name] = (shape, ttype_str, size)

        mv = memoryview(t.data)
        h = hashlib.sha256(mv).hexdigest()[:16]
        hashes[h].append((t.name, size, ttype_str))

        raw = mv.tobytes()
        if len(raw) > 0 and raw.count(b"\x00") == len(raw):
            zero_tensors.append((t.name, size))

        f32 = tensor_to_float32_array(t, mv)
        if f32 is not None and f32.size > 0:
            nan_cnt = int(np.isnan(f32).sum())
            inf_cnt = int(np.isinf(f32).sum())
            finite = f32[np.isfinite(f32)]
            max_abs = float(np.max(np.abs(finite))) if finite.size > 0 else 0.0
            if nan_cnt > 0 or inf_cnt > 0 or max_abs >= outlier_threshold:
                bad_floats.append((t.name, ttype_str, nan_cnt, inf_cnt, max_abs))

    unaccounted = file_size - data_start - total_tensor_bytes
    dup_names = {k: v for k, v in names.items() if v > 1}
    dup_hashes = {h: v for h, v in hashes.items() if len(v) > 1}

    return {
        "path": path,
        "reader": reader,
        "arch": get_kv_str(reader, "general.architecture"),
        "file_size": file_size,
        "data_start": data_start,
        "total_tensor_bytes": total_tensor_bytes,
        "unaccounted": unaccounted,
        "tensor_count": len(reader.tensors),
        "tensor_map": tensor_map,
        "dup_names": dup_names,
        "dup_hashes": dup_hashes,
        "zero_tensors": zero_tensors,
        "bad_floats": bad_floats,
    }


def check_companion_compatibility(base_info: dict, comp_path: str, outlier_threshold: float = 1e4):
    info = audit_single_gguf(comp_path, outlier_threshold=outlier_threshold)
    kind = detect_companion_kind(comp_path, info["reader"])
    meta, meta_notes, meta_errors = inspect_metadata_and_version(info["reader"], kind)

    issues = list(meta_errors)
    warnings = list(meta_notes)

    if info["dup_names"]:
        issues.append(f"Duplicitní názvy tenzorů: {list(info['dup_names'].keys())[:5]}")
    if info["dup_hashes"]:
        issues.append(f"Duplicitní obsah tenzorů (hash shody): {len(info['dup_hashes'])} skupin")
    if info["zero_tensors"]:
        issues.append(f"Tenzory samé nuly: {[x[0] for x in info['zero_tensors'][:5]]}")
    if info["bad_floats"]:
        issues.append(f"NaN/Inf/outlier tenzory: {[(x[0], x[2], x[3]) for x in info['bad_floats'][:5]]}")
    if abs(info["unaccounted"]) > 1024 * 1024:
        warnings.append(f"Nevyužité/extra bajty mimo tenzory: {info['unaccounted'] / (1024**2):.2f} MB")

    base_arch = (base_info.get("arch") or "").lower()
    comp_arch = (meta.get("arch") or "").lower()
    base_ver = base_info.get("gguf_version")
    comp_ver = meta.get("gguf_version")

    if base_ver and comp_ver and base_ver != comp_ver:
        warnings.append(f"Rozdílná verze GGUF: model=v{base_ver}, {kind}=v{comp_ver}")

    if kind in ("LORA", "QLORA", "MTP", "DFLASH"):
        if base_arch and comp_arch and base_arch != comp_arch:
            issues.append(f"Nesedí architektura: model='{base_arch}', {kind}='{comp_arch}'")
        elif not comp_arch:
            warnings.append("Chybí metadata general.architecture")

    lora_stats = None
    if kind in ("LORA", "QLORA"):
        lora_stats = analyze_lora_tensors(info["tensor_map"], base_info["tensor_map"])
        if lora_stats["matched"] == 0 and info["tensor_count"] > 0:
            warnings.append("Žádný tenzor adaptéru se nepodařilo napárovat na název tenzoru v modelu")
        if lora_stats["dim_mismatches"]:
            issues.append(f"Nesoulad rozměrů u {len(lora_stats['dim_mismatches'])} tenzorů adaptéru")
        if len(lora_stats["ranks_found"]) > 1:
            warnings.append(f"Více různých hodnot ranku v tenzorech: {lora_stats['ranks_found']}")

    status = "OK" if not issues else "CHYBA"
    print(
        f"\n[{kind}] {os.path.basename(comp_path)} -> {status} "
        f"(GGUF v{comp_ver or '?'}, {info['file_size'] / (1024**2):.2f} MB, "
        f"tenzorů: {info['tensor_count']}, arch: {comp_arch or '?'})"
    )
    print(
        f"  Metadata: type={meta['gen_type'] or '-'}, file_type={meta['file_type']}, "
        f"quant_ver={meta['quant_ver']}, alpha={meta['adapter_alpha']}"
    )

    if lora_stats is not None:
        print(
            f"  LoRA/QLoRA tenzory: spárováno={lora_stats['matched']}, "
            f"nespárováno={lora_stats['unmatched']}, role={lora_stats['role_counts']}, "
            f"ranks={lora_stats['ranks_found']}, dtypes={lora_stats['dtypes_found']}"
        )
        for tname, tshape, bname, bshape, reason in lora_stats["dim_mismatches"][:5]:
            print(f"    [TVAR] {tname} {tshape} vs {bname} {bshape} ({reason})")

    for w in warnings:
        print(f"  [VAROVÁNÍ] {w}")
    for err in issues:
        print(f"  [PROBLÉM]  {err}")


def run_audit(first_path: str, auto_companions: bool = False):
    shard_paths, expected_total, missing = resolve_shard_paths(first_path)
    if missing:
        print("CHYBA: Chybí některé shardy hlavního modelu:")
        for m in missing:
            print(f"  - {m}")
        return

    base_tensors = {}
    base_arch = None
    base_ver = None
    total_file_size = 0
    total_meta_bytes = 0
    total_tensor_bytes = 0
    total_unaccounted = 0

    for idx, spath in enumerate(shard_paths, start=1):
        info = audit_single_gguf(spath)
        meta, meta_notes, meta_errors = inspect_metadata_and_version(info["reader"], "MAIN")

        if idx == 1:
            base_arch = meta["arch"]
            base_ver = meta["gguf_version"]
            print(
                f"Hlavní metadata: GGUF v{base_ver or '?'}, arch={base_arch or '?'}, "
                f"type={meta['gen_type'] or '-'}, file_type={meta['file_type']}, "
                f"quant_ver={meta['quant_ver']}"
            )
            if expected_total and meta["split_count"] not in (None, expected_total):
                print(f"  [VAROVÁNÍ] split.count ({meta['split_count']}) nesedí na očekávaný počet shardů ({expected_total}).")
            for err in meta_errors:
                print(f"  [PROBLÉM]  {err}")
            for n in meta_notes:
                print(f"  [VAROVÁNÍ] {n}")

        base_tensors.update(info["tensor_map"])
        total_file_size += info["file_size"]
        total_meta_bytes += info["data_start"]
        total_tensor_bytes += info["total_tensor_bytes"]
        total_unaccounted += info["unaccounted"]

        print(
            f"[Hlavní shard {idx}/{len(shard_paths)}] {os.path.basename(spath)} | "
            f"{info['file_size'] / (1024**2):.2f} MB | tenzorů: {info['tensor_count']} | "
            f"extra: {info['unaccounted'] / (1024**2):.2f} MB | "
            f"dup_hash: {len(info['dup_hashes'])} | nuly: {len(info['zero_tensors'])} | "
            f"bad_float: {len(info['bad_floats'])}"
        )

    print(
        f"\nSouhrn hlavního modelu: soubory={total_file_size / (1024**2):.2f} MB, "
        f"tenzory={total_tensor_bytes / (1024**2):.2f} MB, "
        f"extra={total_unaccounted / (1024**2):.2f} MB"
    )

    if auto_companions:
        base_dir = os.path.dirname(os.path.abspath(shard_paths[0]))
        known_files = {os.path.abspath(p).lower() for p in shard_paths}
        companions = []

        for entry in sorted(os.listdir(base_dir)):
            full_p = os.path.abspath(os.path.join(base_dir, entry))
            if entry.lower().endswith(".gguf") and os.path.isfile(full_p) and full_p.lower() not in known_files:
                companions.append(full_p)

        print(f"\n=== DOPROVODNÉ GGUF SOUBORY (--auto): nalezeno {len(companions)} ===")
        base_summary = {
            "arch": base_arch,
            "gguf_version": base_ver,
            "tensor_map": base_tensors,
        }
        for cpath in companions:
            check_companion_compatibility(base_summary, cpath)


def main():
    args = sys.argv[1:]
    if not args or "-h" in args or "--help" in args:
        print_help()
        return

    auto_flag = "--auto" in args
    positional = [a for a in args if not a.startswith("-")]
    if not positional:
        print_help()
        return

    run_audit(positional[0], auto_companions=auto_flag)


if __name__ == "__main__":
    main()
