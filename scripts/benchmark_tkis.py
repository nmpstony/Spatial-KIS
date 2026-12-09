"""Run prompt-only TKIS retrieval on the spatial-kis keyframe corpus."""
import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
ART = REPO / "artifacts/current"
OUT = REPO / "artifacts/tkis_benchmark"
RESULT_LIMIT = 120
sys.path.insert(0, str(REPO / "src"))
from spatial_kis.local_index import LocalMemmapIndex


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def queries():
    tasks = []
    for path in sorted((ROOT / "dres_dataset").glob("*/tasks/*/metadata.json")):
        row = json.loads(path.read_text(encoding="utf8"))
        if row["task_group"].lower() == "tkis":
            hints = [re.sub(r"^\s*\[[^\]]+\]\s*", "", s).strip() for s in row["text_descriptions"][:3]]
            tasks.append((row, hints))
    return tasks


def translations(tasks):
    from spatial_kis.expander import LocalExpander
    path = OUT / "translations.json"
    cache = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    missing = sorted({h for _, hints in tasks for h in hints} - cache.keys())
    if missing:
        service = LocalExpander()
        for h in missing:
            cache[h] = service.translate(h)
            dump(path, cache)
    return cache


def model_setup(name):
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    if name == "openclip":
        import open_clip
        weights = next((Path.home()/".cache/huggingface/hub").glob("models--laion--CLIP-ViT-B-16-laion2B-s34B-b88K/snapshots/*/open_clip_model.safetensors"))
        model = open_clip.create_model("ViT-B-16", pretrained=str(weights)).cuda().eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-16")
        return model, lambda s: model.encode_text(tokenizer([s]).cuda()), None
    cache = ROOT / ".hf-cache"
    if name == "siglip2":
        path = next((cache / "hub").glob("models--google--siglip2-base-patch16-224/snapshots/*"))
    elif name == "siglip2_so400m":
        path = cache / "siglip2-so400m-patch14-224"
    else:
        path = cache / "xclip-base-patch16"
    if name == "siglip2_so400m":
        model = AutoModel.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
    else:
        model = AutoModel.from_pretrained(path).cuda().eval().half()
    tokenizer = AutoTokenizer.from_pretrained(path)
    limit = model.config.text_config.max_position_embeddings
    def encode(s):
        tokens = tokenizer([s], truncation=True, max_length=limit, padding="max_length", return_tensors="pt")
        return model.get_text_features(**tokens.to("cuda"))
    return model, encode, AutoImageProcessor.from_pretrained(path, use_fast=False)


def build_index(name, index, model, processor, dim, embeddings_only=False):
    if name == "openclip":
        return
    dest = OUT / (name + ".fp16")
    progress = OUT / (name + "_progress.json")
    shape = (index.count, dim)
    start = json.loads(progress.read_text()) if progress.exists() else 0
    if embeddings_only and (
        start != index.count or not dest.is_file() or dest.stat().st_size != index.count * dim * 2
    ):
        raise RuntimeError(f"{name}: complete embeddings are required for --score-only")
    matrix = np.memmap(dest, dtype="float16", mode="r+" if dest.exists() else "w+", shape=shape)
    if start == index.count:
        index._mmaps[0] = matrix
        index.dim = dim
        return
    batch = 8 if name == "xclip" else 48
    # Ordered keyframes for each clip stay inside one video.
    neighbors = {}
    if name == "xclip":
        for stem, ids in index.by_video.items():
            if stem == index.records[ids[0]]["video_stem"]:
                for j, i in enumerate(ids):
                    neighbors[i] = (ids, j)
    def read(i):
        record = index.records[i]
        try:
            with Image.open(ART / record["image_path"]) as im:
                return im.convert("RGB")
        except OSError:
            import cv2
            video = cv2.VideoCapture(str(ROOT / "videos" / record["video_id"]))
            try:
                video.set(cv2.CAP_PROP_POS_FRAMES, record["frame_id"])
                ok, frame = video.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode {record['keyframe_id']}")
                return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            finally:
                video.release()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for a in range(start, index.count, batch):
            stop = min(index.count, a + batch)
            ids = list(range(a,stop))
            if name == "xclip":
                ids = [seq[min(max(j+k,0),len(seq)-1)] for i in ids for seq,j in [neighbors[i]] for k in range(-3,5)]
            unique = list(dict.fromkeys(ids))
            images = list(pool.map(read, unique))
            pixels = processor(images=images, return_tensors="pt").pixel_values.cuda().half()
            if name == "xclip":
                positions = {i:j for j,i in enumerate(unique)}
                pixels = pixels.reshape(-1, *pixels.shape[-3:])
                pixels = pixels[[positions[i] for i in ids]].reshape(stop-a,8,*pixels.shape[1:])
                feats = model.get_video_features(pixel_values=pixels)
            else:
                feats = model.get_image_features(pixel_values=pixels)
            matrix[a:stop] = torch.nn.functional.normalize(feats.float()).cpu().numpy()
            if (a-start)//batch % 100 == 99 or stop==index.count:
                matrix.flush()
                dump(progress,stop)
                print(name,stop,index.count,flush=True)
    index._mmaps[0] = matrix
    index.dim = dim


@torch.inference_mode()
def main(name, score_only=False, original_prompts=False, two_stages_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    tasks = queries()
    prompt_map = (
        {hint: hint for _, hints in tasks for hint in hints}
        if original_prompts
        else translations(tasks)
    )
    run_name = f"{name}_vi" if original_prompts else name
    results_path = OUT / f"{run_name}_results.json"
    metrics_path = OUT / f"{run_name}_metrics.csv"
    details = []
    if two_stages_only:
        with metrics_path.open(newline="") as source:
            headings = csv.DictReader(source).fieldnames
        if f"Hit@{RESULT_LIMIT}" not in (headings or []):
            raise ValueError("The saved results must use the current result limit.")
        details = [
            item for item in json.loads(results_path.read_text(encoding="utf8"))
            if item["mode"] != "ordered_p1_p2"
        ]
        expected = {
            (row["task_id"], mode)
            for row, hints in tasks
            for mode in [*(f"P{i+1}" for i in range(len(hints))), "joined", "ordered"]
        }
        if len(details) != len(expected) or {(d["task"], d["mode"]) for d in details} != expected:
            raise ValueError("Saved results do not cover the current tasks and prompt modes.")
    model,encode,processor = model_setup(name)
    index = LocalMemmapIndex(ART)
    vectors = {}
    def vector(text):
        if text not in vectors:
            with torch.autocast("cuda",dtype=torch.float16):
                vectors[text] = torch.nn.functional.normalize(encode(text).float()).cpu().tolist()
        return vectors[text]
    dim = len(vector(next(iter(prompt_map.values())))[0])
    build_index(name, index, model, processor, dim, embeddings_only=score_only)
    for row, raw in tasks:
        hints = [prompt_map[h] for h in raw]
        modes = {"ordered_p1_p2": hints[:2]} if len(hints) >= 2 else {}
        if not two_stages_only:
            modes.update({f"P{i+1}": [h] for i, h in enumerate(hints)})
            modes.update(joined=[" ".join(hints)], ordered=hints)
        for mode,texts in modes.items():
            conditions = [((0,),vector(t),1.0,i+1) for i,t in enumerate(texts)]
            results = index.search_conditions(
                conditions, top_k=300, result_limit=RESULT_LIMIT, diversify=True
            )["results"]
            rank = next((i for i,x in enumerate(results,1) if x["video_id"] == row["target_video_id"] and row["target_start_ms"] <= x["timestamp_ms"] <= row["target_end_ms"]),0)
            details.append(dict(task=row["task_id"],mode=mode,rank=rank,results=[(x["video_id"],x["timestamp_ms"]) for x in results]))
        if not two_stages_only:
            dump(results_path, details)
        print(run_name,row["task_id"],len(details),flush=True)
    if two_stages_only:
        dump(results_path, details)
    temporary_metrics = metrics_path.with_suffix(".tmp")
    with temporary_metrics.open("w", newline="") as f:
        w=csv.writer(f)
        cutoffs = (1, 5, 20, RESULT_LIMIT)
        w.writerow(["mode", "queries", *(f"Hit@{k}" for k in cutoffs), "MRR@20"])
        for mode in ("P1", "P2", "P3", "joined", "ordered_p1_p2", "ordered"):
            ranks=[d["rank"] for d in details if d["mode"]==mode]
            if not ranks:
                continue
            n=len(ranks)
            hits = [sum(0 < rank <= cutoff for rank in ranks) / n for cutoff in cutoffs]
            mrr_at_20 = sum(1 / rank for rank in ranks if 0 < rank <= 20) / n
            w.writerow([mode, n, *hits, mrr_at_20])
    temporary_metrics.replace(metrics_path)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model", choices=["openclip", "siglip2", "siglip2_so400m", "xclip"])
    p.add_argument("--score-only", action="store_true", help="Require an already completed embedding index")
    p.add_argument("--original-prompts", action="store_true", help="Score the original Vietnamese prompts")
    p.add_argument("--two-stages-only", action="store_true", help="Add or refresh only the ordered prompt 1 and 2 results")
    args = p.parse_args()
    main(
        args.model,
        score_only=args.score_only or args.two_stages_only,
        original_prompts=args.original_prompts,
        two_stages_only=args.two_stages_only,
    )
