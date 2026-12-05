"""Vision-language observation surface on real pretrained CLIP (independently pretrained).

Extends the architecture-surfaces vision/multimodal legs from constructed weights to a
real pretrained checkpoint. Measurable questions on controlled inputs:
  1. modality structure: text vs image embedding geometry on matched/unmatched pairs
  2. controlled-input sensitivity: solid-color images vs text color words — does the
     vision tower's observation surface align color language with color pixels?
  3. modality gap: mean cosine between modalities vs within

Inputs are synthesized as exact tensors (solid colors, stripes) — no dataset dependency;
the checkpoint is independently pretrained (openai/clip-vit-base-patch32).
"""

import json
import os
from pathlib import Path

import torch


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()


def solid(color, size=224):
    img = torch.zeros(3, size, size)
    for c in range(3):
        img[c] = color[c]
    return img


def stripes(color_a, color_b, size=224, period=16):
    img = torch.zeros(3, size, size)
    for x in range(size):
        c = color_a if (x // period) % 2 == 0 else color_b
        for ch in range(3):
            img[ch, :, x] = c[ch]
    return img


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1))


def main():
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

    colors = {
        "red": solid([1.0, 0.0, 0.0]), "green": solid([0.0, 1.0, 0.0]),
        "blue": solid([0.0, 0.0, 1.0]), "black": solid([0.0, 0.0, 0.0]),
        "white": solid([1.0, 1.0, 1.0]),
        "red-blue stripes": stripes([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    }
    imgs = torch.stack([(img - mean) / std for img in colors.values()])

    words = ["a photo of something red", "a photo of something green", "a photo of something blue",
             "a black image", "a white image", "red and blue stripes",
             "a dog", "a photo of a cat"]
    text_ids = tok(words, return_tensors="pt", padding=True)

    with torch.no_grad():
        img_feat = model.get_image_features(pixel_values=imgs)
        txt_feat = model.get_text_features(**text_ids)
        if hasattr(img_feat, "pooler_output"):
            img_feat = img_feat.pooler_output
        if hasattr(txt_feat, "pooler_output"):
            txt_feat = txt_feat.pooler_output
    img_feat = torch.nn.functional.normalize(img_feat, dim=-1)
    txt_feat = torch.nn.functional.normalize(txt_feat, dim=-1)

    # color alignment matrix: image rows x text cols
    matrix = {}
    for i, cname in enumerate(colors):
        row = {}
        for j, w in enumerate(words):
            row[w] = round(cos(img_feat[i], txt_feat[j]), 4)
        matrix[cname] = row

    # controlled hypothesis: color word alignment — does "red" image max-align with red text?
    alignment_test = {}
    pairs = [("red", 0), ("green", 1), ("blue", 2), ("black", 3), ("white", 4), ("red-blue stripes", 5)]
    correct = 0
    for cname, expect_idx in pairs:
        sims = [cos(img_feat[list(colors).index(cname)], txt_feat[j]) for j in range(len(words))]
        best = max(range(len(words)), key=lambda j: sims[j])
        alignment_test[cname] = {"expected_text": words[expect_idx], "best_text": words[best],
                                 "match": best == expect_idx,
                                 "margin_over_runner_up": round(sorted(sims, reverse=True)[0] - sorted(sims, reverse=True)[1], 4)}
        correct += int(best == expect_idx)

    # modality gap: within-image similarity vs cross-modality
    within_img = [cos(img_feat[i], img_feat[j]) for i in range(len(imgs)) for j in range(i + 1, len(imgs))]
    cross = [cos(img_feat[i], txt_feat[j]) for i in range(len(imgs)) for j in range(len(words))]
    gap = {"mean_within_image": sum(within_img) / len(within_img),
           "mean_cross_modality": sum(cross) / len(cross)}

    out = {"checkpoint": "openai/clip-vit-base-patch32 (independently pretrained)",
           "alignment": alignment_test, "correct_color_alignments": f"{correct}/{len(pairs)}",
           "modality_gap": gap, "matrix": matrix,
           "semantics": "controlled synthetic inputs, real pretrained weights, exact cosine measurements"}
    with open(WORK / "panopticon-20261125" / "vlm-surface-clip.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"correct": out["correct_color_alignments"],
                      "gap": gap,
                      "alignment": {k: v["match"] for k, v in alignment_test.items()}}, indent=2))


if __name__ == "__main__":
    main()
