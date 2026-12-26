"""PC-only: export the site's original vision models to a fixed RGB input contract."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integrations.open_screening.vocabulary import INDOOR_DISTRACTORS, SCENE_PROMPTS

SIZES = dict(bdd=640, world=640, pose=640, scene=224, segment=512, sr=128)


def freeze_attention(model):
    """Bake each head's fixed vocabulary into 1x1 filters, avoiding 5D RKNN MatMul."""
    from types import MethodType

    def fixed_attention(block, x, guide):
        features = block.ec(x) if block.ec is not None else x
        logits = [
            nn.functional.conv2d(chunk, kernel)
            for chunk, kernel in zip(features.chunk(block.nh, 1), block.fixed_weights)
        ]

        def reduce_channels(value):
            channels = value.shape[1]
            while channels > 1:
                n = channels // 2
                pairs = torch.maximum(value[:, :n], value[:, n : 2 * n])
                value = torch.cat([pairs, value[:, 2 * n :]], 1) if channels % 2 else pairs
                channels = (channels + 1) // 2
            return value

        maxima = torch.cat([reduce_channels(v) for v in logits], 1)
        gates = torch.sigmoid(maxima / (block.hc**0.5) + block.bias[None, :, None, None]) * block.scale
        return torch.cat(
            [
                part * gate
                for part, gate in zip(block.proj_conv(x).chunk(block.nh, 1), gates.chunk(block.nh, 1))
            ],
            1,
        )

    for block in model.modules():
        if type(block).__name__ == "MaxSigmoidAttnBlock":
            weights = block.gl(model.txt_feats).view(-1, block.nh, block.hc)
            block.register_buffer("fixed_weights", weights.transpose(0, 1).contiguous()[..., None, None])
            block.forward = MethodType(fixed_attention, block)


def build(name, source):
    if name in ("bdd", "world", "pose"):
        from ultralytics import YOLO, YOLOWorld

        if name == "world":
            model = YOLOWorld(str(source / "yolov8s-worldv2.pt")).model
            vocab = json.loads((ROOT / "config/world-vocabulary.json").read_text())
            features = torch.load(source / "world-text-features.pt", map_location="cpu", weights_only=True)[
                "embeddings"
            ]
            if features.shape[1] != len(vocab["names"]):
                raise ValueError("World vocabulary size mismatch")
            model.txt_feats = features.float()
            model.model[-1].nc = len(vocab["names"])
            model.names = dict(enumerate(vocab["names"]))
        else:
            path = "yolo11l-visdrone.pt" if name == "bdd" else "yolo11n-pose.pt"
            model = YOLO(str(source / path)).model
        model = model.float().eval().fuse()
        if name == "world":
            freeze_attention(model)
        head = model.model[-1]
        head.export, head.format, head.dynamic = True, "onnx", False
        return model, {"labels": list(model.names.values())}
    if name == "scene":
        import clip

        model, _ = clip.load(str(source / "ViT-B-16.pt"), device="cpu", jit=False)
        model = model.eval().float()
        pairs = [(tag, prompt) for tag, choices in SCENE_PROMPTS.items() for prompt in choices]
        pairs.extend(("indoor", prompt) for prompt in INDOOR_DISTRACTORS)
        text = model.encode_text(clip.tokenize(["a photo of " + p for _, p in pairs]))
        text = nn.functional.normalize(text, dim=-1)

        return model.visual, {
            "labels": [tag for tag, _ in pairs],
            "scale": model.logit_scale.exp().item(),
            "prompts": text.tolist(),
        }
    if name == "segment":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        path = source / "segformer-road-b0"
        cfg = SegformerConfig.from_pretrained(path, local_files_only=True)
        net = SegformerForSemanticSegmentation(cfg)
        net.load_state_dict(torch.load(path / "pytorch_model.bin", weights_only=True, map_location="cpu"))

        class Segment(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net

            def forward(self, rgb):
                return self.net(rgb).logits

        return Segment(), {"labels": [cfg.id2label[i] for i in range(cfg.num_labels)]}
    if name == "sr":
        from basicsr.archs.rrdbnet_arch import RRDBNet

        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        ckpt = torch.load(source / "RealESRGAN_x4plus.pth", map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["params_ema"] if "params_ema" in ckpt else ckpt["params"])
        return net, {"scale": 4}
    raise ValueError(name)


@torch.no_grad()
def export(name, source, out):
    size = SIZES[name]
    net, spec = build(name, source)
    net.eval()
    dummy = torch.zeros(1, 3, size, size)
    y = net(dummy)
    print("Exporting", name, y.shape, flush=True)
    torch.onnx.export(
        net,
        dummy,
        str(out / (name + ".onnx")),
        input_names=["rgb"],
        output_names=["result"],
        opset_version=17,
        do_constant_folding=True,
    )
    spec.update(size=size, output_shape=list(y.shape))
    (out / (name + ".json")).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    parser.add_argument("--only", nargs="+", choices=list(SIZES), default=list(SIZES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    for name in args.only:
        export(name, args.source.resolve(), args.out)
