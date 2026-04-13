import argparse
import json
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.experimental import attempt_load


def export_yolov5_onnx(
    weights_path: str,
    output_path: str,
    meta_output_path: str | None = None,
    img_size: int = 640,
    opset: int = 12,
    device: str = "cpu",
) -> str:
    dev = torch.device(device)

    model = attempt_load(weights_path, map_location=dev)
    model.eval()

    detect = None
    if hasattr(model, "model") and len(model.model) > 0:
        detect = model.model[-1]

    # Export raw head outputs (3 outputs) for maximum backend compatibility.
    # This avoids ONNX graph ops for grid/anchor decode.
    if detect is not None and hasattr(detect, "export"):
        detect.export = True

    if meta_output_path and detect is not None and hasattr(detect, "stride") and hasattr(detect, "anchor_grid"):
        meta = {
            "img_size": int(img_size),
            "stride": [float(x) for x in detect.stride.tolist()],
            # anchor_grid: (nl, 1, na, 1, 1, 2) in pixels
            "anchor_grid": detect.anchor_grid.detach().cpu().numpy().tolist(),
        }
        os.makedirs(os.path.dirname(meta_output_path) or ".", exist_ok=True)
        with open(meta_output_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    dummy = torch.zeros(1, 3, img_size, img_size, device=dev)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    torch.onnx.export(
        model,
        (dummy,),
        output_path,
        input_names=["images"],
        output_names=["p3", "p4", "p5"],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    return os.path.abspath(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="weights/yolov5_best.pt", help=".pt path")
    parser.add_argument("--output", type=str, default="weights/yolov5_best.onnx", help=".onnx output path")
    parser.add_argument(
        "--meta-output",
        type=str,
        default="weights/yolov5_best.meta.json",
        help="Optional JSON path to save stride/anchors for board-side postprocess",
    )
    parser.add_argument("--img-size", type=int, default=640, help="square image size")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = export_yolov5_onnx(
        args.weights,
        args.output,
        meta_output_path=args.meta_output,
        img_size=args.img_size,
        opset=args.opset,
        device=args.device,
    )
    size = os.path.getsize(out)
    print(f"Exported YOLOv5 ONNX: {out} ({size} bytes)")


if __name__ == "__main__":
    main()
