import argparse
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.LPRNet import CHARS, LPRNet


def export_lprnet_onnx(weights_path: str, output_path: str, opset: int = 12) -> str:
    model = LPRNet(lpr_max_len=8, phase=False, class_num=len(CHARS), dropout_rate=0.0).eval()
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)

    dummy = torch.randn(1, 3, 24, 94)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Use legacy exporter for maximum compatibility across environments.
    torch.onnx.export(
        model,
        (dummy,),
        output_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    return os.path.abspath(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="weights/lprnet_best.pth", help=".pth path")
    parser.add_argument("--output", type=str, default="weights/lprnet_best.onnx", help=".onnx output path")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = export_lprnet_onnx(args.weights, args.output, opset=args.opset)
    size = os.path.getsize(out)
    print(f"Exported LPRNet ONNX: {out} ({size} bytes)")


if __name__ == "__main__":
    main()
