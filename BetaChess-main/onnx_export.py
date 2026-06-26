#!/usr/bin/env python

import os
import numpy as np
import torch

import encoding
from beta_chess import ChessNet, DEVICE, INPUT_CHANNELS, load_model_checkpoint, get_model_config


def export_chessnet_to_onnx(net, path="model_data/chessnet.onnx", opset_version=17):
    net.eval()
    dummy = torch.randn(1, INPUT_CHANNELS, 8, 8, device=DEVICE)
    torch.onnx.export(
        net,
        dummy,
        path,
        input_names=["input"],
        output_names=["policy", "value", "moves_left"],
        dynamic_axes={
            "input": {0: "batch"},
            "policy": {0: "batch"},
            "value": {0: "batch"},
            "moves_left": {0: "batch"},
        },
        opset_version=opset_version,
    )
    print(f"Exported ONNX model to {path}")
    return path


def validate_onnx_model(onnx_path, net, device=DEVICE):
    import onnxruntime as ort
    
    try:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        providers = ["CPUExecutionProvider"]
    
    session = ort.InferenceSession(onnx_path, providers=providers)
    
    test_batch = torch.randn(4, INPUT_CHANNELS, 8, 8, device=device)
    with torch.inference_mode():
        torch_policy, torch_value, torch_moves_left = net(test_batch)
    torch_policy = torch_policy.detach().cpu().numpy()
    torch_value_np = torch_value.detach().cpu().numpy()
    torch_moves_left_np = torch_moves_left.detach().cpu().numpy()
    
    onnx_inputs = {"input": test_batch.detach().cpu().numpy().astype(np.float32)}
    onnx_policy, onnx_value, onnx_moves_left = session.run(None, onnx_inputs)
    
    policy_max_diff = np.abs(torch_policy - onnx_policy).max()
    value_max_diff = np.abs(torch_value_np - onnx_value).max()
    moves_left_max_diff = np.abs(torch_moves_left_np - onnx_moves_left).max()
    
    print(f"Policy max diff: {policy_max_diff:.2e}")
    print(f"Value max diff: {value_max_diff:.2e}")
    print(f"Moves left max diff: {moves_left_max_diff:.2e}")
    
    if policy_max_diff < 1e-4 and value_max_diff < 1e-4 and moves_left_max_diff < 1e-4:
        print("ONNX validation PASSED")
        return session
    else:
        print("ONNX validation FAILED: outputs differ significantly")
        return None


def load_onnx_session(onnx_path):
    import onnxruntime as ort
    
    try:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        providers = ["CPUExecutionProvider"]
    
    return ort.InferenceSession(onnx_path, providers=providers)


def onnx_infer(session, batch_np):
    policy_np, value_np, moves_left_np = session.run(None, {"input": batch_np})
    return policy_np, value_np, moves_left_np


def maybe_quantize_onnx(onnx_path, quantized_path=None):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    
    if quantized_path is None:
        quantized_path = onnx_path.replace(".onnx", "_int8.onnx")
    
    quantize_dynamic(onnx_path, quantized_path, weight_type=QuantType.QInt8)
    print(f"Quantized ONNX model saved to {quantized_path}")
    return quantized_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="model_data/current_net_trained8_iter0.pth.tar")
    parser.add_argument("--output", default="model_data/chessnet.onnx")
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()
    
    net = ChessNet().to(DEVICE)
    if not load_model_checkpoint(net, args.checkpoint, strict=True):
        raise RuntimeError(f"Could not load {args.checkpoint}")
    net.eval()
    
    onnx_path = export_chessnet_to_onnx(net, args.output)
    session = validate_onnx_model(onnx_path, net)
    
    if args.quantize and session is not None:
        q_path = maybe_quantize_onnx(onnx_path)
        validate_onnx_model(q_path, net)
