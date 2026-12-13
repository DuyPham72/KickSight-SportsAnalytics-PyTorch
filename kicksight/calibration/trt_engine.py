"""TensorRT FP16 engines for PnLCalib's two HRNetV2-W48 networks (keypoints, lines), used by keypoint_calib.py --trt.

  python -m kicksight.calibration.trt_engine        -> weights/pnlcalib/SV_kp.engine, SV_lines.engine (batch 1-4, 3x540x960)
Engines are tied to this GPU and TensorRT version; rebuild after changing either.
"""
import sys
from pathlib import Path
import torch, tensorrt as trt

from kicksight.paths import HRNET, ROOT
ENGINES = {"kp": HRNET / "SV_kp.engine", "lines": HRNET / "SV_lines.engine"}
LOG = trt.Logger(trt.Logger.WARNING)


class TrtNet(torch.nn.Module):
    """Runs an engine on CUDA torch tensors: (B,3,540,960) float32 -> heatmaps float32. A Module so that
    keypoint_calib.detect_batch treats it like the PyTorch HRNet."""
    def __init__(self, path):
        super().__init__()
        self.engine = trt.Runtime(LOG).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.inp, self.out = (self.engine.get_tensor_name(i) for i in range(2))

    def forward(self, x):
        x = x.float().contiguous()
        assert self.ctx.set_input_shape(self.inp, tuple(x.shape)), f"engine does not take input {tuple(x.shape)}"
        y = torch.empty(tuple(self.ctx.get_tensor_shape(self.out)), dtype=torch.float32, device=x.device)
        self.ctx.set_tensor_address(self.inp, x.data_ptr()); self.ctx.set_tensor_address(self.out, y.data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return y


def to_onnx(model, path, max_batch=4):
    torch.onnx.export(model, torch.zeros(max_batch, 3, 540, 960, device="cuda"), str(path.with_suffix(".onnx")), input_names=["x"],
                      output_names=["y"], dynamic_axes={"x": {0: "b"}, "y": {0: "b"}}, opset_version=17, dynamo=False)


def build(path, max_batch=4):
    onnx = path.with_suffix(".onnx")
    b = trt.Builder(LOG); net = b.create_network(0); parser = trt.OnnxParser(net, LOG)
    assert parser.parse(onnx.read_bytes()), [parser.get_error(i) for i in range(parser.num_errors)]
    cfg = b.create_builder_config(); cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    prof = b.create_optimization_profile()
    prof.set_shape("x", (1, 3, 540, 960), (max_batch, 3, 540, 960), (max_batch, 3, 540, 960)); cfg.add_optimization_profile(prof)
    path.write_bytes(b.build_serialized_network(net, cfg)); onnx.unlink(); print("wrote", path)


if __name__ == "__main__":
    from kicksight.calibration import keypoint_calib as P
    kp, ln = P.load_models("cuda:0")
    with torch.no_grad():
        to_onnx(kp, ENGINES["kp"]); to_onnx(ln, ENGINES["lines"])
    del kp, ln; torch.cuda.empty_cache()                 # the builder needs the GPU memory
    build(ENGINES["kp"]); build(ENGINES["lines"])
