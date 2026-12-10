"""Export the EasyOCR Kannada recogniser (Apache-2.0) to ONNX for phones.

python pipeline/export_easyocr_onnx.py EASYOCR_MODEL_DIR OUT.onnx
Writes OUT.onnx (fp32, ~15 MB) and OUT_int8.onnx (~4 MB).
Input: grey image [1,1,64,W] scaled to 0..1, then (x-0.5)/0.5 as EasyOCR does.
Output: [1, T, 168] class scores; CTC-decode with easyocr's Kannada charset.
fp32 output matched PyTorch to 5e-5 on test inputs; int8 is NOT scored yet.
"""
import sys, torch, easyocr

class MeanLast(torch.nn.Module):
    # Same maths as AdaptiveAvgPool2d((None, 1)) but exportable to ONNX
    def forward(self, x):
        return x.mean(dim=3, keepdim=True)

class Wrap(torch.nn.Module):
    def __init__(self, n):
        super().__init__(); self.n = n
    def forward(self, img):
        return self.n(img, None)

def main(model_dir, out):
    r = easyocr.Reader(["kn", "en"], gpu=False, detector=False, model_storage_directory=model_dir,
                       download_enabled=False, verbose=False, quantize=False)
    net = getattr(r.recognizer, "module", r.recognizer).float().eval()
    net.AdaptiveAvgPool = MeanLast()
    torch.onnx.export(Wrap(net), (torch.rand(1, 1, 64, 256),), out, input_names=["img"],
                      output_names=["logits"], dynamic_axes={"img": {0: "b", 3: "w"}},
                      opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(out, out.replace(".onnx", "_int8.onnx"), weight_type=QuantType.QInt8)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
