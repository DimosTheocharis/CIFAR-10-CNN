"""
Tiny Conv2d playground: set the input and kernel by hand, see what nn.Conv2d
produces, and compare it with a manual (paper-style) computation.

Run:  python experiments/conv_playground.py
"""
import torch
import torch.nn as nn

torch.set_printoptions(precision=2, sci_mode=False)

# ---------------------------------------------------------------------------
# 1) Single channel, 4x4 input, 3x3 kernel, no padding  -> output 2x2
# ---------------------------------------------------------------------------
# Shape convention: (batch, channels, height, width)
x = torch.tensor([[[[1., 2., 0., 1.],
                    [0., 1., 3., 2.],
                    [2., 1., 0., 1.],
                    [1., 0., 2., 3.]]]])

kernel = torch.tensor([[[[ 1., 0., -1.],
                         [ 1., 0., -1.],
                         [ 1., 0., -1.]]]])   # shape (out_ch, in_ch, kH, kW)

conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3,
                 stride=1, padding=0, bias=True)

with torch.no_grad():               # put YOUR numbers into the layer
    conv.weight.copy_(kernel)
    conv.bias.fill_(0.0)            # change to e.g. 1.0 to see the bias effect

y = conv(x)
print("Example 1 - input:\n", x[0, 0])
print("kernel:\n", kernel[0, 0])
print("PyTorch output:\n", y[0, 0])


def manual_conv2d(x, w, b=0.0, stride=1, padding=0):
    """Plain-loop version of what you'd do on paper (cross-correlation:
    the kernel is NOT flipped, same as PyTorch)."""
    x = nn.functional.pad(x, (padding,) * 4)
    _, C_in, H, W = x.shape
    C_out, _, kH, kW = w.shape
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1
    out = torch.zeros(1, C_out, H_out, W_out)
    for o in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                patch = x[0, :, i*stride:i*stride+kH, j*stride:j*stride+kW]
                out[0, o, i, j] = (patch * w[o]).sum() + (b[o] if torch.is_tensor(b) else b)
    return out


print("Manual output:\n", manual_conv2d(x, kernel)[0, 0])

# Print the first output cell step by step, like on paper
patch = x[0, 0, 0:3, 0:3]
terms = [f"{p:g}*{k:g}" for p, k in zip(patch.flatten().tolist(),
                                        kernel[0, 0].flatten().tolist())]
print("y[0,0] =", " + ".join(terms), "=", (patch * kernel[0, 0]).sum().item())

# ---------------------------------------------------------------------------
# 2) Same thing with padding=1 (like in models/cnn.py) -> output stays 4x4
# ---------------------------------------------------------------------------
conv_p = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
with torch.no_grad():
    conv_p.weight.copy_(kernel)
print("\nExample 2 - padding=1, PyTorch:\n", conv_p(x)[0, 0])
print("Manual:\n", manual_conv2d(x, kernel, padding=1)[0, 0])

# ---------------------------------------------------------------------------
# 3) Multi-channel: 2 input channels, 1 output channel.
#    Each output value = sum over ALL input channels of (patch * kernel) + bias
# ---------------------------------------------------------------------------
x2 = torch.tensor([[[[1., 2., 3.],
                     [4., 5., 6.],
                     [7., 8., 9.]],
                    [[1., 0., 1.],
                     [0., 1., 0.],
                     [1., 0., 1.]]]])            # (1, 2, 3, 3)
w2 = torch.tensor([[[[1., 0.],
                     [0., 1.]],
                    [[0., 1.],
                     [1., 0.]]]])                # (1, 2, 2, 2)
conv2 = nn.Conv2d(2, 1, kernel_size=2, bias=True)
with torch.no_grad():
    conv2.weight.copy_(w2)
    conv2.bias.fill_(0.5)
print("\nExample 3 - 2 input channels, bias=0.5, PyTorch:\n", conv2(x2)[0, 0])
print("Manual:\n", manual_conv2d(x2, w2, b=torch.tensor([0.5]))[0, 0])

# Parameter count check (useful for verifying cnn.py on paper):
# params = out_ch * in_ch * kH * kW + out_ch(bias)
print("\nParams of Conv2d(3, 32, 3):", sum(p.numel() for p in nn.Conv2d(3, 32, 3).parameters()),
      "= 32*3*3*3 + 32 =", 32*3*3*3 + 32)
