import torch

def stable_softmax(x):
    """
    Manually implement numerically stable softmax.
    Works on any shape, applies softmax over the last dimension.
    """

    # 1. Subtract max for numerical stability
    x_max = x.max(dim=-1, keepdim=True).values     # shape (..., 1)
    x_stable = x - x_max

    # 2. Exponentiate
    exp_x = torch.exp(x_stable)

    # 3. Normalize
    softmax = exp_x / exp_x.sum(dim=-1, keepdim=True)

    return softmax


if __name__ == "__main__":
    # device: MPS for Apple Silicon or CPU fallback
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    x = torch.tensor([[1.0, 2.0, 3.0]], device=device)
    out = stable_softmax(x)

    print("Input:", x)
    print("Softmax Output:", out)
    print("Sum:", out.sum())   # should be 1.0
