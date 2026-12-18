import torch

from diffcontrol.model import DiffControl, UNet1D


def test_controlnet_is_identity_at_init():
    torch.manual_seed(0)
    base = UNet1D(dim_a=2, dim_obs=3).eval()
    dc = DiffControl(base).eval()
    x, o, p = torch.randn(4, 2, 24), torch.randn(4, 3), torch.randn(4, 2, 24)
    tau = torch.randint(0, 50, (4,))
    out_base, out_dc = base(x, o, tau), dc(x, o, p, tau)
    assert out_base.shape == x.shape
    assert torch.allclose(out_base, out_dc)


def test_only_controlnet_is_trainable():
    dc = DiffControl(UNet1D(dim_a=1, dim_obs=1))
    assert all(not p.requires_grad for p in dc.base.parameters())
    assert len(dc.trainable_parameters()) > 0
