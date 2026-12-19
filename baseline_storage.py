"""Run upstream baselines in an isolated process. Only change data storage."""

import os, sys, inspect, textwrap, runpy, re, resource
from pathlib import Path
import numpy as np
import torch


class Packed:
    """Only one culling column is consumed per render. Keep the masks losslessly on host."""

    def __init__(self, shape, device="cuda", ids=None, bank=None):
        self.n, self.views = shape
        self.device = device
        self.ids = ids
        self.bank = {} if bank is None else bank

    def select(self, ids):
        return Packed((self.n, self.views), self.device, ids, self.bank)

    def __setitem__(self, key, x):
        rows, i = key
        assert (
            rows == slice(None)
            and self.ids is None
            and x.numel() == self.n
            and i not in self.bank
        )
        self.bank[i] = np.packbits(x.flatten().cpu().numpy())

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, i = key
            assert rows == slice(None)
            if i not in self.bank:
                return torch.zeros(
                    self.n if self.ids is None else len(self.ids),
                    device=self.device,
                    dtype=torch.bool,
                )
            x = torch.from_numpy(
                np.unpackbits(self.bank[i], count=self.n).view(np.bool_)
            ).to(self.device)
            return x if self.ids is None else x[self.ids]
        idx = (
            self.ids
            if self.ids is not None
            else torch.arange(self.n, device=self.device)
        )
        return self.select(idx[key])

    def repeat(self, k, l):
        assert l == 1 and self.ids is not None
        return self.select(self.ids.repeat(k))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        assert func is torch.cat and not kwargs
        vals = args[0]
        m = vals[0]
        assert all(v.bank is m.bank for v in vals)
        return m.select(
            torch.cat(
                [
                    v.ids if v.ids is not None else torch.arange(v.n, device=v.device)
                    for v in vals
                ]
            )
        )


def check():
    for n in [1, 7, 8, 33, 1003]:
        mask = Packed((n, 10), "cpu")
        t = torch.randint(2, (n, 10), dtype=torch.bool)
        for i in range(10):
            assert not mask[:, i].any()
            mask[:, i] = t[:, i]
        for j in range(3):
            sel = torch.arange(len(t)) % 2 == 0
            mask = torch.cat((mask, mask[sel].repeat(2, 1)))
            t = torch.cat((t, t[sel].repeat(2, 1)))
            keep = torch.arange(len(t)) % 3 != 0
            mask = mask[keep]
            t = t[keep]
            assert torch.equal(torch.stack([mask[:, i] for i in range(10)], 1), t)
    print("exact bool culling checks passed")


def install_model():
    import scene.gaussian_model as mod

    mod.Packed = Packed
    changed = []
    for name, method in inspect.getmembers(mod.GaussianModel, inspect.isfunction):
        src = textwrap.dedent(inspect.getsource(method))
        src, n = re.subn(
            r"self\._culling\s*=\s*torch.zeros\(\(self\._xyz.shape\[0\], (num_views|len\(views\))\), dtype=torch.bool, device='cuda'\)",
            r"self._culling=Packed((self._xyz.shape[0], \1))",
            src,
        )
        if n:
            ns = {}
            exec(compile(src, mod.__file__, "exec"), vars(mod), ns)
            setattr(mod.GaussianModel, name, ns[name])
            changed.append(name)
    assert {
        "init_culling",
        "culling_with_clone",
        "culling_with_interesction_sampling",
        "culling_with_interesction_preserving",
    } <= set(changed)
    print("lossless storage", changed, flush=True)


def install_rgb():
    from scene.cameras import Camera

    init = Camera.__init__

    def wrapped(self, *args, **kwargs):
        init(self, *args, **kwargs)
        p = self.__dict__.pop("original_image")
        b = (p * 255).round().byte()
        if not torch.equal(b.float() / 255, p):
            raise ValueError("not RGB8")
        self._pixels = b
        if hasattr(self, "alpha_mask") and self.alpha_mask is not None:
            assert torch.all(self.alpha_mask == 1)
            self.alpha_mask = None

    def get(self):
        buf = self.__dict__.get("_pixels")
        return buf.float() / 255 if buf is not None else self.__dict__["original_image"]

    def put(self, x):
        self.__dict__["original_image"] = x

    Camera.original_image = property(get, put)
    Camera.__init__ = wrapped


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
        sys.exit()
    method = sys.argv.pop(1)
    repo = Path(os.environ["GS_ROOT" if method == "gs" else "MINI_ROOT"])
    sys.path[:0] = [str(repo), str(repo / ".pydeps")]
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 65536), hard))
    import gaussian_renderer  # noqa: F401

    if method == "mini":
        install_model()
    install_rgb()
    runpy.run_path(
        str(repo / ("train.py" if method == "gs" else "msv2/train.py")),
        run_name="__main__",
    )
