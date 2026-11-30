"""FusionKey: AI matting fused with a per-pixel screen model.

Pipeline (all on the GPU, one frame at a time):

1. RVM (Robust Video Matting) at full resolution gives a soft person alpha.
   From it we build a trimap: a solid core, a "near" region, and an edge band.
2. Screen model: the local colour of the green screen at every pixel, filled
   in from pixels the AI calls background (push-pull pyramid) and smoothed over
   time, so it remembers the screen behind you and tracks lighting drift.
3. In the edge band only, alpha comes from a colour-difference key measured
   against the LOCAL screen colour (hair strands, motion blur). The core is
   solid whatever colour you wear; everything outside "near" is removed.
4. Unmix: foreground = pixel - (1 - alpha) * local screen colour, then a
   band-only despill so clothing in the core keeps its colour.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class Params:
    downsample_ratio: float = 0.25  # RVM internal resolution (0.25 of 1080p)
    model_scale: int = 4            # trimap/screen-model work at 1/4 res
    core_px: int = 10               # erode RVM fg by this much for the solid core
    near_px: int = 48               # dilate RVM fg by this much for the outer limit (wisps live here)
    spill_px: int = 40              # despill fades out this far inside the outline
    soft_px: float = 3.0            # softness of the core/near limits
    pha_solid: float = 0.85         # RVM alpha above this counts as solid
    key_black: float = 0.08         # colour-key clip levels
    key_white: float = 0.80
    screen_ema: float = 0.15        # screen model update rate where visible
    despill: float = 1.0            # band-only despill strength
    triangulate: bool = False       # experimental: key against local foreground colour (motion blur)
    key_mode: str = "diff"          # "diff": G - max(R,B); "dir": along the screen's measured chroma (task 5)
    key_denoise: float = 0.5        # 0..1 temporal smoothing of the key on still pixels (halves edge flicker)
    pha_solid_on_screen: float = 1.0  # 1: confident RVM forces opaque everywhere; 0: not where screen is behind (task 3)
    despill_lum: float = 0.0        # brightness added back by the screen despill (1 = old look; 0 avoids a pale rim)
    linear: str = "off"             # "off" | "unmix" (matte in gamma, unmix in linear) | "all" (key + unmix in linear) (task 4)
    keep_objects: bool = False      # experimental: keep non-green objects in front of the screen (props)
    extent_close_px: int = 40       # closing radius (full-res px) so thin objects at the frame edge count as on-screen
    extent_decay: float = 0.0005    # per-frame fall of the screen-extent memory used by keep_objects (~30 s)
    motion_relax: float = 0.0       # experimental: relax the solid core where moving and RVM is unsure
    despill_mode: str = "screen"    # "screen" (screen-direction vs interior) or "limit" (G <= max(R,B))
    spill_margin: float = 0.01      # chroma excess over the interior tolerated before despill
    edge_lum: float = 0.0           # brightness restored after unmixing (1 = old look; it overshot into a pale rim)
    green_min: float = 0.04         # min (G - max(R,B)) for a pixel to count as screen

    def for_height(self, height: int) -> "Params":
        """The defaults are tuned for 1080p. Scale everything measured in pixels so
        4K gets the same look and RVM / the screen model work at the same internal
        size (so 4K costs about the same on the GPU, apart from full-res colour work)."""
        from dataclasses import replace
        f = height / 1080
        if abs(f - 1) < 1e-6:
            return self
        return replace(self,
                       downsample_ratio=self.downsample_ratio / f,
                       model_scale=max(1, round(self.model_scale * f)),
                       core_px=round(self.core_px * f), near_px=round(self.near_px * f),
                       spill_px=round(self.spill_px * f), soft_px=self.soft_px * f)


class RVM:
    """RVM MobileNetV3 through ONNX Runtime CUDA, with recurrent state."""

    def __init__(self, device: torch.device, model: str = "rvm_mobilenetv3_fp32.onnx"):
        import onnxruntime as ort

        ort.preload_dlls()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(MODEL_DIR / model), so,
            providers=[("CUDAExecutionProvider", {"device_id": device.index or 0}), "CPUExecutionProvider"],
        )
        self.device = device
        self.dev_id = device.index or 0
        self.key = None   # (H, W, ratio) the buffers below were sized for
        self.out: dict[str, torch.Tensor] = {}
        self.rec: list[torch.Tensor] | None = None

    def reset(self):
        self.rec = None

    def _alloc(self, H: int, W: int, ratio: float):
        """Learn output shapes with one CPU-bound run, then keep GPU buffers."""
        z = np.zeros((1, 1, 1, 1), np.float32)
        feed = dict(src=np.zeros((1, 3, H, W), np.float32), r1i=z, r2i=z, r3i=z, r4i=z,
                    downsample_ratio=np.array([ratio], np.float32))
        names = [o.name for o in self.sess.get_outputs()]
        outs = self.sess.run(None, feed)
        self.out = {n: torch.empty(o.shape, device=self.device) for n, o in zip(names, outs)}
        # recurrent state ping-pong buffers
        self.rec_bufs = [[torch.zeros(o.shape, device=self.device) for o in outs[2:]] for _ in range(2)]
        self.key = (H, W, ratio)
        self.rec = None

    def __call__(self, src: torch.Tensor, ratio: float) -> torch.Tensor:
        """src: 1x3xHxW float32 RGB 0..1 on GPU. Returns 1x1xHxW alpha (a view; copy if kept)."""
        H, W = src.shape[-2:]
        if self.key != (H, W, ratio):
            self._alloc(H, W, ratio)
        src = src.contiguous()
        b = self.sess.io_binding()
        b.bind_input("src", "cuda", self.dev_id, np.float32, list(src.shape), src.data_ptr())
        if self.rec is None:
            rin = [torch.zeros(1, 1, 1, 1, device=self.device)] * 4
            rout = self.rec_bufs[0]
        else:
            rin = self.rec
            rout = self.rec_bufs[1] if rin is self.rec_bufs[0] else self.rec_bufs[0]
        for i, r in enumerate(rin):
            b.bind_input(f"r{i + 1}i", "cuda", self.dev_id, np.float32, list(r.shape), r.data_ptr())
        b.bind_cpu_input("downsample_ratio", np.array([ratio], np.float32))
        for name in ("fgr", "pha"):
            t = self.out[name]
            b.bind_output(name, "cuda", self.dev_id, np.float32, list(t.shape), t.data_ptr())
        for i, t in enumerate(rout):
            b.bind_output(f"r{i + 1}o", "cuda", self.dev_id, np.float32, list(t.shape), t.data_ptr())
        torch.cuda.current_stream().synchronize()  # torch work producing src must be done
        self.sess.run_with_iobinding(b)
        self.rec = rout
        return self.out["pha"]


def _s2l(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _l2s(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-12) ** (1 / 2.4) - 0.055)


def _screen_extent(seen: torch.Tensor, close_px: int) -> torch.Tensor:
    """Where the screen is: pixels seen as screen, closed (fills thin objects and
    seams), plus every region enclosed by screen (a static mug or prop in front
    of it is never seen as screen, but it's surrounded by it). Regions touching
    the frame edge that aren't screen (walls, the person) stay out."""
    import cv2
    m = seen.float()
    if close_px > 0:
        m = _erode(_dilate(m, close_px), close_px)
    a = (m[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
    # flood the non-screen area from the border; anything not reached is enclosed
    nonscreen = (1 - a).copy()
    h, w = nonscreen.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = nonscreen
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(pad, mask, (0, 0), 2)
    enclosed = (pad[1:-1, 1:-1] == 1)
    a = np.maximum(a, enclosed.astype(np.uint8))
    return torch.from_numpy(a).to(seen.device).float()[None, None]


def _dilate(m: torch.Tensor, px: int) -> torch.Tensor:
    if px <= 0:
        return m
    k = 2 * px + 1
    return F.max_pool2d(m, k, stride=1, padding=px)


def _erode(m: torch.Tensor, px: int) -> torch.Tensor:
    return 1 - _dilate(1 - m, px)


def _blur(m: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return m
    r = max(1, int(3 * sigma))
    x = torch.arange(-r, r + 1, device=m.device, dtype=m.dtype)
    g = torch.exp(-(x * x) / (2 * sigma * sigma))
    g = g / g.sum()
    c = m.shape[1]
    m = F.conv2d(F.pad(m, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    m = F.conv2d(F.pad(m, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return m


def push_pull(color: torch.Tensor, weight: torch.Tensor, levels: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill holes (weight 0) in `color` from surrounding weighted pixels.

    Returns the filled colour and a confidence map (local data density)."""
    pyr = [(color * weight, weight)]
    for _ in range(levels):
        cw, w = pyr[-1]
        if min(cw.shape[-2:]) < 4:
            break
        pyr.append((F.avg_pool2d(cw, 2, ceil_mode=True), F.avg_pool2d(w, 2, ceil_mode=True)))
    cw, w = pyr[-1]
    est = cw / w.clamp_min(1e-6)
    for cw, w in reversed(pyr[:-1]):
        up = F.interpolate(est, size=cw.shape[-2:], mode="bilinear", align_corners=False)
        local = cw / w.clamp_min(1e-6)
        a = (w * 4).clamp(0, 1)  # trust local data where there is enough of it
        est = a * local + (1 - a) * up
    conf = (pyr[0][1] * 1.0)
    return est, conf


class FusionKeyer:
    def __init__(self, device: str = "cuda", params: Params | None = None):
        self.device = torch.device(device)
        self.p = params or Params()
        self.rvm = RVM(self.device)
        self.debug: dict[str, torch.Tensor] = {}
        self.reset()

    def reset(self):
        self.rvm.reset()
        self.screen: torch.Tensor | None = None  # 1x3xhxw at model scale
        self.presence = None
        self.backg = None
        self.prev_s = None
        self.extent = None
        self.prev_ck = None
        self.prev_img = None

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray | torch.Tensor):
        """bgr: HxWx3 uint8. Returns (premultiplied RGB 1x3xHxW float, alpha 1x1xHxW)."""
        p = self.p
        if isinstance(bgr, np.ndarray):
            bgr = torch.from_numpy(bgr).to(self.device, non_blocking=True)
        img = bgr.flip(-1).permute(2, 0, 1)[None].float() / 255.0  # 1x3xHxW RGB
        H, W = img.shape[-2:]

        # 1. AI alpha
        pha = self.rvm(img, p.downsample_ratio)

        # 2. Trimap at model scale
        s = p.model_scale
        h, w = H // s, W // s
        pha_s = F.interpolate(pha, size=(h, w), mode="area")
        fg = (pha_s > 0.5).float()
        core = _erode(fg, max(1, p.core_px // s))
        near = _dilate(fg, max(1, p.near_px // s))

        # 3. Screen model from confident, green-looking background pixels
        img_s = F.interpolate(img, size=(h, w), mode="area")
        r, g, b = img_s[:, 0:1], img_s[:, 1:2], img_s[:, 2:3]
        greenness = g - torch.maximum(r, b)
        bg_any = 1 - _dilate((pha_s > 0.02).float(), max(1, 6 // s))
        is_screen = (greenness > p.green_min).float()
        bg_w = bg_any * is_screen
        filled, conf = push_pull(img_s, bg_w)
        # Screen presence: what fraction of the nearby background is screen.
        # 1 in front of a green screen, 0 with no screen or over a bare wall,
        # filled in behind the person from the surroundings.
        pres, _ = push_pull(is_screen, bg_any)
        pres = _blur(pres, 3.0)
        # Whole-background model (wall or anything static), used to unmix
        # edges and motion blur where there's no screen behind them.
        backg, _ = push_pull(img_s, bg_any)
        # Screen extent memory (for keep_objects): where screen has been seen
        # directly. Rises at once, falls very slowly, so a prop or a person in
        # front of the screen doesn't erase it; a permanent wall stays 0.
        seen = _blur(is_screen * bg_any, 1.0)
        if self.screen is None:
            self.screen, self.presence, self.backg = filled, pres, backg
            self.extent = seen
        else:
            self.backg = self.backg + p.screen_ema * _blur(bg_any, 2.0).clamp(0, 1) * (backg - self.backg)
            k = p.screen_ema * _blur(conf, 2.0).clamp(0, 1)
            self.screen = self.screen + k * (filled - self.screen)
            kp = p.screen_ema * _blur(bg_any, 2.0).clamp(0, 1)
            self.presence = self.presence + kp * (pres - self.presence)
            self.extent = torch.maximum(seen, self.extent * (1 - p.extent_decay))
        S = F.interpolate(self.screen, size=(H, W), mode="bilinear", align_corners=False)
        Bg = F.interpolate(self.backg, size=(H, W), mode="bilinear", align_corners=False)
        P_s = ((self.presence - 0.3) / 0.5).clamp(0, 1)
        P = F.interpolate(P_s, size=(H, W), mode="bilinear", align_corners=False)

        # 4. Colour-difference key against the local screen colour (full res)
        kimg, kS = (_s2l(img), _s2l(S)) if p.linear == "all" else (img, S)
        if p.key_mode == "dir":
            # Along the screen's own chroma direction: uses R and B together, so
            # the key signal is larger than G - max(R,B) (and works for blue).
            s_dir = kS - kS.mean(1, keepdim=True)
            u = s_dir / s_dir.norm(dim=1, keepdim=True).clamp_min(1e-4)
            d_px = ((kimg - kimg.mean(1, keepdim=True)) * u).sum(1, keepdim=True)
            d_scr = (s_dir * u).sum(1, keepdim=True).clamp_min(0.03)
        else:
            R, G, B = kimg[:, 0:1], kimg[:, 1:2], kimg[:, 2:3]
            d_px = G - torch.maximum(R, B)
            d_scr = (kS[:, 1:2] - torch.maximum(kS[:, 0:1], kS[:, 2:3])).clamp_min(0.03 if p.linear != "all" else 0.01)
        ck = 1 - d_px / d_scr
        ck = ((ck - p.key_black) / (p.key_white - p.key_black)).clamp(0, 1)
        if p.key_denoise > 0:
            # Smooth the key over time on still pixels only (sensor noise), so
            # anything moving reacts at once.
            if self.prev_ck is not None and self.prev_img is not None:
                still = ((img - self.prev_img).abs().amax(1, keepdim=True) < 0.03).float()
                ck = ck + still * p.key_denoise * (self.prev_ck - ck)
            self.prev_ck, self.prev_img = ck, img
        # Triangulation against the local foreground colour: a motion-blurred
        # hand is a mix of skin and screen, and with a yellow-green screen the
        # mix keeps R >= G, so the difference key above calls it solid. Estimate
        # the person's own colour from the solid interior nearby and measure
        # where each pixel sits on the line foreground -> screen.
        if p.triangulate:
            fg_w = _erode(fg, max(1, p.core_px // s))
            fg_col, _ = push_pull(img_s, fg_w)
            Fl = F.interpolate(_blur(fg_col, 1.5), size=(H, W), mode="bilinear", align_corners=False)
            v = S - Fl
            vv = (v * v).sum(1, keepdim=True)
            t = ((img - Fl) * v).sum(1, keepdim=True) / vv.clamp_min(1e-4)
            tri = 1 - ((t - p.key_black) / (p.key_white - p.key_black)).clamp(0, 1)
            # only where foreground and screen colours are clearly different
            trust = ((vv.sqrt() - 0.08) / 0.08).clamp(0, 1)
            ck = torch.minimum(ck, tri * trust + ck * (1 - trust))
        # Where there's no screen behind the edge, trust the AI matte instead.
        # (keep_objects: "screen behind" means the screen's extent, which stays
        # 1 under a prop; presence drops there and would hand the prop to RVM.)
        ext = None
        if p.keep_objects:
            ext = _screen_extent(self.extent > 0.5, p.extent_close_px // s)
            ext = F.interpolate(_blur(ext, 1.5), size=(H, W), mode="bilinear", align_corners=False)
            Pk = torch.maximum(P, ext)
            ck = Pk * ck + (1 - Pk) * pha
        else:
            ck = P * ck + (1 - P) * pha

        # 5. Fuse: solid core and confident RVM pixels are 1, outside near is 0
        soft = p.soft_px / s
        # Motion blur: a fast hand is partly see-through, and RVM calls it
        # 50-90% person, so the eroded "solid core" would force it opaque and
        # keep the screen's green in it. Where the image is moving AND RVM is
        # unsure, let the colour key decide instead. Still or confidently-solid
        # areas (a teal shirt) keep the core.
        if self.prev_s is not None and p.motion_relax > 0:
            diff = (img_s - self.prev_s).abs().amax(1, keepdim=True)
            motion = _blur(_dilate(((diff - 0.03) / 0.05).clamp(0, 1), 2), 2.0).clamp(0, 1)
            unsure = 1 - ((pha_s - 0.92) / 0.06).clamp(0, 1)
            core = core * (1 - p.motion_relax * motion * unsure * P_s)
        self.prev_s = img_s
        core_soft = F.interpolate(_blur(core, soft), size=(H, W), mode="bilinear", align_corners=False)
        near_soft = F.interpolate(_blur(near, soft), size=(H, W), mode="bilinear", align_corners=False)
        pha_solid = ((pha - p.pha_solid) / (1 - p.pha_solid)).clamp(0, 1)
        if p.pha_solid_on_screen < 1:
            pha_solid = pha_solid * (1 - P * (1 - p.pha_solid_on_screen))
        # Outer limit: normally "near the person" (RVM only finds people). Where
        # there's clearly a green screen behind, the colour key is trustworthy on
        # its own, so let it keep props too (a clapperboard, a product held up).
        limit = near_soft
        if p.keep_objects:
            # Screen extent closed a little (fills thin gaps like tape seams) so
            # the colour key decides wherever screen has recently been seen.
            limit = torch.maximum(limit, ext)
        alpha = torch.minimum(torch.maximum(torch.maximum(ck, core_soft), pha_solid), limit)

        # 6. Unmix against the local screen (removes screen colour mixed into
        #    edge pixels), then a G <= max(R,B) limit despill for bounce spill
        #    that fades out with distance from the outline, so clothing deep
        #    inside the silhouette keeps its colour. Removed green comes back
        #    as neutral brightness so hair doesn't darken.
        # (without a screen, unmix against the general background model instead,
        # so motion-blurred hands over a wall don't carry the wall's colour)
        if p.linear in ("unmix", "all"):
            # Light mixes linearly at the sensor: unmix there, then return a
            # premultiplied gamma colour (what OBS's nonlinear-alpha path expects).
            Cl, Sl, Bl = _s2l(img), _s2l(S), _s2l(Bg)
            Fl = ((Cl - (1 - alpha) * Bl) * (1 - P) + (Cl - (1 - alpha) * Sl) * P) / alpha.clamp_min(1e-3)
            fgp = (_l2s(Fl) * alpha).clamp_min(0)
        else:
            fgp = ((img - (1 - alpha) * Bg) * (1 - P) + (img - (1 - alpha) * S) * P).clamp_min(0)
        # The screen estimate is often a little too bright right next to the
        # body (contact shadow), which over-subtracts and leaves a dark rim.
        # Keep at least the brightness a plain premultiply would give.
        lw = torch.tensor([0.2126, 0.7152, 0.0722], device=img.device).view(1, 3, 1, 1)
        lum_plain = (img * alpha * lw).sum(1, keepdim=True)
        lum_unmix = (fgp * lw).sum(1, keepdim=True)
        fgp = fgp + (lum_plain - lum_unmix).clamp_min(0) * p.edge_lum
        deep_mask = _erode(fg, max(1, p.spill_px // s))
        deep = _blur(deep_mask, max(1.0, p.spill_px / s / 2))
        spill_w = (1 - F.interpolate(deep, size=(H, W), mode="bilinear", align_corners=False)) * p.despill * P
        if p.despill_mode == "screen":
            fgp = self._despill_screen(fgp, alpha, S, deep_mask, spill_w, lw, H, W)
        else:
            fr, fgg, fb = fgp[:, 0:1], fgp[:, 1:2], fgp[:, 2:3]
            removed = spill_w * (fgg - torch.maximum(fr, fb)).clamp_min(0)
            fgp = torch.cat([fr, fgg - removed, fb], 1) + removed * 0.3
        fgp = torch.minimum(fgp, alpha)  # keep premultiplied values valid

        self.debug = dict(pha=pha, ck=ck, core=core_soft, near=near_soft, screen=S, presence=P)
        return fgp, alpha

    def _despill_screen(self, fgp, alpha, S, deep_mask, spill_w, lw, H, W):
        """Remove screen-coloured light along the screen's own chroma direction.

        A yellow-green screen lifts red *and* green, so a G <= max(R,B) limit
        misses it (hair turns olive). Here spill is measured as how far a
        pixel's chroma points toward the screen's chroma, and only the excess
        over the person's own colour just inside the silhouette is removed.
        Clothing that is green-ish all the way through (a teal shirt) matches
        its interior and is left alone; hair edges lit by the screen are not.
        Lost brightness comes back as neutral grey.
        """
        p = self.p
        s = p.model_scale
        Fc = fgp / alpha.clamp_min(1e-3)                      # straight colour
        c_dir = Fc - Fc.mean(1, keepdim=True)
        s_dir = S - S.mean(1, keepdim=True)
        s_hat = s_dir / s_dir.norm(dim=1, keepdim=True).clamp_min(1e-4)
        proj = (c_dir * s_hat).sum(1, keepdim=True)           # spill-direction chroma
        # Reference: the same measure from the solid interior nearby.
        proj_s = F.interpolate(proj, size=deep_mask.shape[-2:], mode="area")
        ref_s, _ = push_pull(proj_s, deep_mask)
        ref = F.interpolate(_blur(ref_s, 2.0), size=(H, W), mode="bilinear", align_corners=False)
        excess = (proj - ref - p.spill_margin).clamp_min(0) * spill_w
        Fn = Fc - excess * s_hat
        lum_lost = ((Fc - Fn) * lw).sum(1, keepdim=True)
        Fn = (Fn + lum_lost * p.despill_lum).clamp(0, 1)
        return Fn * alpha


def composite(fgp: torch.Tensor, alpha: torch.Tensor, bg: torch.Tensor) -> np.ndarray:
    out = fgp + (1 - alpha) * bg
    return (out[0].permute(1, 2, 0).flip(-1).clamp(0, 1) * 255).byte().cpu().numpy()
