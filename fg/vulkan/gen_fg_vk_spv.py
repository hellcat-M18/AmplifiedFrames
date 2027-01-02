#!/usr/bin/env python3
"""Generate Vulkan SPIR-V shaders from engine/core/native_fg_shaders.h (zero logic duplication).

Usage:
  python gen_fg_vk_spv.py <native_fg_shaders.h> <out_spv_dir> <dxc_exe>

Descriptor layout shared by all 27 kernels (set 0 = buffers + immutable samplers, set 1 = texture views):
  set 0:
    binding 0: STORAGE_BUFFER (gConst, t0)
    binding 1: STORAGE_BUFFER (gSrcA,  t1)
    binding 2: STORAGE_BUFFER (gSrcB,  t2)
    binding 3: STORAGE_BUFFER (gDst,   u0)
    binding 4: SAMPLER (gSampLin, s0, immutable linear clamp)
    binding 5: SAMPLER (gSampPt,  s1, immutable point clamp)
  set 1:
    binding 0..9  : SAMPLED_IMAGE (t10..t19)
    binding 10..17: STORAGE_IMAGE (u10..u17)
  push_constant: 64 bytes (uint4 c0, c1, c2, c3)
"""
from pathlib import Path
import re
import subprocess
import sys

# Exact Vulkan image format qualifier per (shader_name, u_register_index)
UAV_FMT = {
    ("kIngestLumaPyrHLSL", 10): "r16f",
    ("kIngestLumaPyrHLSL", 11): "r16f",
    ("kIngestLumaPyrHLSL", 12): "r16f",
    ("kIngestLumaPyrHLSL", 13): "r16f",
    ("kIngestLumaPyrHLSL", 14): "r16f",
    ("kIngestLumaPyr2xHLSL", 10): "r16f",
    ("kIngestLumaPyr2xHLSL", 11): "r16f",
    ("kIngestLumaPyr2xHLSL", 12): "r16f",
    ("kIngestLumaPyr2xHLSL", 13): "r16f",
    ("kIngestLumaPyr2xHLSL", 14): "r16f",
    ("kIngestFromPlanarHLSL", 10): "r16f",
    ("kIngestFromPlanarHLSL", 11): "r16f",
    ("kIngestFromPlanarHLSL", 12): "r16f",
    ("kIngestFromPlanarHLSL", 13): "r16f",
    ("kIngestFromPlanarHLSL", 14): "r16f",
    ("kAlphaC3I8HLSL", 10): "rgba8i",
    ("kTinitHLSL", 10): "rg32f",
    ("kGammaCOutHLSL", 10): "rg32f",
    ("kGammaOutHLSL", 10): "rg32f",
    ("kGammaOutHLSL", 11): "rgba16f",
    ("kGammaOut16HLSL", 10): "rg32f",
    ("kGammaOut16HLSL", 11): "rgba16f",
    ("kRefineBody1OutTailHLSL", 10): "rgba16f",
    ("kRefineBody1OutTailHLSL", 11): "r16f",
    ("kNativeCompositeHLSL", 10): "rgba8",
    ("kNativeCompositeHLSL", 11): "rgba8",
    ("kPrepareDp0HLSL", 10): "rg32f",
    ("kPrepareDp0HLSL", 11): "rg32f",
    ("kPrepareDp0HLSL", 12): "rg32f",
    ("kPrepareDp0HLSL", 13): "rg32f",
    ("kTemporalGateHLSL", 10): "rg32f",
}

# more kernels from the same text: name -> (shader, define)
VARIANTS = {"NativeCompositeOnce": ("kNativeCompositeHLSL", "SR_ONCE")}

VK_COMMON_HEADER = """\
struct CB_t { uint4 c0; uint4 c1; uint4 c2; uint4 c3; };
[[vk::push_constant]] CB_t _cb;
#define c0 _cb.c0
#define c1 _cb.c1
#define c2 _cb.c2
#define c3 _cb.c3

[[vk::binding(0, 0)]] ByteAddressBuffer gConst;
[[vk::binding(1, 0)]] ByteAddressBuffer gSrcA;
[[vk::binding(2, 0)]] ByteAddressBuffer gSrcB;
[[vk::binding(3, 0)]] RWByteAddressBuffer gDst;

[[vk::binding(4, 0)]] SamplerState gSampLin;
[[vk::binding(5, 0)]] SamplerState gSampPt;

int4 quantI8(float4 v, float invQ) {
  return int4(round(clamp(v * invQ, -127.0f, 127.0f)));
}
uint packI8(int4 q) {
  return (uint(q.x & 255)) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (uint(q.w & 255) << 24);
}
uint quantPackI8(float4 v, float invQ) {
  return packI8(quantI8(v, invQ));
}
"""


def convert_body(name: str, body: str) -> str:
    # Convert Texture* : register(tN) -> [[vk::binding(N-10, 1)]] Texture*
    def rep_t(m):
        decl, reg = m.group(1), int(m.group(2))
        return f"[[vk::binding({reg - 10}, 1)]] {decl};"

    def rep_u(m):
        decl, reg = m.group(1), int(m.group(2))
        fmt = UAV_FMT[(name, reg)]
        return f'[[vk::binding({10 + (reg - 10)}, 1)]] [[vk::image_format("{fmt}")]] {decl};'

    body = re.sub(r'((?:Texture\w+)<[^>]+>\s+\w+)\s*:\s*register\(t(\d+)\)\s*;', rep_t, body)
    body = re.sub(r'((?:RWTexture\w+)<[^>]+>\s+\w+)\s*:\s*register\(u(\d+)\)\s*;', rep_u, body)
    return body


def short_name(kname: str) -> str:
    s = kname
    if s.startswith("k"):
        s = s[1:]
    if s.endswith("HLSL"):
        s = s[:-4]
    return s


def main():
    if len(sys.argv) < 4:
        print("usage: gen_fg_vk_spv.py <native_fg_shaders.h> <out_spv_dir> <dxc_exe>", file=sys.stderr)
        sys.exit(2)
    hdr, out_dir, dxc = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out_dir.mkdir(parents=True, exist_ok=True)
    hlsl_dir = out_dir / "_hlsl"
    hlsl_dir.mkdir(parents=True, exist_ok=True)
    txt = hdr.read_text(encoding="utf-8")
    shaders = list(re.finditer(r'static const char\* (k\w+HLSL)\s*=\s*R"\((.*?)\)";', txt, re.S))
    assert len(shaders) == 27, f"expected 27 shaders, got {len(shaders)}"

    bodies = {m.group(1): m.group(2) for m in shaders}
    jobs = [(short_name(k), k, "") for k in bodies] + [(n, k, f"#define {d}\n") for n, (k, d) in VARIANTS.items()]
    for sname, kname, define in jobs:
        src = define + VK_COMMON_HEADER + "\n" + convert_body(kname, bodies[kname]) + "\n"
        hf = hlsl_dir / f"{sname}.hlsl"
        sf = out_dir / f"{sname}.spv"
        hf.write_text(src, encoding="utf-8")
        cmd = [
            dxc, "-spirv", "-T", "cs_6_6", "-E", "main", "-O3",
            "-enable-16bit-types", "-fspv-target-env=vulkan1.3",
            str(hf), "-Fo", str(sf),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL {sname}:\n{r.stdout}\n{r.stderr}", file=sys.stderr)
            sys.exit(1)
        if r.stderr.strip():
            print(f"WARN {sname}: {r.stderr.strip()}")
    print(f"OK: compiled {len(jobs)} SPIR-V shaders -> {out_dir}")


if __name__ == "__main__":
    main()
