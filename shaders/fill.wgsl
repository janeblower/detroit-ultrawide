// Blurred, dimmed copy of a pillarboxed video frame, drawn over the side bars.
//
// `mode` says how the swapchain stores colour, so dimming happens in linear light:
//   0 - linear (sRGB formats, decoded by the hardware, or scRGB FP16)
//   1 - sRGB-encoded UNORM (8 or 10 bit SDR)
//   2 - PQ / HDR10

struct Params {
    uv_scale: vec2<f32>,
    texel: vec2<f32>,
    lod: f32,
    dim: f32,
    mode: u32,
    pad: u32,
}

var<immediate> params: Params;

@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var frame_sampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return VertexOut(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let low = c * 12.92;
    let high = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, c <= vec3<f32>(0.0031308));
}

fn pq_to_linear(e: vec3<f32>) -> vec3<f32> {
    let p = pow(max(e, vec3<f32>(0.0)), vec3<f32>(1.0 / PQ_M2));
    return pow(max(p - PQ_C1, vec3<f32>(0.0)) / (PQ_C2 - PQ_C3 * p), vec3<f32>(1.0 / PQ_M1));
}

fn linear_to_pq(y: vec3<f32>) -> vec3<f32> {
    let p = pow(max(y, vec3<f32>(0.0)), vec3<f32>(PQ_M1));
    return pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), vec3<f32>(PQ_M2));
}

fn decode(c: vec3<f32>) -> vec3<f32> {
    switch params.mode {
        case 1u: { return srgb_to_linear(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0))); }
        case 2u: { return pq_to_linear(c); }
        default: { return c; }
    }
}

fn encode(c: vec3<f32>) -> vec3<f32> {
    switch params.mode {
        case 1u: { return linear_to_srgb(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0))); }
        case 2u: { return linear_to_pq(c); }
        default: { return c; }
    }
}

// Cubic B-spline filtering from four bilinear taps: smooth when a small mip is magnified a lot,
// where plain bilinear shows the texel grid.
fn sample_bspline(uv: vec2<f32>, level: i32) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(frame, level));
    let p = uv * size - 0.5;
    let i = floor(p);
    let f = p - i;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let h0 = (i - 0.5 + w1 / g0) / size;
    let h1 = (i + 1.5 + w3 / g1) / size;
    let lod = f32(level);
    let a = textureSampleLevel(frame, frame_sampler, vec2<f32>(h0.x, h0.y), lod).rgb;
    let b = textureSampleLevel(frame, frame_sampler, vec2<f32>(h1.x, h0.y), lod).rgb;
    let c = textureSampleLevel(frame, frame_sampler, vec2<f32>(h0.x, h1.y), lod).rgb;
    let d = textureSampleLevel(frame, frame_sampler, vec2<f32>(h1.x, h1.y), lod).rgb;
    return g0.y * (g0.x * a + g1.x * b) + g1.y * (g0.x * c + g1.x * d);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
    let uv = (in.uv - 0.5) * params.uv_scale + 0.5;
    let level = i32(params.lod);
    var sum = vec3<f32>(0.0);
    var weights = 0.0;
    for (var y = -3; y <= 3; y++) {
        for (var x = -3; x <= 3; x++) {
            let offset = vec2<f32>(f32(x), f32(y));
            let w = exp(-dot(offset, offset) / 8.0);
            sum += decode(sample_bspline(uv + offset * params.texel, level)) * w;
            weights += w;
        }
    }
    return vec4<f32>(encode(sum / weights * params.dim), 1.0);
}
