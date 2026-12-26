// HDR post-processing pipeline:
// 1. fs_bright_extract: 4-tap box downsample + selective soft-knee bright-pass bloom extraction
// 2. fs_blur: 9-tap separable Gaussian blur (horizontal & vertical passes)
// 3. fs_tonemap: view-space depth SSAO contact/crevice darkening + bloom composite + exposure +
//                ACES filmic tonemapping + optional sRGB/luma encode
// 4. fs_fxaa: NVIDIA FXAA 3.11 quality fullscreen anti-aliasing in perceptual sRGB space

struct PostUniform {
    texel_dir: vec4<f32>,   // xy = texel step or blur dir, z = bloom_threshold, w = bloom_intensity
    tone_params: vec4<f32>, // x = exposure, y = encode_srgb, z = bloom_knee (extract) / saturation (tonemap), w = ao_strength
    ao_params: vec4<f32>,   // xy = viewport_dims (w, h), z = ao_world_radius, w = outline_strength
    inv_proj: mat4x4<f32>,  // inverse projection matrix for view-space SSAO & cel outlines
};

@group(0) @binding(0) var<uniform> post: PostUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var aux_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;
@group(0) @binding(4) var depth_tex: texture_2d<f32>;

struct PostOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> PostOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: PostOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@fragment
fn fs_bright_extract(in: PostOut) -> @location(0) vec4<f32> {
    // 4-tap box downsample from full-res HDR to quarter-res bloom buffer.
    let px_step = post.texel_dir.xy;
    let c0 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>(-px_step.x, -px_step.y)).rgb;
    let c1 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>( px_step.x, -px_step.y)).rgb;
    let c2 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>(-px_step.x,  px_step.y)).rgb;
    let c3 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>( px_step.x,  px_step.y)).rgb;
    let hdr = max((c0 + c1 + c2 + c3) * 0.25, vec3<f32>(0.0));

    let threshold = max(post.texel_dir.z, 0.01);
    let knee = max(post.tone_params.z, 0.05);
    let luma = max(hdr.r, max(hdr.g, hdr.b));

    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 1e-5);
    let contrib = max(luma - threshold, soft_contrib) / max(luma, 1e-5);

    return vec4<f32>(hdr * max(contrib, 0.0), 1.0);
}

@fragment
fn fs_blur(in: PostOut) -> @location(0) vec4<f32> {
    let dir = post.texel_dir.xy;

    // 9-tap separable Gaussian kernel (sigma ~ 2.2)
    var acc = textureSample(src_tex, lin_sampler, in.uv).rgb * 0.22702703;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv + dir * 1.0).rgb * 0.19459459;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv - dir * 1.0).rgb * 0.19459459;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv + dir * 2.0).rgb * 0.12162162;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv - dir * 2.0).rgb * 0.12162162;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv + dir * 3.0).rgb * 0.05405405;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv - dir * 3.0).rgb * 0.05405405;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv + dir * 4.0).rgb * 0.01621622;
    acc = acc + textureSample(src_tex, lin_sampler, in.uv - dir * 4.0).rgb * 0.01621622;

    return vec4<f32>(acc, 1.0);
}

fn load_depth(px: i32, py: i32, dims: vec2<i32>) -> f32 {
    let cx = clamp(px, 0, dims.x - 1);
    let cy = clamp(py, 0, dims.y - 1);
    return textureLoad(depth_tex, vec2<i32>(cx, cy), 0).x;
}

fn reconstruct_view_pos(px: i32, py: i32, d: f32, dims_f: vec2<f32>) -> vec3<f32> {
    let ndc_x = ((f32(px) + 0.5) / dims_f.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(py) + 0.5) / dims_f.y) * 2.0;
    let clip = vec4<f32>(ndc_x, ndc_y, d, 1.0);
    let view = post.inv_proj * clip;
    let inv_w = 1.0 / max(abs(view.w), 1e-6);
    let sign_w = select(-1.0, 1.0, view.w >= 0.0);
    return view.xyz * (inv_w * sign_w);
}

fn compute_ssao(uv: vec2<f32>) -> f32 {
    let strength = post.tone_params.w;
    if strength <= 0.001 {
        return 1.0;
    }

    let dims_f = max(post.ao_params.xy, vec2<f32>(1.0, 1.0));
    let dims_i = vec2<i32>(i32(dims_f.x), i32(dims_f.y));
    let px = clamp(i32(uv.x * dims_f.x), 0, dims_i.x - 1);
    let py = clamp(i32(uv.y * dims_f.y), 0, dims_i.y - 1);

    let d_c = load_depth(px, py, dims_i);
    if d_c >= 0.9999 {
        return 1.0;
    }

    let p_c = reconstruct_view_pos(px, py, d_c, dims_f);

    // Edge-preserving view-space normal reconstruction using closest-depth finite differences.
    // On flat tilted terrain planes, this eliminates false self-occlusion completely.
    let d_l = load_depth(px - 1, py, dims_i);
    let d_r = load_depth(px + 1, py, dims_i);
    let d_u = load_depth(px, py - 1, dims_i);
    let d_d = load_depth(px, py + 1, dims_i);

    let p_l = reconstruct_view_pos(max(px - 1, 0), py, d_l, dims_f);
    let p_r = reconstruct_view_pos(min(px + 1, dims_i.x - 1), py, d_r, dims_f);
    let p_u = reconstruct_view_pos(px, max(py - 1, 0), d_u, dims_f);
    let p_d = reconstruct_view_pos(px, min(py + 1, dims_i.y - 1), d_d, dims_f);

    let dx = select(p_c - p_l, p_r - p_c, abs(p_r.z - p_c.z) < abs(p_c.z - p_l.z));
    let dy = select(p_c - p_u, p_d - p_c, abs(p_d.z - p_c.z) < abs(p_c.z - p_u.z));
    let n_raw = cross(dx, -dy);
    let n_len2 = dot(n_raw, n_raw);
    if n_len2 <= 1e-12 {
        return 1.0;
    }
    var n_view = n_raw * inverseSqrt(n_len2);
    if n_view.z < 0.0 {
        n_view = -n_view;
    }

    // 8-direction x 3-step HBAO (max horizon elevation per compass ray).
    // Taking the max weighted horizon along each ray prevents near/far taps from diluting
    // grounded contact seams, producing deep ~0.45..0.55 AO at building/turret/rock bases
    // while keeping flat open terrain cleanly at 1.0 with zero stipple or shimmer.
    let res_scale = clamp(dims_f.y / 540.0, 0.75, 2.5);
    let r1 = 3.2 * res_scale;
    let r2 = 8.5 * res_scale;
    let r3 = 16.5 * res_scale;
    let max_world_r = max(post.ao_params.z, 0.5);
    let max_world_r2 = max_world_r * max_world_r;
    let falloff_r = max_world_r * 0.65;
    let inv_falloff2 = 1.0 / max(falloff_r * falloff_r, 0.01);

    var dirs = array<vec2<f32>, 8>(
        vec2<f32>( 0.9238795,  0.3826834),
        vec2<f32>( 0.3826834,  0.9238795),
        vec2<f32>(-0.3826834,  0.9238795),
        vec2<f32>(-0.9238795,  0.3826834),
        vec2<f32>(-0.9238795, -0.3826834),
        vec2<f32>(-0.3826834, -0.9238795),
        vec2<f32>( 0.3826834, -0.9238795),
        vec2<f32>( 0.9238795, -0.3826834),
    );

    var occ_sum = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let dir = dirs[i];
        var ray_occ = 0.0;

        // Step 1: razor-sharp contact seam (pipes, pebbles, turret feet, grass tufts)
        let ox1 = dir.x * r1;
        let oy1 = dir.y * r1;
        let sx1 = clamp(px + i32(ox1 + select(-0.5, 0.5, ox1 >= 0.0)), 0, dims_i.x - 1);
        let sy1 = clamp(py + i32(oy1 + select(-0.5, 0.5, oy1 >= 0.0)), 0, dims_i.y - 1);
        let sd1 = load_depth(sx1, sy1, dims_i);
        if sd1 < 0.9999 {
            let sp1 = reconstruct_view_pos(sx1, sy1, sd1, dims_f);
            let v1 = sp1 - p_c;
            let dist2 = dot(v1, v1);
            if dist2 > 0.000025 && dist2 < max_world_r2 {
                let h = dot(n_view, v1 * inverseSqrt(dist2));
                let cut = clamp(1.0 - dist2 / max_world_r2, 0.0, 1.0);
                let atten = cut / (1.0 + dist2 * inv_falloff2);
                ray_occ = max(ray_occ, max(h - 0.07, 0.0) * atten);
            }
        }

        // Step 2: grounded wall/building base skirt
        let ox2 = dir.x * r2;
        let oy2 = dir.y * r2;
        let sx2 = clamp(px + i32(ox2 + select(-0.5, 0.5, ox2 >= 0.0)), 0, dims_i.x - 1);
        let sy2 = clamp(py + i32(oy2 + select(-0.5, 0.5, oy2 >= 0.0)), 0, dims_i.y - 1);
        let sd2 = load_depth(sx2, sy2, dims_i);
        if sd2 < 0.9999 {
            let sp2 = reconstruct_view_pos(sx2, sy2, sd2, dims_f);
            let v2 = sp2 - p_c;
            let dist2 = dot(v2, v2);
            if dist2 > 0.000025 && dist2 < max_world_r2 * 1.8 {
                let h = dot(n_view, v2 * inverseSqrt(dist2));
                let cut = clamp(1.0 - dist2 / (max_world_r2 * 1.8), 0.0, 1.0);
                let atten = cut / (1.0 + dist2 * inv_falloff2 * 0.65);
                ray_occ = max(ray_occ, max(h - 0.09, 0.0) * atten * 0.95);
            }
        }

        // Step 3: soft concave corner / courtyard ambient cavity
        let ox3 = dir.x * r3;
        let oy3 = dir.y * r3;
        let sx3 = clamp(px + i32(ox3 + select(-0.5, 0.5, ox3 >= 0.0)), 0, dims_i.x - 1);
        let sy3 = clamp(py + i32(oy3 + select(-0.5, 0.5, oy3 >= 0.0)), 0, dims_i.y - 1);
        let sd3 = load_depth(sx3, sy3, dims_i);
        if sd3 < 0.9999 {
            let sp3 = reconstruct_view_pos(sx3, sy3, sd3, dims_f);
            let v3 = sp3 - p_c;
            let dist2 = dot(v3, v3);
            if dist2 > 0.000025 && dist2 < max_world_r2 * 2.6 {
                let h = dot(n_view, v3 * inverseSqrt(dist2));
                let cut = clamp(1.0 - dist2 / (max_world_r2 * 2.6), 0.0, 1.0);
                let atten = cut / (1.0 + dist2 * inv_falloff2 * 0.45);
                ray_occ = max(ray_occ, max(h - 0.11, 0.0) * atten * 0.78);
            }
        }

        occ_sum = occ_sum + ray_occ;
    }

    let avg_occ = clamp((occ_sum * 0.125) * 2.55 * strength, 0.0, 0.58);
    return 1.0 - avg_occ;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let clamped = clamp(c, 0.0, 1.0);
    if clamped <= 0.0031308 {
        return clamped * 12.92;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let clamped = clamp(c, 0.0, 1.0);
    if clamped <= 0.04045 {
        return clamped / 12.92;
    }
    return pow((clamped + 0.055) / 1.055, 2.4);
}

fn compute_cel_outline(uv: vec2<f32>) -> f32 {
    let strength = post.ao_params.w;
    if strength <= 0.001 {
        return 0.0;
    }

    let dims_f = max(post.ao_params.xy, vec2<f32>(1.0, 1.0));
    let dims_i = vec2<i32>(i32(dims_f.x), i32(dims_f.y));
    let px = clamp(i32(uv.x * dims_f.x), 0, dims_i.x - 1);
    let py = clamp(i32(uv.y * dims_f.y), 0, dims_i.y - 1);

    let d_c = load_depth(px, py, dims_i);
    if d_c >= 0.9999 {
        return 0.0;
    }
    let p_c = reconstruct_view_pos(px, py, d_c, dims_f);

    // Second-order depth Laplacian detects true 3D silhouette steps (buildings, colonists, rocks,
    // alien trees, monsters) while staying 0.0 on smooth tilted terrain planes!
    let d_l = load_depth(px - 1, py, dims_i);
    let d_r = load_depth(px + 1, py, dims_i);
    let d_u = load_depth(px, py - 1, dims_i);
    let d_d = load_depth(px, py + 1, dims_i);

    let z_c = -p_c.z;
    let z_l = -reconstruct_view_pos(max(px - 1, 0), py, d_l, dims_f).z;
    let z_r = -reconstruct_view_pos(min(px + 1, dims_i.x - 1), py, d_r, dims_f).z;
    let z_u = -reconstruct_view_pos(px, max(py - 1, 0), d_u, dims_f).z;
    let z_d = -reconstruct_view_pos(px, min(py + 1, dims_i.y - 1), d_d, dims_f).z;

    // Linear plane prediction residual along X and Y: zero on flat tilted ground, spikes on silhouettes!
    let lap_x = abs((z_l + z_r) * 0.5 - z_c);
    let lap_y = abs((z_u + z_d) * 0.5 - z_c);
    let max_lap = max(lap_x, lap_y);

    // Scale threshold with camera distance so ink thickness stays clean across zoom levels.
    let z_thresh = max(z_c * 0.0055, 0.045);
    let depth_edge = smoothstep(z_thresh, z_thresh * 2.4, max_lap);

    // Also add subtle hard-surface crease edge between steep facets (only where surface bends sharply).
    let p_l = reconstruct_view_pos(max(px - 1, 0), py, d_l, dims_f);
    let p_r = reconstruct_view_pos(min(px + 1, dims_i.x - 1), py, d_r, dims_f);
    let p_u = reconstruct_view_pos(px, max(py - 1, 0), d_u, dims_f);
    let p_d = reconstruct_view_pos(px, min(py + 1, dims_i.y - 1), d_d, dims_f);

    let n_ul = normalize(cross(p_c - p_l, p_u - p_c) + vec3<f32>(0.0, 0.0, 1e-6));
    let n_dr = normalize(cross(p_r - p_c, p_c - p_d) + vec3<f32>(0.0, 0.0, 1e-6));
    let n_diff = clamp(1.0 - abs(dot(n_ul, n_dr)), 0.0, 1.0);
    let crease_edge = smoothstep(0.32, 0.68, n_diff) * 0.42;

    return clamp(max(depth_edge, crease_edge) * strength, 0.0, 0.85);
}

@fragment
fn fs_tonemap(in: PostOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(src_tex, lin_sampler, in.uv).rgb;
    let bloom = textureSample(aux_tex, lin_sampler, in.uv).rgb;

    // Grounded contact/crevice SSAO (preserves bright HDR emissives like cyan nodes & muzzle fire).
    let ao = compute_ssao(in.uv);
    let peak = max(hdr.r, max(hdr.g, hdr.b));
    let emissive_keep = clamp((peak - 1.35) / 1.65, 0.0, 1.0);
    let final_ao = mix(ao, 1.0, emissive_keep);

    let combined = max(hdr * final_ao + bloom * post.texel_dir.w, vec3<f32>(0.0)) * post.tone_params.x;
    var mapped = aces_filmic(combined);

    // Optional post-tonemap vibrancy / saturation lift for stylized palettes.
    let sat = post.tone_params.z;
    if abs(sat - 1.0) > 0.001 {
        let luma = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
        mapped = clamp(mix(vec3<f32>(luma), mapped, sat), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Optional crisp cel-ink silhouette contour (preserves glowing HDR emissive cores).
    let edge = compute_cel_outline(in.uv) * (1.0 - emissive_keep * 0.85);
    if edge > 0.001 {
        let ink = vec3<f32>(0.032, 0.044, 0.092);
        mapped = mix(mapped, ink, edge);
    }

    if post.tone_params.y > 0.5 {
        mapped = vec3<f32>(
            linear_to_srgb_channel(mapped.r),
            linear_to_srgb_channel(mapped.g),
            linear_to_srgb_channel(mapped.b),
        );
    }

    // When tone_params.y > 1.5, output goes to the intermediate Rgba8Unorm LDR buffer for FXAA:
    // store perceptual sRGB luma in alpha so FXAA 3.11 runs with zero extra luma dot products.
    let out_alpha = select(
        1.0,
        dot(mapped, vec3<f32>(0.299, 0.587, 0.114)),
        post.tone_params.y > 1.5,
    );
    return vec4<f32>(mapped, out_alpha);
}

fn fxaa_finalize(srgb: vec3<f32>) -> vec4<f32> {
    if post.tone_params.y < 0.5 {
        return vec4<f32>(
            srgb_to_linear_channel(srgb.r),
            srgb_to_linear_channel(srgb.g),
            srgb_to_linear_channel(srgb.b),
            1.0,
        );
    }
    return vec4<f32>(srgb, 1.0);
}

@fragment
fn fs_fxaa(in: PostOut) -> @location(0) vec4<f32> {
    let rcp = post.texel_dir.xy;
    let uv = in.uv;

    let center = textureSampleLevel(src_tex, lin_sampler, uv, 0.0);
    let luma_m = center.a;
    let luma_n = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(0.0, -rcp.y), 0.0).a;
    let luma_s = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(0.0,  rcp.y), 0.0).a;
    let luma_w = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-rcp.x, 0.0), 0.0).a;
    let luma_e = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( rcp.x, 0.0), 0.0).a;

    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let luma_range = luma_max - luma_min;

    // Early-out on low-contrast areas so crisp flat surfaces & interior details stay razor-sharp.
    if luma_range < max(0.0312, luma_max * 0.125) {
        return fxaa_finalize(center.rgb);
    }

    let luma_nw = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-rcp.x, -rcp.y), 0.0).a;
    let luma_ne = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( rcp.x, -rcp.y), 0.0).a;
    let luma_sw = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>(-rcp.x,  rcp.y), 0.0).a;
    let luma_se = textureSampleLevel(src_tex, lin_sampler, uv + vec2<f32>( rcp.x,  rcp.y), 0.0).a;

    let luma_ns = luma_n + luma_s;
    let luma_we = luma_w + luma_e;
    let luma_left_corners = luma_nw + luma_sw;
    let luma_right_corners = luma_ne + luma_se;
    let luma_top_corners = luma_nw + luma_ne;
    let luma_bottom_corners = luma_sw + luma_se;

    let edge_h = abs(-2.0 * luma_w + luma_left_corners)
        + abs(-2.0 * luma_m + luma_ns) * 2.0
        + abs(-2.0 * luma_e + luma_right_corners);
    let edge_v = abs(-2.0 * luma_n + luma_top_corners)
        + abs(-2.0 * luma_m + luma_we) * 2.0
        + abs(-2.0 * luma_s + luma_bottom_corners);
    let is_horiz = edge_h >= edge_v;

    let luma_1 = select(luma_w, luma_n, is_horiz);
    let luma_2 = select(luma_e, luma_s, is_horiz);
    let grad_1 = abs(luma_1 - luma_m);
    let grad_2 = abs(luma_2 - luma_m);
    let is_1_steepest = grad_1 >= grad_2;
    let grad_scaled = 0.25 * max(grad_1, grad_2);

    var step_len = select(rcp.x, rcp.y, is_horiz);
    var luma_local_avg = 0.0;
    if is_1_steepest {
        step_len = -step_len;
        luma_local_avg = 0.5 * (luma_1 + luma_m);
    } else {
        luma_local_avg = 0.5 * (luma_2 + luma_m);
    }

    var cur_uv = uv;
    if is_horiz {
        cur_uv.y = cur_uv.y + step_len * 0.5;
    } else {
        cur_uv.x = cur_uv.x + step_len * 0.5;
    }

    let edge_step = select(vec2<f32>(0.0, rcp.y), vec2<f32>(rcp.x, 0.0), is_horiz);
    var uv_1 = cur_uv - edge_step;
    var uv_2 = cur_uv + edge_step;
    var luma_end_1 = textureSampleLevel(src_tex, lin_sampler, uv_1, 0.0).a - luma_local_avg;
    var luma_end_2 = textureSampleLevel(src_tex, lin_sampler, uv_2, 0.0).a - luma_local_avg;
    var reached_1 = abs(luma_end_1) >= grad_scaled;
    var reached_2 = abs(luma_end_2) >= grad_scaled;

    var steps = array<f32, 8>(1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
    for (var i = 0; i < 8; i = i + 1) {
        if reached_1 && reached_2 {
            break;
        }
        let mult = steps[i];
        if !reached_1 {
            uv_1 = uv_1 - edge_step * mult;
            luma_end_1 = textureSampleLevel(src_tex, lin_sampler, uv_1, 0.0).a - luma_local_avg;
            reached_1 = abs(luma_end_1) >= grad_scaled;
        }
        if !reached_2 {
            uv_2 = uv_2 + edge_step * mult;
            luma_end_2 = textureSampleLevel(src_tex, lin_sampler, uv_2, 0.0).a - luma_local_avg;
            reached_2 = abs(luma_end_2) >= grad_scaled;
        }
    }

    let dist_1 = select(uv.y - uv_1.y, uv.x - uv_1.x, is_horiz);
    let dist_2 = select(uv_2.y - uv.y, uv_2.x - uv.x, is_horiz);
    let is_dir_1 = dist_1 < dist_2;
    let dist_final = min(dist_1, dist_2);
    let edge_span = max(dist_1 + dist_2, 1e-6);

    let is_luma_smaller = luma_m < luma_local_avg;
    let end_luma = select(luma_end_2, luma_end_1, is_dir_1);
    let correct_var = (end_luma < 0.0) != is_luma_smaller;
    let edge_offset = select(0.0, 0.5 - dist_final / edge_span, correct_var);

    // Sub-pixel aliasing removal (tames fine 1px specular / thin conduit / grass sparkle).
    let luma_avg = (2.0 * (luma_ns + luma_we) + luma_left_corners + luma_right_corners) / 12.0;
    let subpix_1 = clamp(abs(luma_avg - luma_m) / max(luma_range, 1e-5), 0.0, 1.0);
    let subpix_2 = (-2.0 * subpix_1 + 3.0) * subpix_1 * subpix_1;
    let subpix_offset = subpix_2 * subpix_2 * 0.75;

    let final_offset = max(edge_offset, subpix_offset);
    var final_uv = uv;
    if is_horiz {
        final_uv.y = final_uv.y + final_offset * step_len;
    } else {
        final_uv.x = final_uv.x + final_offset * step_len;
    }

    let aa_srgb = textureSampleLevel(src_tex, lin_sampler, final_uv, 0.0).rgb;
    return fxaa_finalize(aa_srgb);
}
