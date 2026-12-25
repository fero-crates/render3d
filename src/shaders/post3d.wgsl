// HDR post-processing pipeline:
// 1. fs_bright_extract: 4-tap box downsample + selective soft-knee bright-pass bloom extraction
// 2. fs_blur: 9-tap separable Gaussian blur (horizontal & vertical passes)
// 3. fs_tonemap: view-space depth SSAO contact/crevice darkening + bloom composite + exposure +
//                ACES filmic tonemapping + optional sRGB encode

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
    let step = post.texel_dir.xy;
    let c0 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>(-step.x, -step.y)).rgb;
    let c1 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>( step.x, -step.y)).rgb;
    let c2 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>(-step.x,  step.y)).rgb;
    let c3 = textureSample(src_tex, lin_sampler, in.uv + vec2<f32>( step.x,  step.y)).rgb;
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

    return vec4<f32>(mapped, 1.0);
}
