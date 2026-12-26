// AAA top-down / 3/4 Cook-Torrance GGX PBR shader:
// - 4096x4096 directional shadows with 16-tap rotated Poisson PCF + slope-scaled normal bias
// - Alpha-cutout & double-sided foliage support in both the main PBR pass and shadow pass
// - Crisp Gram-Schmidt tangent-space normal mapping & glTF ORM (R=AO, G=roughness, B=metallic)
// - High-contrast warm sunlight + cool shadow-side hemisphere fill + dramatic night spotlights
// - Hardware instancing, skeletal skinning (up to 64 bones), HDR emissive, and atmospheric fog

const PI: f32 = 3.14159265359;

struct GpuLight {
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_inner: vec4<f32>,
    params: vec4<f32>,
};

struct FrameUniform {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,         // xyz = eye, w = 1.0 / shadow_map_size
    sun_dir_intensity: vec4<f32>,  // xyz = unit dir toward sun, w = sun intensity
    sun_color_bias: vec4<f32>,     // xyz = sun linear RGB, w = shadow depth bias
    sky_ambient_nbias: vec4<f32>,  // xyz = sky ambient RGB, w = shadow normal bias
    ground_ambient_fog: vec4<f32>, // xyz = ground ambient RGB, w = fog density
    fog_color_height: vec4<f32>,   // xyz = fog linear RGB, w = fog height falloff
    light_counts: vec4<u32>,       // x = active light count (0..=32)
    toon_params: vec4<f32>,        // x = toon_strength, y = rim_strength, z = studio_ibl_strength, w = unused
    lights: array<GpuLight, 32>,
};

struct MaterialUniform {
    base_color: vec4<f32>,
    emissive_metallic: vec4<f32>,  // xyz = emissive RGB, w = metallic
    roughness_nscale: vec4<f32>,   // x = roughness, y = normal_scale, z = alpha_cutoff, w = unused
};

struct SkinnedUniform {
    model: mat4x4<f32>,
    tint: vec4<f32>,
    emissive: vec4<f32>,
    bones: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> mat: MaterialUniform;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var mr_tex: texture_2d<f32>;
@group(1) @binding(4) var mat_sampler: sampler;

@group(2) @binding(0) var<uniform> skin: SkinnedUniform;

struct StaticVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) model_c0: vec4<f32>,
    @location(6) model_c1: vec4<f32>,
    @location(7) model_c2: vec4<f32>,
    @location(8) model_c3: vec4<f32>,
    @location(9) inst_color: vec4<f32>,
    @location(10) inst_emissive: vec4<f32>,
};

struct SkinnedVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) joints_packed: vec2<u32>,
    @location(6) weights: vec4<f32>,
};

struct ShadowAlphaOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) inst_emissive: vec4<f32>,
};

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if len2 > 1e-10 {
        return v * inverseSqrt(len2);
    }
    return fallback;
}

// ---------------------------------------------------------------------------
// Shadow Caster Vertex & Alpha-Cutout Fragment Entry Points
// ---------------------------------------------------------------------------

@vertex
fn vs_shadow_static(in: StaticVertexIn) -> @builtin(position) vec4<f32> {
    let world_pos = in.model_c0 * in.pos.x
        + in.model_c1 * in.pos.y
        + in.model_c2 * in.pos.z
        + in.model_c3;
    return frame.light_view_proj * world_pos;
}

@vertex
fn vs_shadow_skinned(in: SkinnedVertexIn) -> @builtin(position) vec4<f32> {
    let j0 = min(in.joints_packed.x & 65535u, 63u);
    let j1 = min((in.joints_packed.x >> 16u) & 65535u, 63u);
    let j2 = min(in.joints_packed.y & 65535u, 63u);
    let j3 = min((in.joints_packed.y >> 16u) & 65535u, 63u);

    let wsum = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
    var w = in.weights;
    if wsum > 1e-5 {
        w = in.weights / wsum;
    } else {
        w = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }

    let p_bind = vec4<f32>(in.pos, 1.0);
    let p_skin = (skin.bones[j0] * p_bind) * w.x
        + (skin.bones[j1] * p_bind) * w.y
        + (skin.bones[j2] * p_bind) * w.z
        + (skin.bones[j3] * p_bind) * w.w;
    let world_pos = skin.model * vec4<f32>(p_skin.xyz, 1.0);
    return frame.light_view_proj * world_pos;
}

@vertex
fn vs_shadow_alpha_static(in: StaticVertexIn) -> ShadowAlphaOut {
    let world_pos = in.model_c0 * in.pos.x
        + in.model_c1 * in.pos.y
        + in.model_c2 * in.pos.z
        + in.model_c3;
    var out: ShadowAlphaOut;
    out.clip_pos = frame.light_view_proj * world_pos;
    out.uv = in.uv;
    out.alpha = in.color.a * in.inst_color.a;
    return out;
}

@vertex
fn vs_shadow_alpha_skinned(in: SkinnedVertexIn) -> ShadowAlphaOut {
    let j0 = min(in.joints_packed.x & 65535u, 63u);
    let j1 = min((in.joints_packed.x >> 16u) & 65535u, 63u);
    let j2 = min(in.joints_packed.y & 65535u, 63u);
    let j3 = min((in.joints_packed.y >> 16u) & 65535u, 63u);

    let wsum = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
    var w = in.weights;
    if wsum > 1e-5 {
        w = in.weights / wsum;
    } else {
        w = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }

    let p_bind = vec4<f32>(in.pos, 1.0);
    let p_skin = (skin.bones[j0] * p_bind) * w.x
        + (skin.bones[j1] * p_bind) * w.y
        + (skin.bones[j2] * p_bind) * w.z
        + (skin.bones[j3] * p_bind) * w.w;
    let world_pos = skin.model * vec4<f32>(p_skin.xyz, 1.0);

    var out: ShadowAlphaOut;
    out.clip_pos = frame.light_view_proj * world_pos;
    out.uv = in.uv;
    out.alpha = in.color.a * skin.tint.a;
    return out;
}

@fragment
fn fs_shadow_alpha(in: ShadowAlphaOut) {
    let tex_a = textureSample(albedo_tex, mat_sampler, in.uv).a;
    let alpha = tex_a * mat.base_color.a * in.alpha;
    if alpha < mat.roughness_nscale.z {
        discard;
    }
}

// ---------------------------------------------------------------------------
// Main PBR Forward Vertex Entry Points
// ---------------------------------------------------------------------------

@vertex
fn vs_static(in: StaticVertexIn) -> VertexOut {
    let world_pos = in.model_c0 * in.pos.x
        + in.model_c1 * in.pos.y
        + in.model_c2 * in.pos.z
        + in.model_c3;

    // Cofactor of upper-left 3x3 preserves normal orthogonality under non-uniform scale.
    let c0 = in.model_c0.xyz;
    let c1 = in.model_c1.xyz;
    let c2 = in.model_c2.xyz;
    let n_c0 = cross(c1, c2);
    let n_c1 = cross(c2, c0);
    let n_c2 = cross(c0, c1);
    let det_sign = select(-1.0, 1.0, dot(c0, n_c0) >= 0.0);
    let world_n = safe_normalize(
        (n_c0 * in.normal.x + n_c1 * in.normal.y + n_c2 * in.normal.z) * det_sign,
        vec3<f32>(0.0, 1.0, 0.0),
    );
    let world_t_raw = c0 * in.tangent.x + c1 * in.tangent.y + c2 * in.tangent.z;
    let world_t = safe_normalize(
        world_t_raw - world_n * dot(world_n, world_t_raw),
        vec3<f32>(1.0, 0.0, 0.0),
    );

    var out: VertexOut;
    out.clip_pos = frame.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = world_n;
    out.world_tangent = vec4<f32>(world_t, in.tangent.w * det_sign);
    out.uv = in.uv;
    out.color = in.color * in.inst_color;
    out.inst_emissive = in.inst_emissive;
    return out;
}

@vertex
fn vs_skinned(in: SkinnedVertexIn) -> VertexOut {
    let j0 = min(in.joints_packed.x & 65535u, 63u);
    let j1 = min((in.joints_packed.x >> 16u) & 65535u, 63u);
    let j2 = min(in.joints_packed.y & 65535u, 63u);
    let j3 = min((in.joints_packed.y >> 16u) & 65535u, 63u);

    let wsum = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
    var w = in.weights;
    if wsum > 1e-5 {
        w = in.weights / wsum;
    } else {
        w = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }

    let p_bind = vec4<f32>(in.pos, 1.0);
    let p_skin = (skin.bones[j0] * p_bind) * w.x
        + (skin.bones[j1] * p_bind) * w.y
        + (skin.bones[j2] * p_bind) * w.z
        + (skin.bones[j3] * p_bind) * w.w;

    // Cofactor of combined (skin.model * blended_skin) upper-left 3x3 preserves normal
    // orthogonality under non-uniform scale and mirrored bone/root transforms.
    let ex = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    let ey = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    let ez = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    let s_c0 = (skin.bones[j0] * ex).xyz * w.x
        + (skin.bones[j1] * ex).xyz * w.y
        + (skin.bones[j2] * ex).xyz * w.z
        + (skin.bones[j3] * ex).xyz * w.w;
    let s_c1 = (skin.bones[j0] * ey).xyz * w.x
        + (skin.bones[j1] * ey).xyz * w.y
        + (skin.bones[j2] * ey).xyz * w.z
        + (skin.bones[j3] * ey).xyz * w.w;
    let s_c2 = (skin.bones[j0] * ez).xyz * w.x
        + (skin.bones[j1] * ez).xyz * w.y
        + (skin.bones[j2] * ez).xyz * w.z
        + (skin.bones[j3] * ez).xyz * w.w;

    let c0 = (skin.model * vec4<f32>(s_c0, 0.0)).xyz;
    let c1 = (skin.model * vec4<f32>(s_c1, 0.0)).xyz;
    let c2 = (skin.model * vec4<f32>(s_c2, 0.0)).xyz;
    let n_c0 = cross(c1, c2);
    let n_c1 = cross(c2, c0);
    let n_c2 = cross(c0, c1);
    let det_sign = select(-1.0, 1.0, dot(c0, n_c0) >= 0.0);

    let world_pos = skin.model * vec4<f32>(p_skin.xyz, 1.0);
    let world_n = safe_normalize(
        (n_c0 * in.normal.x + n_c1 * in.normal.y + n_c2 * in.normal.z) * det_sign,
        vec3<f32>(0.0, 1.0, 0.0),
    );
    let world_t_raw = c0 * in.tangent.x + c1 * in.tangent.y + c2 * in.tangent.z;
    let world_t = safe_normalize(
        world_t_raw - world_n * dot(world_n, world_t_raw),
        vec3<f32>(1.0, 0.0, 0.0),
    );

    var out: VertexOut;
    out.clip_pos = frame.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = world_n;
    out.world_tangent = vec4<f32>(world_t, in.tangent.w * det_sign);
    out.uv = in.uv;
    out.color = in.color * skin.tint;
    out.inst_emissive = skin.emissive;
    return out;
}

// ---------------------------------------------------------------------------
// Cook-Torrance GGX PBR + 16-Tap Rotated Poisson PCF Shadows
// ---------------------------------------------------------------------------

fn d_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn g_schlick_ggx(n_dot_x: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-6);
}

fn g_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return g_schlick_ggx(n_dot_v, roughness) * g_schlick_ggx(n_dot_l, roughness);
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    let x5 = x2 * x2 * x;
    return f0 + (vec3<f32>(1.0) - f0) * x5;
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    let x5 = x2 * x2 * x;
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * x5;
}

fn sample_studio_ibl(
    dir: vec3<f32>,
    roughness: f32,
    sky_amb: vec3<f32>,
    gnd_amb: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_color: vec3<f32>,
) -> vec3<f32> {
    let d = safe_normalize(dir, vec3<f32>(0.0, 1.0, 0.0));
    let r = clamp(roughness, 0.045, 1.0);
    let up_t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);

    // Cyclorama studio base gradient tinted by the scene's sky/ground palette.
    var env = mix(gnd_amb * 0.65, sky_amb * 1.25, smoothstep(0.25, 1.0, up_t));

    // Crisp golden-champagne horizon reflection band (classic watch & metal studio strip).
    let horiz_exp = mix(16.0, 3.2, r);
    let horiz = exp(-abs(d.y + 0.01) * horiz_exp) * mix(1.0, 0.30, r);
    let horiz_az = 0.60 + 0.40 * cos(d.x * PI - 0.55);
    env = env + mix(sun_color, vec3<f32>(1.0, 0.72, 0.26), 0.55) * (horiz * horiz_az * 1.15);

    // Softbox 1: Hero overhead warm key strip aligned with the scene's directional sun.
    let sb1_dot = max(dot(d, sun_dir), 0.0);
    let sb1 = smoothstep(0.76 - r * 0.28, 0.96 - r * 0.04, sb1_dot);
    let sb1_halo = pow(sb1_dot, mix(10.0, 2.8, r)) * 0.42;
    env = env + sun_color * (sb1 * mix(2.8, 0.85, r) + sb1_halo * 1.5);

    // Softbox 2: Opposing cool icy-cyan architectural fill panel.
    let sb2_dir = safe_normalize(vec3<f32>(-sun_dir.x, 0.46, -sun_dir.z), vec3<f32>(-0.7, 0.5, -0.5));
    let sb2_dot = max(dot(d, sb2_dir), 0.0);
    let sb2 = smoothstep(0.74 - r * 0.26, 0.95 - r * 0.04, sb2_dot);
    let sb2_halo = pow(sb2_dot, mix(8.0, 2.5, r)) * 0.32;
    env = env + vec3<f32>(0.75, 1.55, 2.65) * (sb2 * mix(1.45, 0.48, r) + sb2_halo * 0.95);

    // Softbox 3: Front-right studio fill strip (catches front bevels & tilted metallic faces).
    let sb3_dir = safe_normalize(vec3<f32>(0.56, 0.36, 0.74), vec3<f32>(0.5, 0.4, 0.7));
    let sb3_dot = max(dot(d, sb3_dir), 0.0);
    let sb3 = smoothstep(0.78 - r * 0.26, 0.96 - r * 0.04, sb3_dot);
    env = env + vec3<f32>(1.85, 1.78, 1.70) * (sb3 * mix(0.85, 0.32, r));

    // Softbox 4: Razor-sharp overhead jewelry/chrome pinpoint accent.
    let sp_dir = safe_normalize(vec3<f32>(-0.20, 0.95, 0.22), vec3<f32>(0.0, 1.0, 0.0));
    let sp = pow(max(dot(d, sp_dir), 0.0), mix(140.0, 12.0, r));
    env = env + vec3<f32>(4.2, 3.9, 3.6) * (sp * (1.0 - r * 0.72));

    // Subtle negative-fill studio velvet bands preserve high dark-to-bright contrast on metals.
    let neg_band = smoothstep(0.45, 0.86, abs(d.z))
        * smoothstep(0.12, 0.54, d.y)
        * (1.0 - smoothstep(0.68, 0.94, d.y));
    env = env * (1.0 - neg_band * 0.28);

    return max(env, vec3<f32>(0.0));
}

fn toon_ramp(x: f32) -> f32 {
    // Crisp 3-band stylized cel ramp (shadow -> midtone -> sunlit highlight) with anti-aliased steps.
    let s1 = smoothstep(0.14, 0.22, x);
    let s2 = smoothstep(0.54, 0.64, x);
    return 0.07 + s1 * 0.48 + s2 * 0.49;
}

fn eval_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if n_dot_l <= 0.0 {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 0.001);
    let h = safe_normalize(v + l, n);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let ndf = d_ggx(n_dot_h, roughness);
    let geom = g_smith(n_dot_v, n_dot_l, roughness);
    let fresnel = f_schlick(h_dot_v, f0);

    let spec_pbr = min(
        (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 0.001),
        vec3<f32>(32.0),
    );
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diff_pbr = kd * albedo / PI;
    let pbr_out = (diff_pbr + spec_pbr) * radiance * n_dot_l;

    let toon = frame.toon_params.x;
    if toon <= 0.001 {
        return pbr_out;
    }

    // Stylized cel-shaded diffuse + crisp glossy specular band (preserves metallic tint).
    let cel_ndl = toon_ramp(n_dot_l);
    let cel_diff = albedo * (1.0 - metallic * 0.55) * (cel_ndl / PI);
    let gloss_thresh = mix(0.92, 0.985, roughness);
    let cel_spec_mask = smoothstep(gloss_thresh - 0.03, gloss_thresh + 0.015, n_dot_h)
        * (1.0 - roughness * 0.72);
    let cel_spec_col = mix(vec3<f32>(1.0), albedo * 1.35 + vec3<f32>(0.2), metallic);
    let cel_spec = cel_spec_col * cel_spec_mask * 0.42;
    let toon_out = (cel_diff + cel_spec) * radiance;
    return mix(pbr_out, toon_out, toon);
}

fn sample_directional_shadow(
    world_pos: vec3<f32>,
    geom_n: vec3<f32>,
    sun_dir: vec3<f32>,
    frag_xy: vec2<f32>,
) -> f32 {
    let n_dot_l = max(dot(geom_n, sun_dir), 0.0);
    let slope = sqrt(max(1.0 - n_dot_l * n_dot_l, 0.0));
    let normal_bias = frame.sky_ambient_nbias.w * (0.35 + 0.85 * slope);
    let biased_world = world_pos + geom_n * normal_bias;

    let light_clip = frame.light_view_proj * vec4<f32>(biased_world, 1.0);
    let inv_w = 1.0 / max(abs(light_clip.w), 1e-6);
    let ndc = light_clip.xyz * inv_w;

    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z;

    if uv.x <= 0.001 || uv.x >= 0.999 || uv.y <= 0.001 || uv.y >= 0.999 || depth <= 0.0 || depth >= 1.0 {
        return 1.0;
    }

    let base_bias = frame.sun_color_bias.w;
    let slope_bias = base_bias * (0.35 + 1.45 * slope);
    let compare_depth = clamp(depth - slope_bias, 0.0, 1.0);
    let radius = frame.camera_pos.w * 1.75;

    // Interleaved gradient noise rotation eliminates regular PCF grid banding.
    let ign = fract(52.9829189 * fract(dot(frag_xy, vec2<f32>(0.06711056, 0.00583715))));
    let angle = ign * 6.28318530718;
    let ca = cos(angle);
    let sa = sin(angle);

    var disk = array<vec2<f32>, 16>(
        vec2<f32>(-0.94201624, -0.39906216),
        vec2<f32>( 0.94558609, -0.76890725),
        vec2<f32>(-0.09418410, -0.92938870),
        vec2<f32>( 0.34495938,  0.29387760),
        vec2<f32>(-0.91588581,  0.45771432),
        vec2<f32>(-0.81544232, -0.87912464),
        vec2<f32>(-0.38277543,  0.27676845),
        vec2<f32>( 0.97484398,  0.75648379),
        vec2<f32>( 0.44323325, -0.97511554),
        vec2<f32>( 0.53742981, -0.47373420),
        vec2<f32>(-0.26496911, -0.41893023),
        vec2<f32>( 0.79197514,  0.19090188),
        vec2<f32>(-0.24188840,  0.99706507),
        vec2<f32>(-0.81409955,  0.91437590),
        vec2<f32>( 0.19984126,  0.78641367),
        vec2<f32>( 0.14383161, -0.14100790),
    );

    var sum = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let p = disk[i];
        let rot = vec2<f32>(p.x * ca - p.y * sa, p.x * sa + p.y * ca) * radius;
        sum = sum + textureSampleCompareLevel(
            shadow_map,
            shadow_sampler,
            uv + rot,
            compare_depth,
        );
    }
    return sum * 0.0625;
}

@fragment
fn fs_pbr(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    let base_rgba = albedo_sample * mat.base_color * in.color;

    // Alpha-cutout discard for foliage cards (grass, ferns, alien rosette leaves).
    if mat.roughness_nscale.z > 0.0 && base_rgba.a < mat.roughness_nscale.z {
        discard;
    }

    let mr_sample = textureSample(mr_tex, mat_sampler, in.uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, in.uv).xyz;

    let albedo = base_rgba.rgb;
    // glTF ORM convention: R = baked AO, G = roughness, B = metallic
    let baked_ao = clamp(mr_sample.r, 0.0, 1.0);
    let roughness = clamp(mr_sample.g * mat.roughness_nscale.x, 0.045, 1.0);
    let metallic = clamp(mr_sample.b * mat.emissive_metallic.w, 0.0, 1.0);

    // Flip geometric normal on back faces of double-sided foliage / thin geometry.
    var geom_n = safe_normalize(in.world_normal, vec3<f32>(0.0, 1.0, 0.0));
    if !is_front {
        geom_n = -geom_n;
    }

    // Crisp Gram-Schmidt tangent-space normal mapping (captures wet mud relief & bevel seams).
    var n = geom_n;
    let ts_xy = (normal_sample.xy * 2.0 - vec2<f32>(1.0)) * mat.roughness_nscale.y;
    if dot(ts_xy, ts_xy) > 1e-5 {
        let fallback_t = select(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            abs(geom_n.x) > 0.9,
        );
        let t_raw = in.world_tangent.xyz - geom_n * dot(geom_n, in.world_tangent.xyz);
        let t_fallback = safe_normalize(
            fallback_t - geom_n * dot(geom_n, fallback_t),
            vec3<f32>(1.0, 0.0, 0.0),
        );
        let t_vec = safe_normalize(t_raw, t_fallback);
        let b_vec = cross(geom_n, t_vec) * in.world_tangent.w;
        let ts_z = max(normal_sample.z * 2.0 - 1.0, 0.05);
        let ts_n = safe_normalize(vec3<f32>(ts_xy.x, ts_xy.y, ts_z), vec3<f32>(0.0, 0.0, 1.0));
        n = safe_normalize(t_vec * ts_n.x + b_vec * ts_n.y + geom_n * ts_n.z, geom_n);
    }

    let cam_vec = frame.camera_pos.xyz - in.world_pos;
    let view_dist = length(cam_vec);
    let v = safe_normalize(cam_vec, vec3<f32>(0.0, 1.0, 0.0));
    let n_dot_v = max(dot(n, v), 0.001);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // 1. Directional sun/moon light with 16-tap rotated Poisson PCF shadow.
    let sun_dir = safe_normalize(frame.sun_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = frame.sun_dir_intensity.w;
    let sun_radiance = frame.sun_color_bias.xyz * sun_intensity;
    var shadow = 1.0;
    var lo = vec3<f32>(0.0);
    if sun_intensity > 1e-4 {
        let raw_shadow = sample_directional_shadow(in.world_pos, geom_n, sun_dir, in.clip_pos.xy);
        shadow = mix(raw_shadow, smoothstep(0.26, 0.64, raw_shadow), frame.toon_params.x * 0.72);
        lo = eval_brdf(n, v, sun_dir, albedo, metallic, roughness, f0, sun_radiance) * shadow;
    }

    // 2. Dynamic point & spot lights (up to 32) with crisp penumbra cones & strong wet GGX response.
    let light_count = min(frame.light_counts.x, 32u);
    for (var i = 0u; i < light_count; i = i + 1u) {
        let lt = frame.lights[i];
        let to_light = lt.pos_range.xyz - in.world_pos;
        let dist2 = dot(to_light, to_light);
        let range = max(lt.pos_range.w, 0.01);
        if dist2 >= range * range {
            continue;
        }
        let dist = sqrt(max(dist2, 1e-6));
        let l = to_light / dist;

        let ratio = dist / range;
        let ratio2 = ratio * ratio;
        let window = max(1.0 - ratio2 * ratio2, 0.0);
        var atten = (window * window) / (dist2 + 0.35);

        // Spotlight cone attenuation with smooth Hermite penumbra.
        if lt.params.y > 0.5 {
            let spot_dir = safe_normalize(lt.dir_inner.xyz, vec3<f32>(0.0, -1.0, 0.0));
            let cos_theta = dot(-l, spot_dir);
            let inner_cos = lt.dir_inner.w;
            let outer_cos = lt.params.x;
            let cone = clamp(
                (cos_theta - outer_cos) / max(inner_cos - outer_cos, 0.001),
                0.0,
                1.0,
            );
            atten = atten * cone * cone * (3.0 - 2.0 * cone);
        }

        if atten > 1e-5 {
            let rad = lt.color_intensity.xyz * (lt.color_intensity.w * atten);
            lo = lo + eval_brdf(n, v, l, albedo, metallic, roughness, f0, rad);
        }
    }

    // 3. High-contrast warm/cool hemisphere fill + specular IBL (respects pitch-dark night scenes!).
    let sky_amb = frame.sky_ambient_nbias.xyz;
    let gnd_amb = frame.ground_ambient_fog.xyz;
    let hemi_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let amb_irrad = mix(gnd_amb, sky_amb, hemi_t);

    let f_amb = f_schlick_roughness(n_dot_v, f0, roughness);
    let kd_amb = (vec3<f32>(1.0) - f_amb) * (1.0 - metallic);
    // In stylized toon mode, cast shadows pick up a rich cool indigo-blue painterly bounce.
    let toon = frame.toon_params.x;
    let shadow_tint = mix(
        vec3<f32>(1.0),
        vec3<f32>(0.78, 0.88, 1.24),
        toon * (1.0 - shadow) * 0.65,
    );
    let amb_diff = kd_amb * albedo * amb_irrad * shadow_tint * baked_ao;

    let sun_factor = clamp(sun_intensity * 0.35, 0.0, 1.0);
    let refl = reflect(-v, n);
    let refl_t = clamp(refl.y * 0.5 + 0.5, 0.0, 1.0);
    let sun_glint = pow(max(dot(refl, sun_dir), 0.0), mix(36.0, 4.0, roughness))
        * (0.15 + 0.85 * shadow)
        * sun_factor;
    let base_env_spec = mix(gnd_amb * 0.75, sky_amb * 1.45, refl_t)
        + frame.sun_color_bias.xyz * (0.34 * sun_glint);
    let studio_ibl = frame.toon_params.z;
    var env_spec = base_env_spec;
    if studio_ibl > 0.001 {
        let studio_spec = sample_studio_ibl(
            refl,
            roughness,
            sky_amb,
            gnd_amb,
            sun_dir,
            frame.sun_color_bias.xyz,
        );
        env_spec = mix(base_env_spec, studio_spec, studio_ibl);
    }
    let amb_spec = env_spec * f_amb * mix(1.0, 0.22, roughness * roughness) * baked_ao;

    // Subtle crisp bevel Fresnel rim + optional stylized cartoon silhouette rim boost.
    let rim_pow = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.6);
    let rim_color = mix(
        gnd_amb * 0.30,
        sky_amb * 1.15 + frame.sun_color_bias.xyz * (0.22 * sun_factor),
        hemi_t,
    );
    let rim_strength = mix(0.24, 0.06, roughness) * (0.30 + 0.70 * shadow) * baked_ao;
    let rim_pbr = rim_color * (rim_pow * rim_strength);

    let cel_rim_boost = frame.toon_params.y;
    var rim = rim_pbr;
    if cel_rim_boost > 0.001 {
        let cel_fresnel = smoothstep(0.46, 0.74, 1.0 - n_dot_v);
        let up_bias = clamp(geom_n.y * 0.4 + 0.6, 0.15, 1.0);
        let cel_rim_col = mix(
            sky_amb * 1.65 + vec3<f32>(0.05, 0.12, 0.22),
            frame.sun_color_bias.xyz * 0.55 + sky_amb * 1.35,
            sun_factor,
        );
        rim = rim + cel_rim_col * (cel_fresnel * cel_rim_boost * up_bias * (0.38 + 0.62 * shadow) * baked_ao);
    }

    // 4. HDR Emissive (drives selective bloom pass).
    let emissive = mat.emissive_metallic.xyz + in.inst_emissive.rgb * in.inst_emissive.a;

    var color = lo + amb_diff + amb_spec + rim + emissive;

    // 5. Distance + height atmospheric fog.
    let fog_density = frame.ground_ambient_fog.w;
    if fog_density > 0.0 {
        let height_falloff = frame.fog_color_height.w;
        let h_factor = exp(-max(in.world_pos.y, 0.0) * height_falloff);
        let fog_amount = clamp(1.0 - exp(-view_dist * fog_density * h_factor), 0.0, 0.90);
        color = mix(color, frame.fog_color_height.xyz, fog_amount);
    }

    return vec4<f32>(max(color, vec3<f32>(0.0)), base_rgba.a);
}
