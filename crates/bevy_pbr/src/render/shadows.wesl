import package::render::{
    mesh_view_types::{
        POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE, POINT_LIGHT_FRAME_SHIFT,
        POINT_LIGHT_FRAME_SOURCE_SHIFT,
    },
    mesh_view_bindings as view_bindings,
    shadow_sampling::{
        SPOT_SHADOW_TEXEL_SIZE, sample_shadow_cubemap, sample_shadow_cubemap_pcss,
        sample_shadow_map, sample_shadow_map_pcss,
    }
};

import bevy_render::{
    color_operations::hsv_to_rgb,
    maths::{orthonormalize, PI_2}
};

const flip_z: vec3<f32> = vec3<f32>(1.0, 1.0, -1.0);

fn fetch_point_shadow(
    light_id: u32,
    frag_position: vec4<f32>,
    surface_normal: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let light = &view_bindings::clustered_lights.data[light_id];

    // because the shadow maps align with the axes and the frustum planes are at 45 degrees
    // we can get the worldspace depth by taking the largest absolute axis
    let surface_to_light = (*light).position_radius.xyz - frag_position.xyz;
    let surface_to_light_abs = abs(surface_to_light);
    let distance_to_light = max(surface_to_light_abs.x, max(surface_to_light_abs.y, surface_to_light_abs.z));

    // The normal bias here is already scaled by the texel size at 1 world unit from the light.
    // The texel size increases proportionally with distance from the light so multiplying by
    // distance to light scales the normal bias to the texel size at the fragment distance.
    let normal_offset = (*light).shadow_normal_bias * distance_to_light * surface_normal.xyz;
    let depth_offset = (*light).shadow_depth_bias * normalize(surface_to_light.xyz);
    let offset_position = frag_position.xyz + normal_offset + depth_offset;

    // similar largest-absolute-axis trick as above, but now with the offset fragment position
    let frag_ls = offset_position.xyz - (*light).position_radius.xyz ;
    let abs_position_ls = abs(frag_ls);
    let major_axis_magnitude = max(abs_position_ls.x, max(abs_position_ls.y, abs_position_ls.z));

    // NOTE: These simplifications come from multiplying:
    // projection * vec4(0, 0, -major_axis_magnitude, 1.0)
    // and keeping only the terms that have any impact on the depth.
    // Projection-agnostic approach:
    let zw = -major_axis_magnitude * (*light).light_custom_data.xy + (*light).light_custom_data.zw;
    let depth = zw.x / zw.y;

    // If soft shadows are enabled, use the PCSS path. Cubemaps assume a
    // left-handed coordinate space, so we have to flip the z-axis when
    // sampling.
    if ((*light).soft_shadow_size > 0.0) {
        return sample_shadow_cubemap_pcss(
            frag_ls * flip_z,
            distance_to_light,
            depth,
            light_id,
            (*light).soft_shadow_size,
            frag_coord_xy,
        );
    }

    // Do the lookup, using HW PCF and comparison. Cubemaps assume a left-handed
    // coordinate space, so we have to flip the z-axis when sampling.
    return sample_shadow_cubemap(frag_ls * flip_z, distance_to_light, depth, light_id, frag_coord_xy);
}

fn fetch_spot_shadow(
    light_id: u32,
    frag_position: vec4<f32>,
    surface_normal: vec3<f32>,
    near_z: f32,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let light = &view_bindings::clustered_lights.data[light_id];

    let surface_to_light = (*light).position_radius.xyz - frag_position.xyz;

    // A light shining through a frame (`SpotLightFrame`).
    @if(SPOT_LIGHT_FRAMES)
    if ((((*light).flags >> POINT_LIGHT_FRAME_SHIFT) & 0xffu) != 0u) {
        return fetch_framed_spot_shadow(
            light_id, -surface_to_light, surface_normal, true, frag_coord_xy);
    }

    // construct the light view matrix
    var spot_dir = vec3<f32>((*light).light_custom_data.x, 0.0, (*light).light_custom_data.y);
    // reconstruct spot dir from x/z and y-direction flag
    spot_dir.y = sqrt(max(0.0, 1.0 - spot_dir.x * spot_dir.x - spot_dir.z * spot_dir.z));
    if (((*light).flags & POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE) != 0u) {
        spot_dir.y = -spot_dir.y;
    }

    // view matrix z_axis is the reverse of transform.forward()
    let fwd = -spot_dir;
    let distance_to_light = dot(fwd, surface_to_light);
    let offset_position =
        -surface_to_light
        + ((*light).shadow_depth_bias * normalize(surface_to_light))
        + (surface_normal.xyz * (*light).shadow_normal_bias) * distance_to_light;

    let light_inv_rot = orthonormalize(fwd);

    // because the matrix is a pure rotation matrix, the inverse is just the transpose, and to calculate
    // the product of the transpose with a vector we can just post-multiply instead of pre-multiplying.
    // this allows us to keep the matrix construction code identical between CPU and GPU.
    let projected_position = offset_position * light_inv_rot;

    // divide xy by perspective matrix "f" and by -projected.z (projected.z is -projection matrix's w)
    // to get ndc coordinates
    let f_div_minus_z = 1.0 / ((*light).spot_light_tan_angle * -projected_position.z);
    let shadow_xy_ndc = projected_position.xy * f_div_minus_z;
    // convert to uv coordinates
    let shadow_uv = shadow_xy_ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);

    let depth = near_z / -projected_position.z;

    // If soft shadows are enabled, use the PCSS path.
    let array_index = i32(light_id) + view_bindings::lights.spot_light_shadowmap_offset;
    if ((*light).soft_shadow_size > 0.0) {
        return sample_shadow_map_pcss(
            shadow_uv,
            depth,
            array_index,
            frag_coord_xy,
            SPOT_SHADOW_TEXEL_SIZE,
            (*light).soft_shadow_size,
        );
    }

    return sample_shadow_map(
        shadow_uv,
        depth,
        array_index,
        frag_coord_xy,
        SPOT_SHADOW_TEXEL_SIZE,
    );
}

/// A spot light's shadow where it shines through a frame (`SpotLightFrame`):
/// no light where its ray to the point does not cross the frame; the shadow in
/// its view through the frame; and, where the ray crosses the frame, the shadow
/// of the light it sends back, if any.
///
/// `way` is the way from the light to the point.
@if(SPOT_LIGHT_FRAMES)
fn fetch_framed_spot_shadow(
    light_id: u32,
    way: vec3<f32>,
    surface_normal: vec3<f32>,
    soft_shadows: bool,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let light = &view_bindings::clustered_lights.data[light_id];
    let frame_index = (((*light).flags >> POINT_LIGHT_FRAME_SHIFT) & 0xffu) - 1u;
    let through = through_frame(frame_index, way);
    if (through <= 0.0) {
        return 0.0;
    }

    // As for any spot light, in another view.
    let frame = &view_bindings::lights.spot_frames[frame_index];
    let normal = (*frame).plane.xyz;
    let distance_to_light = dot(normal, way);
    let offset_way =
        way
        - ((*light).shadow_depth_bias * normalize(way))
        + (surface_normal * (*light).shadow_normal_bias) * distance_to_light;
    let depth = max(dot(normal, offset_way), (*frame).near);
    let shadow_uv = vec2<f32>(dot((*frame).u, offset_way), dot((*frame).v, offset_way)) / depth;
    let array_index = i32(light_id) + view_bindings::lights.spot_light_shadowmap_offset;
    var lit: f32;
    if (soft_shadows && (*light).soft_shadow_size > 0.0) {
        lit = sample_shadow_map_pcss(
            shadow_uv,
            (*frame).near / depth,
            array_index,
            frag_coord_xy,
            SPOT_SHADOW_TEXEL_SIZE,
            (*light).soft_shadow_size,
        );
    } else {
        lit = sample_shadow_map(
            shadow_uv,
            (*frame).near / depth,
            array_index,
            frag_coord_xy,
            SPOT_SHADOW_TEXEL_SIZE,
        );
    }

    // What keeps the light this one sends back from the frame keeps this
    // light too: for a mirror, whatever stands between the lamp and the
    // mirror.
    let source = (*light).flags >> POINT_LIGHT_FRAME_SOURCE_SHIFT;
    if (source != 0u && lit > 0.0) {
        let on_frame = (*light).position_radius.xyz + way * ((*frame).plane.w / distance_to_light);
        lit *= spot_shadow_on_mirror(source - 1u, on_frame, normal, frag_coord_xy);
    }
    return lit * through;
}

/// How much of a spot light's light gets through the frame it shines through
/// (`SpotLightFrame`) to a world-space point, 1 if it has none.
@if(SPOT_LIGHT_FRAMES)
fn spot_light_frame(light_id: u32, frag_position: vec3<f32>) -> f32 {
    let light = &view_bindings::clustered_lights.data[light_id];
    let frame = ((*light).flags >> POINT_LIGHT_FRAME_SHIFT) & 0xffu;
    if (frame == 0u) {
        return 1.0;
    }
    return through_frame(frame - 1u, frag_position - (*light).position_radius.xyz);
}

/// How much of a step of `length` from a world-space point towards a spot light
/// is done before the frame the light shines through (`SpotLightFrame`), 1 if it
/// has none.
@if(SPOT_LIGHT_FRAMES)
fn part_before_frame(light_id: u32, frag_position: vec3<f32>, length: f32) -> f32 {
    let light = &view_bindings::clustered_lights.data[light_id];
    let frame = ((*light).flags >> POINT_LIGHT_FRAME_SHIFT) & 0xffu;
    if (frame == 0u) {
        return 1.0;
    }
    let plane = view_bindings::lights.spot_frames[frame - 1u].plane;
    let way = frag_position - (*light).position_radius.xyz;
    return saturate(distance(way, way * (plane.w / dot(plane.xyz, way))) / length);
}

/// Half the width of a frame's soft edge (`SpotLightFrame`), in texels of its
/// light's shadow map: as soft as the shadows in it.
@if(SPOT_LIGHT_FRAMES)
const FRAME_EDGE: f32 = 1.5;

/// How much of a spot light's light gets through the frame it shines through
/// (`SpotLightFrame`), `way` from the light: 1 if it crosses the frame, 0 if it
/// does not or stops before it, in between at the frame's edge.
@if(SPOT_LIGHT_FRAMES)
fn through_frame(frame_index: u32, way: vec3<f32>) -> f32 {
    let frame = &view_bindings::lights.spot_frames[frame_index];
    let depth = dot((*frame).plane.xyz, way);
    if (depth <= (*frame).plane.w) {
        return 0.0;
    }
    let uv = vec2<f32>(dot((*frame).u, way), dot((*frame).v, way)) / depth;
    let shadow_map_size = vec2<f32>(textureDimensions(view_bindings::directional_shadow_textures));
    let inside = min(uv - (*frame).edges.xy, (*frame).edges.zw - uv) * shadow_map_size;
    return smoothstep(-FRAME_EDGE, FRAME_EDGE, min(inside.x, inside.y));
}

/// How far above a mirror its shadow is read, in texels of the shadow map, on
/// top of the light's depth bias: as far as the shadow filters reach.
@if(SPOT_LIGHT_FRAMES)
const MIRROR_BIAS: f32 = 2.5;

/// A spot light's shadow on a mirror, for the light it sends back, at a
/// world-space point of the mirror.
///
/// The shadow is read where the light's ray is a little above the mirror, the
/// same height at any angle, so that a slanted mirror does not shade itself:
/// what a mirror sends back does not fade with the angle as what a matte
/// surface shows does.
@if(SPOT_LIGHT_FRAMES)
fn spot_shadow_on_mirror(
    light_id: u32,
    point: vec3<f32>,
    normal: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let light = &view_bindings::clustered_lights.data[light_id];
    let mirror_to_light = (*light).position_radius.xyz - point;
    let light_height = dot(normal, mirror_to_light);
    if (light_height <= 0.0) {
        return 0.0;
    }
    var spot_dir = vec3<f32>((*light).light_custom_data.x, 0.0, (*light).light_custom_data.y);
    spot_dir.y = sqrt(max(0.0, 1.0 - spot_dir.x * spot_dir.x - spot_dir.z * spot_dir.z));
    if (((*light).flags & POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE) != 0u) {
        spot_dir.y = -spot_dir.y;
    }
    let projected_position = -mirror_to_light * orthonormalize(-spot_dir);
    let f_div_minus_z = 1.0 / ((*light).spot_light_tan_angle * -projected_position.z);
    let shadow_uv = projected_position.xy * f_div_minus_z * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
    let shadow_map_size = vec2<f32>(textureDimensions(view_bindings::directional_shadow_textures));
    let texel = 2.0 / (f_div_minus_z * shadow_map_size.x);
    let height = (*light).shadow_depth_bias + MIRROR_BIAS * texel;
    let depth = -projected_position.z * (1.0 - min(height / light_height, 0.9));
    return sample_shadow_map(
        shadow_uv,
        (*light).shadow_map_near_z / depth,
        i32(light_id) + view_bindings::lights.spot_light_shadowmap_offset,
        frag_coord_xy,
        SPOT_SHADOW_TEXEL_SIZE,
    );
}

fn get_cascade_index(light_id: u32, view_z: f32) -> u32 {
    let light = &view_bindings::lights.directional_lights[light_id];

    for (var i: u32 = 0u; i < (*light).num_cascades; i = i + 1u) {
        if (-view_z < (*light).cascades[i].far_bound) {
            return i;
        }
    }
    return (*light).num_cascades;
}

/// Converts from world space to the uv position in the light's shadow map.
///
/// The depth is stored in the return value's z coordinate. If the return value's
/// w coordinate is 0.0, then we landed outside the shadow map entirely.
fn world_to_directional_light_local(
    light_id: u32,
    cascade_index: u32,
    offset_position: vec4<f32>
) -> vec4<f32> {
    let light = &view_bindings::lights.directional_lights[light_id];
    let cascade = &(*light).cascades[cascade_index];

    let offset_position_clip = (*cascade).clip_from_world * offset_position;
    if (offset_position_clip.w <= 0.0) {
        return vec4(0.0);
    }
    let offset_position_ndc = offset_position_clip.xyz / offset_position_clip.w;
    // No shadow outside the orthographic projection volume
    if (any(offset_position_ndc.xy < vec2<f32>(-1.0)) || offset_position_ndc.z < 0.0
            || any(offset_position_ndc > vec3<f32>(1.0))) {
        return vec4(0.0);
    }

    // compute texture coordinates for shadow lookup, compensating for the Y-flip difference
    // between the NDC and texture coordinates
    let flip_correction = vec2<f32>(0.5, -0.5);
    let light_local = offset_position_ndc.xy * flip_correction + vec2<f32>(0.5, 0.5);

    let depth = offset_position_ndc.z;

    return vec4(light_local, depth, 1.0);
}

fn sample_directional_cascade(
    light_id: u32,
    cascade_index: u32,
    frag_position: vec4<f32>,
    surface_normal: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let light = &view_bindings::lights.directional_lights[light_id];
    let cascade = &(*light).cascades[cascade_index];

    // The normal bias is scaled to the texel size.
    let normal_offset = (*light).shadow_normal_bias * (*cascade).texel_size * surface_normal.xyz;
    let depth_offset = (*light).shadow_depth_bias * (*light).direction_to_light.xyz;
    let offset_position = vec4<f32>(frag_position.xyz + normal_offset + depth_offset, frag_position.w);

    let light_local = world_to_directional_light_local(light_id, cascade_index, offset_position);
    if (light_local.w == 0.0) {
        return 1.0;
    }

    let array_index = i32((*light).depth_texture_base_index + cascade_index);
    let texel_size = (*cascade).texel_size;

    // If soft shadows are enabled, use the PCSS path.
    if ((*light).soft_shadow_size > 0.0) {
        return sample_shadow_map_pcss(
            light_local.xy,
            light_local.z,
            array_index,
            frag_coord_xy,
            texel_size,
            (*light).soft_shadow_size,
        );
    }

    return sample_shadow_map(
        light_local.xy,
        light_local.z,
        array_index,
        frag_coord_xy,
        texel_size,
    );
}

fn fetch_directional_shadow(
    light_id: u32,
    frag_position: vec4<f32>,
    surface_normal: vec3<f32>,
    view_z: f32,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let light = &view_bindings::lights.directional_lights[light_id];
    let cascade_index = get_cascade_index(light_id, view_z);

    if (cascade_index >= (*light).num_cascades) {
        return 1.0;
    }

    var shadow = sample_directional_cascade(
        light_id,
        cascade_index,
        frag_position,
        surface_normal,
        frag_coord_xy,
    );

    // Blend with the next cascade, if there is one.
    let next_cascade_index = cascade_index + 1u;
    if (next_cascade_index < (*light).num_cascades) {
        let this_far_bound = (*light).cascades[cascade_index].far_bound;
        let next_near_bound = (1.0 - (*light).cascades_overlap_proportion) * this_far_bound;
        if (-view_z >= next_near_bound) {
            let next_shadow = sample_directional_cascade(
                light_id,
                next_cascade_index,
                frag_position,
                surface_normal,
                frag_coord_xy,
            );
            shadow = mix(shadow, next_shadow, (-view_z - next_near_bound) / (this_far_bound - next_near_bound));
        }
    }
    return shadow;
}

fn cascade_debug_visualization(
    output_color: vec3<f32>,
    light_id: u32,
    view_z: f32,
) -> vec3<f32> {
    let overlay_alpha = 0.95;
    let cascade_index = get_cascade_index(light_id, view_z);
    let cascade_color_hsv = vec3(
        f32(cascade_index) / f32(u32(constants::MAX_CASCADES_PER_LIGHT) + 1u) * PI_2,
        1.0,
        0.5
    );
    let cascade_color = hsv_to_rgb(cascade_color_hsv);
    return vec3<f32>(
        (1.0 - overlay_alpha) * output_color.rgb + overlay_alpha * cascade_color
    );
}
