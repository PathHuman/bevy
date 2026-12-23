use core::f32::consts::FRAC_PI_2;

use bevy_asset::Handle;
use bevy_camera::{
    primitives::{Frustum, Sphere},
    visibility::{self, ViewVisibility, Visibility, VisibilityClass, VisibleMeshEntities},
};
use bevy_color::Color;
use bevy_ecs::{lifecycle::HookContext, prelude::*, world::DeferredWorld};
use bevy_image::Image;
use bevy_math::{ops, proj, vec2, Affine3A, Dir3, Mat3, Mat4, Vec3, Vec4};
use bevy_reflect::prelude::*;
use bevy_shape::{HalfSpace, ViewFrustum};
use bevy_transform::components::{GlobalTransform, Transform};

use crate::cluster::ClusterVisibilityClass;

/// A light that emits light in a given direction from a central point.
///
/// Behaves like a point light in a perfectly absorbent housing that
/// shines light only in a given direction. The direction is taken from
/// the transform, and can be specified with [`Transform::looking_at`](Transform::looking_at).
///
/// To control the resolution of the shadow maps, use the [`DirectionalLightShadowMap`](`crate::DirectionalLightShadowMap`) resource.
///
/// **Warning:**
/// If this component is used on an entity that also has the [`Camera`](`bevy_camera::Camera`)
/// component, the [`Frustum`](`bevy_camera::primitives::Frustum`) of the
/// spotlight will override the frustum of the camera, causing possible
/// rendering artifacts. To fix this, add either the spotlight or the camera
/// component on a child entity instead.
#[derive(Component, Debug, Clone, Copy, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
#[require(Frustum, VisibleMeshEntities, Transform, Visibility, VisibilityClass)]
#[component(on_add = visibility::add_visibility_class::<ClusterVisibilityClass>)]
pub struct SpotLight {
    /// The color of the light.
    ///
    /// By default, this is white.
    pub color: Color,

    /// Luminous power in lumens, representing the amount of light emitted by this source in all directions.
    pub intensity: f32,

    /// Range in meters that this light illuminates.
    ///
    /// Note that this value affects resolution of the shadow maps; generally, the
    /// higher you set it, the lower-resolution your shadow maps will be.
    /// Consequently, you should set this value to be only the size that you need.
    pub range: f32,

    /// Simulates a light source coming from a spherical volume with the given
    /// radius.
    ///
    /// This affects the size of specular highlights created by this light, as
    /// well as the soft shadow penumbra size. Because of this, large values may
    /// not produce the intended result -- for example, light radius does not
    /// affect shadow softness or diffuse lighting.
    pub radius: f32,

    /// Whether this light casts shadows.
    ///
    /// Note that shadows are rather expensive and become more so with every
    /// light that casts them. In general, it's best to aggressively limit the
    /// number of lights with shadows enabled to one or two at most.
    pub shadow_maps_enabled: bool,

    /// Whether this light casts contact shadows. Cameras must also have the `ContactShadows`
    /// component.
    pub contact_shadows_enabled: bool,

    /// Whether soft shadows are enabled.
    ///
    /// Soft shadows, also known as *percentage-closer soft shadows* or PCSS,
    /// cause shadows to become blurrier (i.e. their penumbra increases in
    /// radius) as they extend away from objects. The blurriness of the shadow
    /// depends on the [`SpotLight::radius`] of the light; larger lights result in larger
    /// penumbras and therefore blurrier shadows.
    ///
    /// Currently, soft shadows are rather noisy if not using the temporal mode.
    /// If you enable soft shadows, consider choosing
    /// [`ShadowFilteringMethod::Temporal`] and enabling temporal antialiasing
    /// (TAA) to smooth the noise out over time.
    ///
    /// Note that soft shadows are significantly more expensive to render than
    /// hard shadows.
    ///
    /// [`ShadowFilteringMethod::Temporal`]: crate::ShadowFilteringMethod::Temporal
    #[cfg(feature = "experimental_pbr_pcss")]
    pub soft_shadows_enabled: bool,

    /// Whether this spot light contributes diffuse lighting to meshes with
    /// lightmaps.
    ///
    /// Set this to false if your lightmap baking tool bakes the direct diffuse
    /// light from this directional light into the lightmaps in order to avoid
    /// counting the radiance from this light twice. Note that the specular
    /// portion of the light is always considered, because Bevy currently has no
    /// means to bake specular light.
    ///
    /// By default, this is set to true.
    pub affects_lightmapped_mesh_diffuse: bool,

    /// A value that adjusts the tradeoff between self-shadowing artifacts and
    /// proximity of shadows to their casters.
    ///
    /// This value frequently must be tuned to the specific scene; this is
    /// normal and a well-known part of the shadow mapping workflow. If set too
    /// low, unsightly shadow patterns appear on objects not in shadow as
    /// objects incorrectly cast shadows on themselves, known as *shadow acne*.
    /// If set too high, shadows detach from the objects casting them and seem
    /// to "fly" off the objects, known as *Peter Panning*.
    pub shadow_depth_bias: f32,

    /// A bias applied along the direction of the fragment's surface normal. It is scaled to the
    /// shadow map's texel size so that it can be small close to the camera and gets larger further
    /// away.
    pub shadow_normal_bias: f32,

    /// The distance from the light to the near Z plane in the shadow map.
    ///
    /// Objects closer than this distance to the light won't cast shadows.
    /// Setting this higher increases the shadow map's precision.
    ///
    /// This only has an effect if shadows are enabled.
    pub shadow_map_near_z: f32,

    /// Angle defining the distance from the spot light direction to the outer limit
    /// of the light's cone of effect.
    /// `outer_angle` must be < `PI / 2.0`.
    pub outer_angle: f32,

    /// Angle defining the distance from the spot light direction to the inner limit
    /// of the light's cone of effect.
    /// Light is attenuated from `inner_angle` to `outer_angle` to give a smooth falloff.
    /// `inner_angle` should be <= `outer_angle`
    pub inner_angle: f32,
}

impl SpotLight {
    /// The default value of [`SpotLight::shadow_depth_bias`].
    pub const DEFAULT_SHADOW_DEPTH_BIAS: f32 = 0.02;
    /// The default value of [`SpotLight::shadow_normal_bias`].
    pub const DEFAULT_SHADOW_NORMAL_BIAS: f32 = 1.8;
    /// The default value of [`SpotLight::shadow_map_near_z`].
    pub const DEFAULT_SHADOW_MAP_NEAR_Z: f32 = 0.1;
}

impl Default for SpotLight {
    fn default() -> Self {
        // a quarter arc attenuating from the center
        Self {
            color: Color::WHITE,
            // 1,000,000 lumens is a very large "cinema light" capable of registering brightly at Bevy's
            // default "very overcast day" exposure level. For "indoor lighting" with a lower exposure,
            // this would be way too bright.
            intensity: 1_000_000.0,
            range: 20.0,
            radius: 0.0,
            shadow_maps_enabled: false,
            contact_shadows_enabled: false,
            affects_lightmapped_mesh_diffuse: true,
            shadow_depth_bias: Self::DEFAULT_SHADOW_DEPTH_BIAS,
            shadow_normal_bias: Self::DEFAULT_SHADOW_NORMAL_BIAS,
            shadow_map_near_z: Self::DEFAULT_SHADOW_MAP_NEAR_Z,
            inner_angle: 0.0,
            outer_angle: core::f32::consts::FRAC_PI_4,
            #[cfg(feature = "experimental_pbr_pcss")]
            soft_shadows_enabled: false,
        }
    }
}

/// Constructs a right-handed orthonormal basis from a given unit Z vector.
///
/// This method of constructing a basis from a [`Vec3`] is used by [`bevy_math::Vec3::any_orthonormal_pair`]
// we will also construct it in the fragment shader and need our implementations to match exactly,
// so we reproduce it here to avoid a mismatch if glam changes.
// See bevy_render/maths.wgsl:orthonormalize
pub fn orthonormalize(z_basis: Dir3) -> Mat3 {
    let sign = 1f32.copysign(z_basis.z);
    let a = -1.0 / (sign + z_basis.z);
    let b = z_basis.x * z_basis.y * a;
    let x_basis = Vec3::new(
        1.0 + sign * z_basis.x * z_basis.x * a,
        sign * b,
        -sign * z_basis.x,
    );
    let y_basis = Vec3::new(b, sign + z_basis.y * z_basis.y * a, -z_basis.y);
    Mat3::from_cols(x_basis, y_basis, z_basis.into())
}
/// Constructs a right-handed orthonormal basis with translation, using only the forward direction and translation of a given [`GlobalTransform`].
///
/// This is a version of [`orthonormalize`] which also includes translation.
pub fn spot_light_world_from_view(transform: &GlobalTransform) -> Affine3A {
    // the matrix z_local (opposite of transform.forward())
    let fwd_dir = transform.back();

    let basis = orthonormalize(fwd_dir);
    Affine3A::from_mat3_translation(basis, transform.translation())
}

/// Creates the projection matrix that transforms the light's view space into the light's clip space.
pub fn spot_light_clip_from_view(angle: f32, near_z: f32) -> Mat4 {
    // spot light projection FOV is 2x the angle from spot light center to outer edge
    proj::perspective_infinite_reverse(angle * 2.0, 1.0, near_z)
}

/// Add to a [`SpotLight`] to add a light texture effect.
/// A texture mask is applied to the light source to modulate its intensity,  
/// simulating patterns like window shadows, gobo/cookie effects, or soft falloffs.
#[derive(Clone, Component, Debug, Reflect, FromTemplate)]
#[reflect(Component, Debug)]
#[require(SpotLight)]
pub struct SpotLightTexture {
    /// The texture image. Only the R channel is read.
    /// Note the border of the image should be entirely black to avoid leaking light.
    pub image: Handle<Image>,
}

/// Add to a [`SpotLight`] to make it shine only through a flat rectangular
/// frame, such as a mirror.
///
/// The light reaches a point only if the ray from the light to that point
/// crosses the frame. Its shadow map is its view through the frame, so whatever
/// stands behind the frame (the wall a mirror hangs on) casts no shadow, and
/// [`SpotLight::shadow_map_near_z`] is not used.
///
/// A flat mirror sends a light back as a second light would, placed at the
/// light's reflection behind the mirror: give that second light a
/// [`SpotLightFrame`] on the mirror's face, and set [`SpotLightFrame::source`] to
/// the first light so that whatever shades the mirror from it also shades the
/// light the mirror sends back. A mirror whose face stands further before the
/// frame than [`SpotLight::shadow_depth_bias`] shades all of that light.
///
/// At most eight lights with a frame shine at once, for all cameras together;
/// the others give no light. The first light with a frame makes the scene's
/// pipelines compile again: to have that done while the scene loads, spawn one
/// with it, which may be hidden.
#[derive(Component, Debug, Clone, Copy, PartialEq, Reflect, FromTemplate)]
#[reflect(Component, Debug, Clone, PartialEq)]
#[require(SpotLight)]
#[component(on_remove = on_remove_spot_light_frame)]
pub struct SpotLightFrame {
    /// The center of the frame, in world space.
    pub center: Vec3,
    /// From the center to the middle of the frame's right edge: the
    /// direction and half the width of the frame, in world space.
    pub half_width: Vec3,
    /// From the center to the middle of the frame's top edge: the direction
    /// and half the height of the frame, in world space, perpendicular to
    /// `half_width`.
    ///
    /// The frame lights the side that `half_width.cross(half_height)` points
    /// to.
    pub half_height: Vec3,
    /// The spot light this light sends back, if any.
    ///
    /// This light gives none while that light is hidden or gone, nor where that
    /// light's shadow map keeps its light from the frame. The shadow map is
    /// only read if both lights have one, and that light no frame of its own.
    #[entities]
    #[template(built_in)]
    pub source: Option<Entity>,
}

/// A light that loses its frame changes: it shines as a plain spot light again.
fn on_remove_spot_light_frame(mut world: DeferredWorld, context: HookContext) {
    if let Some(mut light) = world.get_mut::<SpotLight>(context.entity) {
        light.set_changed();
    }
}

/// A spot light's view through its [`SpotLightFrame`], as its shadow map is
/// drawn: `(world_from_view, clip_from_view)`.
///
/// It looks from the light straight at the frame's plane, and covers the part of
/// the frame that the light's cone reaches. Its near plane is `depth_bias` past
/// the frame's plane, so that a mirror the frame lies on does not cast a shadow
/// on all it lights.
///
/// Returns `None` if no light gets through the frame: the light does not stand
/// behind it, its cone passes beside it, or it has no size.
pub fn spot_light_frame_view(
    transform: &GlobalTransform,
    outer_angle: f32,
    depth_bias: f32,
    frame: &SpotLightFrame,
) -> Option<(Affine3A, Mat4)> {
    // The light sees the frame from behind, its right side on the left.
    let (left, width) = Dir3::new_and_length(frame.half_width).ok()?;
    let (up, height) = Dir3::new_and_length(frame.half_height).ok()?;
    let right = -*left;
    let forward = left.cross(*up);

    let to_center = frame.center - transform.translation();
    let distance = forward.dot(to_center);
    let center = vec2(right.dot(to_center), up.dot(to_center));
    let mut low = center - vec2(width, height);
    let mut high = center + vec2(width, height);

    // Seen along the frame's height, then along its width, the cone is a wedge
    // around the light's direction: it cuts the frame's plane from `from` to `to`.
    let direction = *transform.forward();
    let ahead = forward.dot(direction);
    let sin_outer = ops::sin(outer_angle.min(FRAC_PI_2));
    for (axis, across) in [right.dot(direction), up.dot(direction)]
        .into_iter()
        .enumerate()
    {
        let sin_wedge = sin_outer / ops::hypot(across, ahead);
        // Otherwise the cone holds the direction it is seen along.
        if sin_wedge < 1.0 {
            let middle = ops::atan2(across, ahead);
            let wedge = ops::asin(sin_wedge);
            let (from, to) = (middle - wedge, middle + wedge);
            if from >= FRAC_PI_2 || to <= -FRAC_PI_2 {
                return None;
            }
            if from > -FRAC_PI_2 {
                low[axis] = low[axis].max(distance * ops::tan(from));
            }
            if to < FRAC_PI_2 {
                high[axis] = high[axis].min(distance * ops::tan(to));
            }
        }
    }
    (distance > 0.0 && low.cmplt(high).all()).then(|| {
        // Room for the shadow filter around the edges.
        let margin = 0.005 * (high - low);
        (low, high) = (low - margin, high + margin);
        let size = high - low;
        let world_from_view = Affine3A::from_mat3_translation(
            Mat3::from_cols(right, *up, -forward),
            transform.translation(),
        );
        let clip_from_view = Mat4::from_cols(
            Vec4::new(2.0 * distance / size.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 2.0 * distance / size.y, 0.0, 0.0),
            ((low + high) / size).extend(0.0).extend(-1.0),
            Vec4::new(0.0, 0.0, distance + depth_bias, 0.0),
        );
        (world_from_view, clip_from_view)
    })
}

/// A system that updates the bounding [`Sphere`] for changed spot lights.
///
/// The [`Sphere`] component is used for frustum culling.
pub fn update_spot_light_bounding_spheres(
    mut commands: Commands,
    spot_lights_query: Query<
        (Entity, &SpotLight, &GlobalTransform),
        Or<(Changed<SpotLight>, Changed<GlobalTransform>)>,
    >,
) {
    for (spot_light_entity, spot_light, global_transform) in &spot_lights_query {
        commands.entity(spot_light_entity).insert(Sphere {
            center: global_transform.translation_vec3a(),
            radius: spot_light.range,
        });
    }
}

/// Updates the frusta for all visible shadow mapped [`SpotLight`]s.
pub fn update_spot_light_frusta(
    mut views: Query<
        (
            &GlobalTransform,
            &SpotLight,
            Option<&SpotLightFrame>,
            &mut Frustum,
            &ViewVisibility,
        ),
        Or<(
            Changed<GlobalTransform>,
            Changed<SpotLight>,
            Changed<SpotLightFrame>,
            Changed<ViewVisibility>,
        )>,
    >,
) {
    for (transform, spot_light, frame, mut frustum, view_visibility) in &mut views {
        // The frusta are used for culling meshes to the light for shadow mapping
        // so if shadow mapping is disabled for this light, then the frusta are
        // not needed.
        // Also, if the light is not relevant for any cluster, it will not be in the
        // global lights set and so there is no need to update its frusta.
        if !spot_light.shadow_maps_enabled || !view_visibility.get() {
            continue;
        }

        // ignore scale because we don't want to effectively scale light radius and range
        // by applying those as a view transform to shadow map rendering of objects
        let (spot_world_from_view, spot_clip_from_view) = frame
            .and_then(|frame| {
                spot_light_frame_view(
                    transform,
                    spot_light.outer_angle,
                    spot_light.shadow_depth_bias,
                    frame,
                )
            })
            .unwrap_or_else(|| {
                (
                    spot_light_world_from_view(transform),
                    spot_light_clip_from_view(spot_light.outer_angle, spot_light.shadow_map_near_z),
                )
            });
        let view_backward = Vec3::from(spot_world_from_view.matrix3.z_axis);
        let clip_from_world = spot_clip_from_view * spot_world_from_view.inverse();

        let mut view_frustum = ViewFrustum::from_clip_from_world_custom_far(
            &clip_from_world,
            &transform.translation(),
            &view_backward,
            spot_light.range,
        );
        if frame.is_some() {
            // What stands between the light and its frame casts no shadow.
            let near = transform.translation() - spot_clip_from_view.w_axis.z * view_backward;
            view_frustum.half_spaces[ViewFrustum::NEAR_PLANE_IDX] =
                HalfSpace::new((-view_backward).extend(view_backward.dot(near)));
        }
        *frustum = Frustum(view_frustum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::entity::EntityHashMap;
    use bevy_math::vec3;

    /// A frame 2 m wide and 1 m high, 3 m from a light at the origin that
    /// shines towards -Z.
    fn frame() -> SpotLightFrame {
        SpotLightFrame {
            center: vec3(0.0, 0.0, -3.0),
            half_width: Vec3::NEG_X,
            half_height: 0.5 * Vec3::Y,
            source: None,
        }
    }

    fn light_towards(direction: Vec3) -> GlobalTransform {
        Transform::default().looking_to(direction, Vec3::Y).into()
    }

    /// Where a point is in a light's view: x and y from -1 to 1 across it, z
    /// from 1 on the near plane to 0 at infinity.
    fn project((world_from_view, clip_from_view): (Affine3A, Mat4), point: Vec3) -> Vec3 {
        clip_from_view.project_point3(world_from_view.inverse().transform_point3(point))
    }

    #[test]
    fn wide_light_sees_its_whole_frame() {
        let view = spot_light_frame_view(&light_towards(Vec3::NEG_Z), 1.2, 0.0, &frame()).unwrap();
        for corner in [vec3(1.0, 0.5, -3.0), vec3(-1.0, -0.5, -3.0)] {
            let seen = project(view, corner);
            assert!(seen.x.abs() > 0.98 && seen.x.abs() < 1.0);
            assert!(seen.y.abs() > 0.98 && seen.y.abs() < 1.0);
            assert!((seen.z - 1.0).abs() < 1e-5);
        }
        let beyond = project(view, vec3(1.0, 0.5, -9.0));
        assert!(beyond.z > 0.0 && beyond.z < 1.0);
    }

    #[test]
    fn narrow_light_sees_only_the_part_it_reaches() {
        let view = spot_light_frame_view(&light_towards(Vec3::NEG_Z), 0.1, 0.0, &frame()).unwrap();
        let radius = 3.0 * ops::tan(0.1);
        let seen = project(view, vec3(radius, radius, -3.0));
        assert!(seen.x.abs() > 0.98 && seen.x.abs() < 1.0);
        assert!(seen.y.abs() > 0.98 && seen.y.abs() < 1.0);
    }

    #[test]
    fn slanted_light_sees_all_it_reaches_of_its_frame() {
        for direction in [
            vec3(0.3, 0.1, -1.0),
            vec3(-1.0, 0.5, -1.0),
            vec3(0.2, 1.0, -0.1),
            vec3(1.0, 0.0, 0.2),
        ] {
            let direction = direction.normalize();
            for outer_angle in [0.1, 0.4, 0.9, 1.4] {
                let view =
                    spot_light_frame_view(&light_towards(direction), outer_angle, 0.0, &frame());
                for x in -10..=10 {
                    for y in -10..=10 {
                        let point = vec3(0.1 * x as f32, 0.05 * y as f32, -3.0);
                        if direction.angle_between(point) < outer_angle {
                            let seen = project(view.unwrap(), point);
                            assert!(seen.x.abs() <= 1.0 && seen.y.abs() <= 1.0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn light_that_misses_its_frame_sees_nothing() {
        // Its cone passes beside the frame.
        assert!(spot_light_frame_view(&light_towards(Vec3::X), 0.4, 0.0, &frame()).is_none());
        // It stands on the side the frame lights.
        let before = Transform::from_xyz(0.0, 0.0, -4.0).looking_to(Vec3::Z, Vec3::Y);
        assert!(spot_light_frame_view(&before.into(), 0.4, 0.0, &frame()).is_none());
        // The frame has no size.
        let nothing = SpotLightFrame {
            half_width: Vec3::ZERO,
            ..frame()
        };
        assert!(spot_light_frame_view(&light_towards(Vec3::NEG_Z), 0.4, 0.0, &nothing).is_none());
    }

    #[test]
    fn frame_source_is_mapped_with_its_entity() {
        let mut world = World::new();
        let (saved, loaded) = (world.spawn_empty().id(), world.spawn_empty().id());
        let mut frame = SpotLightFrame {
            source: Some(saved),
            ..frame()
        };
        let mut map = EntityHashMap::default();
        map.insert(saved, loaded);
        <SpotLightFrame as Component>::map_entities(&mut frame, &mut map);
        assert_eq!(frame.source, Some(loaded));
    }

    #[test]
    fn light_changes_when_it_loses_its_frame() {
        let mut world = World::new();
        let light = world.spawn(frame()).id();
        world.clear_trackers();
        assert!(!world
            .entity(light)
            .get_ref::<SpotLight>()
            .unwrap()
            .is_changed());
        world.entity_mut(light).remove::<SpotLightFrame>();
        assert!(world
            .entity(light)
            .get_ref::<SpotLight>()
            .unwrap()
            .is_changed());
    }
}
