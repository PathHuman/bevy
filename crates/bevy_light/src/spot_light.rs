use core::f32::consts::FRAC_PI_2;

use bevy_asset::Handle;
use bevy_camera::{
    primitives::{Frustum, Sphere},
    visibility::{
        self, InheritedVisibility, ViewVisibility, Visibility, VisibilityClass, VisibleMeshEntities,
    },
};
use bevy_color::Color;
use bevy_ecs::{lifecycle::HookContext, prelude::*, world::DeferredWorld};
use bevy_image::Image;
use bevy_math::{ops, proj, vec2, Affine3A, Dir3, Mat3, Mat4, Vec2, Vec3, Vec4};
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
/// [`SpotLightFrame`] on the mirror, and set [`SpotLightFrame::source`] to the
/// first light so that whatever shades the mirror from it also shades the light
/// the mirror sends back.
///
/// At most eight lights with a frame shine at once, for all cameras together;
/// the others give no light. The first light with a frame makes the scene's
/// pipelines compile again: to have that done while the scene loads, spawn one
/// with it, which may be hidden.
#[derive(Component, Debug, Clone, Copy, PartialEq, Reflect, FromTemplate)]
#[reflect(Component, Debug, Clone, PartialEq)]
#[require(SpotLight, SpotLightFrameView)]
#[component(on_remove = on_remove_spot_light_frame)]
pub struct SpotLightFrame {
    /// The entity the frame is on, such as a mirror's. The frame is centered on
    /// it, along its X and Y axes, and lights the side its Z axis points to, as
    /// a [`Rectangle`] mesh is seen from that side.
    ///
    /// The light gives none while this entity is hidden or gone. If the entity
    /// casts shadows, its face may stand up to [`SpotLight::shadow_depth_bias`]
    /// before the frame: a thin box will do as well as a rectangle.
    ///
    /// [`Rectangle`]: bevy_shape::Rectangle
    #[entities]
    pub frame: Entity,
    /// Half the width and the height of the frame, scaled with its entity.
    pub half_size: Vec2,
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
    world
        .commands()
        .entity(context.entity)
        .try_remove::<SpotLightFrameView>();
}

/// A spot light's view through its [`SpotLightFrame`], `None` while no light gets
/// through: the light does not stand behind the frame, its cone passes beside it,
/// or the frame's entity is hidden or gone.
///
/// Kept by [`update_spot_light_frame_views`].
#[derive(Component, Debug, Default, Clone, Copy, PartialEq, Reflect)]
#[reflect(Component, Debug, Default, Clone, PartialEq)]
pub struct SpotLightFrameView(pub Option<FrameView>);

/// The view a light's shadow map is drawn from when it shines through a frame.
///
/// It looks from the light straight at the frame's plane, and covers the part of
/// the frame that the light's cone reaches.
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
#[reflect(Debug, Clone, PartialEq)]
pub struct FrameView {
    /// From the view's space to world space.
    pub world_from_view: Affine3A,
    /// From the view's space to clip space.
    ///
    /// The near plane is [`SpotLight::shadow_depth_bias`] past the frame's plane,
    /// so that a mirror the frame is on does not cast a shadow on all it lights.
    pub clip_from_view: Mat4,
    /// The light's distance to the frame's plane.
    pub distance: f32,
    /// The frame's left, bottom, right and top edges in clip space, outside of -1
    /// to 1 where the light's cone does not reach them.
    pub edges: Vec4,
}

impl FrameView {
    fn new(
        light: &GlobalTransform,
        outer_angle: f32,
        depth_bias: f32,
        frame: &GlobalTransform,
        half_size: Vec2,
    ) -> Option<Self> {
        let frame = frame.affine();
        let half_width = frame.transform_vector3(half_size.x * Vec3::X);
        let half_height = frame.transform_vector3(half_size.y * Vec3::Y);
        let half_size = vec2(half_width.length(), half_height.length());
        let forward = *Dir3::new(half_width.cross(half_height)).ok()?;
        // The light sees the frame from behind, its right side on the left.
        let right = -half_width / half_size.x;
        let up = right.cross(forward);

        let to_center = Vec3::from(frame.translation) - light.translation();
        let distance = forward.dot(to_center);
        let center = vec2(right.dot(to_center), up.dot(to_center));
        let mut low = center - half_size;
        let mut high = center + half_size;

        // Seen along the frame's height, then along its width, the cone is a wedge
        // around the light's direction: it cuts the frame's plane from `from` to `to`.
        let direction = *light.forward();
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
            let size = 1.01 * (high - low);
            let middle = 0.5 * (low + high);
            Self {
                world_from_view: Affine3A::from_mat3_translation(
                    Mat3::from_cols(right, up, -forward),
                    light.translation(),
                ),
                clip_from_view: Mat4::from_cols(
                    Vec4::new(2.0 * distance / size.x, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, 2.0 * distance / size.y, 0.0, 0.0),
                    (2.0 * middle / size).extend(0.0).extend(-1.0),
                    Vec4::new(0.0, 0.0, distance + depth_bias, 0.0),
                ),
                distance,
                edges: Vec4::from((
                    2.0 * (center - half_size - middle) / size,
                    2.0 * (center + half_size - middle) / size,
                )),
            }
        })
    }
}

/// Updates the view of each [`SpotLight`] through its [`SpotLightFrame`].
pub fn update_spot_light_frame_views(
    frames: Query<(&GlobalTransform, Option<&InheritedVisibility>)>,
    mut lights: Query<(
        &GlobalTransform,
        &SpotLight,
        &SpotLightFrame,
        &mut SpotLightFrameView,
    )>,
) {
    for (transform, spot_light, frame, mut view) in &mut lights {
        let seen = frames
            .get(frame.frame)
            .ok()
            .filter(|(_, visibility)| visibility.is_none_or(|visibility| visibility.get()))
            .and_then(|(frame_transform, _)| {
                FrameView::new(
                    transform,
                    spot_light.outer_angle,
                    spot_light.shadow_depth_bias,
                    frame_transform,
                    frame.half_size,
                )
            });
        view.set_if_neq(SpotLightFrameView(seen));
    }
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
            Option<&SpotLightFrameView>,
            &mut Frustum,
            &ViewVisibility,
        ),
        Or<(
            Changed<GlobalTransform>,
            Changed<SpotLight>,
            Changed<SpotLightFrameView>,
            Changed<ViewVisibility>,
        )>,
    >,
) {
    for (transform, spot_light, frame_view, mut frustum, view_visibility) in &mut views {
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
        let frame_view = frame_view.and_then(|frame_view| frame_view.0);
        let (spot_world_from_view, spot_clip_from_view) = match frame_view {
            Some(view) => (view.world_from_view, view.clip_from_view),
            None => (
                spot_light_world_from_view(transform),
                spot_light_clip_from_view(spot_light.outer_angle, spot_light.shadow_map_near_z),
            ),
        };
        let view_backward = Vec3::from(spot_world_from_view.matrix3.z_axis);
        let clip_from_world = spot_clip_from_view * spot_world_from_view.inverse();

        let mut view_frustum = ViewFrustum::from_clip_from_world_custom_far(
            &clip_from_world,
            &transform.translation(),
            &view_backward,
            spot_light.range,
        );
        if frame_view.is_some() {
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
    use bevy_ecs::{entity::EntityHashMap, system::RunSystemOnce};
    use bevy_math::vec3;

    const HALF_SIZE: Vec2 = Vec2::new(1.0, 0.5);

    /// 3 m from a light at the origin that shines towards -Z, seen from behind.
    fn frame() -> Transform {
        Transform::from_xyz(0.0, 0.0, -3.0).looking_to(Vec3::Z, Vec3::Y)
    }

    fn view_towards(direction: Vec3, outer_angle: f32) -> Option<FrameView> {
        let light = Transform::default().looking_to(direction, Vec3::Y);
        FrameView::new(&light.into(), outer_angle, 0.0, &frame().into(), HALF_SIZE)
    }

    /// Where a point is in a view: x and y from -1 to 1 across it, z from 1 on
    /// the near plane to 0 at infinity.
    fn project(view: &FrameView, point: Vec3) -> Vec3 {
        view.clip_from_view
            .project_point3(view.world_from_view.inverse().transform_point3(point))
    }

    #[test]
    fn wide_light_sees_its_whole_frame() {
        let view = view_towards(Vec3::NEG_Z, 1.2).unwrap();
        assert!((view.distance - 3.0).abs() < 1e-5);
        for (corner, edges) in [
            (vec3(-1.0, -0.5, -3.0), vec2(view.edges.x, view.edges.y)),
            (vec3(1.0, 0.5, -3.0), vec2(view.edges.z, view.edges.w)),
        ] {
            let seen = project(&view, corner);
            assert!(seen.abs_diff_eq(edges.extend(1.0), 1e-5));
            assert!(edges.abs().cmpgt(Vec2::splat(0.98)).all());
            assert!(edges.abs().cmplt(Vec2::ONE).all());
        }
        let beyond = project(&view, vec3(1.0, 0.5, -9.0));
        assert!(beyond.z > 0.0 && beyond.z < 1.0);
    }

    #[test]
    fn narrow_light_sees_only_the_part_it_reaches() {
        let view = view_towards(Vec3::NEG_Z, 0.1).unwrap();
        let radius = 3.0 * ops::tan(0.1);
        let seen = project(&view, vec3(radius, radius, -3.0));
        assert!(seen.x > 0.98 && seen.x < 1.0 && seen.y > 0.98 && seen.y < 1.0);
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
                let view = view_towards(direction, outer_angle);
                for x in -10..=10 {
                    for y in -10..=10 {
                        let point = vec3(0.1 * x as f32, 0.05 * y as f32, -3.0);
                        if direction.angle_between(point) < outer_angle {
                            let seen = project(&view.unwrap(), point);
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
        assert!(view_towards(Vec3::X, 0.4).is_none());
        // It stands on the side the frame lights.
        let before = Transform::from_xyz(0.0, 0.0, -4.0).looking_to(Vec3::Z, Vec3::Y);
        assert!(FrameView::new(&before.into(), 0.4, 0.0, &frame().into(), HALF_SIZE).is_none());
        // The frame has no size.
        let light = GlobalTransform::default();
        assert!(FrameView::new(&light, 0.4, 0.0, &frame().into(), Vec2::X).is_none());
    }

    #[test]
    fn frame_follows_its_entity() {
        let mut world = World::new();
        let mirror = world
            .spawn((GlobalTransform::from(frame()), InheritedVisibility::VISIBLE))
            .id();
        let light = world
            .spawn((
                SpotLightFrame {
                    frame: mirror,
                    half_size: HALF_SIZE,
                    source: None,
                },
                GlobalTransform::default(),
            ))
            .id();
        let view = |world: &mut World| {
            world
                .run_system_once(update_spot_light_frame_views)
                .unwrap();
            world.get::<SpotLightFrameView>(light).unwrap().0
        };
        assert!((view(&mut world).unwrap().distance - 3.0).abs() < 1e-5);

        let further = frame().with_translation(vec3(0.0, 0.0, -5.0));
        world
            .entity_mut(mirror)
            .insert(GlobalTransform::from(further));
        assert!((view(&mut world).unwrap().distance - 5.0).abs() < 1e-5);

        world.entity_mut(mirror).insert(InheritedVisibility::HIDDEN);
        assert!(view(&mut world).is_none());

        world
            .entity_mut(mirror)
            .insert(InheritedVisibility::VISIBLE);
        assert!(view(&mut world).is_some());

        world.despawn(mirror);
        assert!(view(&mut world).is_none());
    }

    #[test]
    fn frame_is_mapped_with_its_entities() {
        let mut world = World::new();
        let [mirror, lamp, loaded_mirror, loaded_lamp] = [(); 4].map(|()| world.spawn_empty().id());
        let mut frame = SpotLightFrame {
            frame: mirror,
            half_size: HALF_SIZE,
            source: Some(lamp),
        };
        let mut map = EntityHashMap::from([(mirror, loaded_mirror), (lamp, loaded_lamp)]);
        <SpotLightFrame as Component>::map_entities(&mut frame, &mut map);
        assert_eq!(frame.frame, loaded_mirror);
        assert_eq!(frame.source, Some(loaded_lamp));
    }

    #[test]
    fn light_changes_when_it_loses_its_frame() {
        let mut world = World::new();
        let mirror = world.spawn_empty().id();
        let light = world
            .spawn(SpotLightFrame {
                frame: mirror,
                half_size: HALF_SIZE,
                source: None,
            })
            .id();
        world.clear_trackers();
        let changed = |world: &World| {
            world
                .entity(light)
                .get_ref::<SpotLight>()
                .unwrap()
                .is_changed()
        };
        assert!(!changed(&world));
        world.entity_mut(light).remove::<SpotLightFrame>();
        assert!(changed(&world));
        assert!(!world.entity(light).contains::<SpotLightFrameView>());
    }
}
