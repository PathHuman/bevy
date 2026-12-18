//! Demonstrates mirrors that send back the light of the lamps shining on them.
//!
//! A flat mirror sends a lamp's light back exactly as a second lamp would,
//! standing at the lamp's reflection behind the mirror. This example gives each
//! mirror such a light for each lamp: a [`SpotLight`] at the lamp's reflection,
//! with a [`SpotLightFrame`] on the mirror. The frame keeps that light to what
//! the mirror can reach: only through the mirror, only in front of it, and not
//! where something stands between the lamp and the mirror.
//!
//! Each mirror also shows its reflection, drawn by a second camera as in the
//! `mirror` example.
//!
//! | Key       | Action                                    |
//! |-----------|-------------------------------------------|
//! | `Space`   | The mirrors' light on or off              |
//! | `T`       | With its frame, or a plain spot light (with or without shadows) |
//! | `M`       | One, two or three mirrors                 |
//! | `L`       | Both lamps, the fixed one or the moving one |
//! | `P`       | Pause or resume the moving lamp           |
//! | `F`       | Pause or resume the fox                   |
//! | `1` - `3` | Viewpoints                                |
//! | Drag      | Orbit the camera                          |

use std::f32::consts::{FRAC_PI_2, PI};

use bevy::{
    camera::{visibility::RenderLayers, Hdr, RenderTarget},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    input::mouse::AccumulatedMouseMotion,
    light::SpotLightFrame,
    math::{reflection_matrix, uvec2, vec3},
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{AsBindGroup, TextureFormat},
        view::screenshot::{save_to_disk, Screenshot},
    },
    shader::ShaderRef,
    window::WindowResized,
};

/// The share of a lamp's light a mirror sends back.
const MIRROR_REFLECTANCE: f32 = 0.9;

/// The render layer of the mirrors' faces: seen by the main camera, not by
/// the mirrors' own cameras, so that a mirror does not show another mirror's
/// image drawn for the main camera.
const MIRROR_FACE_LAYER: usize = 1;

/// The room: from `-ROOM_HALF_WIDTH` to `ROOM_HALF_WIDTH` on x and z, from the
/// floor up to `ROOM_HEIGHT`.
const ROOM_HALF_WIDTH: f32 = 5.0;
const ROOM_HEIGHT: f32 = 3.2;

/// The point the camera orbits around.
const ORBIT_TARGET: Vec3 = vec3(0.0, 1.2, -1.5);

/// The fox's path: a circle in front of the back mirror, through the light
/// the mirror sends back.
const FOX_PATH_CENTER: Vec3 = vec3(0.5, 0.0, -1.6);
const FOX_PATH_RADIUS: f32 = 1.0;
const FOX_SPEED: f32 = 0.8;

static FOX_ASSET_PATH: &str = "models/animated/Fox.glb";

/// A mirror: a flat rectangle facing the room.
struct MirrorPlace {
    center: Vec3,
    /// The direction the mirror faces, towards the room.
    normal: Vec3,
    /// The mirror's up direction, along its height.
    up: Vec3,
    width: f32,
    height: f32,
}

impl MirrorPlace {
    /// The direction along the mirror's width, to its right as one faces it.
    fn right(&self) -> Vec3 {
        self.normal.cross(-self.up).normalize()
    }

    /// The mirror's transform for a 1 x 1 [`Plane3d`] mesh: the mesh's +Y
    /// along the normal, its X along the width and its Z along the height.
    fn transform(&self) -> Transform {
        let rotation = Quat::from_mat3(&Mat3::from_cols(self.right(), self.normal, -self.up));
        Transform::from_translation(self.center)
            .with_rotation(rotation)
            .with_scale(vec3(self.width, 1.0, self.height))
    }

    /// The reflection across the mirror's plane, as a matrix.
    fn reflection(&self) -> Mat4 {
        Mat4::from_translation(self.center)
            * Mat4::from_mat3a(reflection_matrix(self.normal))
            * Mat4::from_translation(-self.center)
    }

    /// The frame its lights shine through.
    fn frame(&self, source: Entity) -> SpotLightFrame {
        SpotLightFrame {
            center: self.center,
            half_width: self.right() * (0.5 * self.width),
            half_height: self.up * (0.5 * self.height),
            source: Some(source),
        }
    }
}

/// The three mirrors: on the back wall, on the left wall, and one standing in
/// the room, turned towards it.
fn mirror_places() -> [MirrorPlace; 3] {
    [
        MirrorPlace {
            center: vec3(0.0, 1.5, -ROOM_HALF_WIDTH + 0.02),
            normal: Vec3::Z,
            up: Vec3::Y,
            width: 2.4,
            height: 1.6,
        },
        MirrorPlace {
            center: vec3(-ROOM_HALF_WIDTH + 0.02, 1.4, -1.2),
            normal: Vec3::X,
            up: Vec3::Y,
            width: 1.8,
            height: 1.5,
        },
        MirrorPlace {
            center: vec3(3.1, 1.15, -2.3),
            normal: vec3(-0.8, 0.0, 0.6).normalize(),
            up: Vec3::Y,
            width: 1.1,
            height: 1.7,
        },
    ]
}

/// The lamps, both under the ceiling: one fixed, aimed at the back mirror,
/// and one sweeping across the three mirrors.
#[derive(Component, Clone, Copy, PartialEq)]
enum Lamp {
    Fixed,
    Moving,
}

const FIXED_LAMP_POSITION: Vec3 = vec3(-0.5, ROOM_HEIGHT - 0.25, -2.4);
const MOVING_LAMP_POSITION: Vec3 = vec3(0.6, ROOM_HEIGHT - 0.25, 0.8);

/// The direction the moving lamp points to after `seconds` of its sweep.
fn moving_lamp_direction(seconds: f32) -> Vec3 {
    let yaw = -0.25 + 1.1 * ops::sin(0.35 * seconds);
    let pitch: f32 = -0.34;
    vec3(
        ops::sin(yaw) * ops::cos(pitch),
        ops::sin(pitch),
        -ops::cos(yaw) * ops::cos(pitch),
    )
}

/// A ball on a pole, standing in the fixed lamp's beam before the back
/// mirror: its shadow falls on the mirror, and so on what the mirror lights.
const BALL_POSITION: Vec3 = vec3(-0.25, 2.22, -3.7);
const BALL_RADIUS: f32 = 0.2;

/// A light a mirror sends back: the reflection of `lamp` in mirror `mirror`.
#[derive(Component)]
struct MirrorLight {
    lamp: Entity,
    mirror: usize,
}

/// A mirror's face, showing the image drawn by its camera.
#[derive(Component)]
struct MirrorFace(usize);

/// A mirror's camera: the main camera reflected in mirror `0`.
#[derive(Component)]
struct MirrorCamera(usize);

/// Whatever belongs to mirror `0` and is shown only while that mirror is:
/// its frame, its stand.
#[derive(Component)]
struct MirrorPart(usize);

#[derive(Component)]
struct MainCamera;

#[derive(Component)]
struct HelpText;

/// The fox, walking its circle.
#[derive(Component)]
struct Fox;

/// Which lamps are on.
#[derive(Clone, Copy, PartialEq)]
enum Lamps {
    Both,
    FixedOnly,
    MovingOnly,
}

/// How the lights the mirrors send back are made: with a [`SpotLightFrame`],
/// or, to compare, as plain spot lights at the lamps' reflections.
#[derive(Clone, Copy, PartialEq)]
enum MirrorLightKind {
    Framed,
    PlainWithShadows,
    PlainWithoutShadows,
}

/// What the user has chosen.
#[derive(Resource)]
struct Settings {
    mirror_light: bool,
    kind: MirrorLightKind,
    mirrors: usize,
    lamps: Lamps,
    moving_lamp_paused: bool,
    fox_paused: bool,
    /// How far along its sweep the moving lamp is, in seconds.
    moving_lamp_time: f32,
    /// How far along its circle the fox is, in seconds.
    fox_time: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mirror_light: true,
            kind: MirrorLightKind::Framed,
            mirrors: 3,
            lamps: Lamps::Both,
            moving_lamp_paused: false,
            fox_paused: false,
            moving_lamp_time: 0.0,
            fox_time: 0.0,
        }
    }
}

/// The image each mirror's camera draws into, one per mirror.
#[derive(Resource)]
struct MirrorImages(Vec<Handle<Image>>);

/// The material of a mirror's face: it shows its emissive texture at each
/// fragment's screen position, as in the `mirror` example.
#[derive(Clone, AsBindGroup, Asset, Reflect)]
struct ScreenSpaceTextureExtension {
    /// Unused: `ExtendedMaterial` needs at least one field.
    #[uniform(100)]
    dummy: f32,
}

impl MaterialExtension for ScreenSpaceTextureExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/screen_space_texture_material.wesl".into()
    }
}

type MirrorFaceMaterial = ExtendedMaterial<StandardMaterial, ScreenSpaceTextureExtension>;

fn main() {
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Bevy Mirror Light Example".into(),
            resolution: pictures::resolution(),
            present_mode: pictures::present_mode(),
            ..default()
        }),
        ..default()
    }))
    .add_plugins((
        MaterialPlugin::<MirrorFaceMaterial>::default(),
        FrameTimeDiagnosticsPlugin::default(),
    ))
    .insert_resource(GlobalAmbientLight {
        brightness: 15.0,
        ..default()
    })
    .init_resource::<Settings>()
    .add_systems(Startup, setup)
    .add_systems(
        Update,
        (
            change_settings,
            orbit_camera,
            switch_view,
            move_lamps,
            walk_fox,
            show_mirrors,
            update_mirror_lights,
            update_mirror_cameras,
            resize_mirror_images,
            update_help_text,
        )
            .chain(),
    )
    .add_systems(Update, play_fox_animation);
    pictures::add(&mut app);
    app.run();
}

fn setup(
    mut commands: Commands,
    windows: Query<&Window>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut face_materials: ResMut<Assets<MirrorFaceMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let (camera_transform, camera_projection) = view(1);
    commands.spawn((
        Camera3d::default(),
        Hdr,
        camera_transform,
        Projection::Perspective(camera_projection),
        RenderLayers::from_layers(&[0, MIRROR_FACE_LAYER]),
        MainCamera,
    ));

    spawn_room(&mut commands, &mut meshes, &mut materials);
    spawn_lamps(&mut commands, &mut meshes, &mut materials);

    commands.spawn((
        WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(FOX_ASSET_PATH))),
        Transform::from_translation(FOX_PATH_CENTER).with_scale(Vec3::splat(0.012)),
        Fox,
    ));

    // Each mirror: its face, its camera and the image it draws into, its frame.
    let window = windows.iter().next().expect("No window found");
    let size = uvec2(window.physical_width(), window.physical_height());
    let frame_material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.08, 0.08, 0.09),
        perceptual_roughness: 0.4,
        metallic: 0.6,
        ..default()
    });
    let mut mirror_images = Vec::new();
    for (index, mirror) in mirror_places().iter().enumerate() {
        let image = mirror_image(&mut images, size);
        mirror_images.push(image.clone());
        commands.spawn((
            Mesh3d(meshes.add(Plane3d::default().mesh().size(1.0, 1.0))),
            MeshMaterial3d(face_materials.add(ExtendedMaterial {
                base: StandardMaterial {
                    base_color: Color::BLACK,
                    emissive: Color::WHITE.into(),
                    emissive_texture: Some(image.clone()),
                    perceptual_roughness: 0.0,
                    metallic: 1.0,
                    ..default()
                },
                extension: ScreenSpaceTextureExtension { dummy: 0.0 },
            })),
            mirror.transform(),
            RenderLayers::layer(MIRROR_FACE_LAYER),
            MirrorFace(index),
        ));
        commands.spawn((
            Camera3d::default(),
            Camera {
                order: -1 - index as isize,
                // A reflection turns the winding of every face over.
                invert_culling: true,
                ..default()
            },
            // The reflection is kept as light, not as colors: the main
            // camera tone maps it once, with the rest of what it sees.
            Hdr,
            Tonemapping::None,
            DebandDither::Disabled,
            RenderTarget::Image(image.into()),
            Transform::default(),
            Projection::Perspective(PerspectiveProjection::default()),
            MirrorCamera(index),
        ));
        // A thin frame around the mirror, a little behind it.
        let frame_size = vec3(mirror.width + 0.12, mirror.height + 0.12, 0.04);
        let frame_rotation =
            Quat::from_mat3(&Mat3::from_cols(mirror.right(), mirror.up, mirror.normal));
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::from_size(frame_size))),
            MeshMaterial3d(frame_material.clone()),
            Transform::from_translation(mirror.center - mirror.normal * 0.025)
                .with_rotation(frame_rotation),
            MirrorPart(index),
        ));
    }
    // The standing mirror's foot.
    let standing = &mirror_places()[2];
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.6, 0.06, 0.4))),
        MeshMaterial3d(frame_material.clone()),
        Transform::from_translation(
            vec3(standing.center.x, 0.03, standing.center.z) - standing.normal * 0.1,
        )
        .with_rotation(Quat::from_mat3(&Mat3::from_cols(
            standing.right(),
            Vec3::Y,
            standing.normal,
        ))),
        MirrorPart(2),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(
            0.05,
            standing.center.y - 0.5 * standing.height,
            0.05,
        ))),
        MeshMaterial3d(frame_material),
        Transform::from_translation(
            vec3(
                standing.center.x,
                0.5 * (standing.center.y - 0.5 * standing.height),
                standing.center.z,
            ) - standing.normal * 0.05,
        ),
        MirrorPart(2),
    ));
    commands.insert_resource(MirrorImages(mirror_images));

    commands.spawn((
        Text::new(""),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            left: px(12),
            ..default()
        },
        HelpText,
    ));
}

/// The floor, the walls and the ceiling, and two things to cast shadows: a
/// ball on a pole, in the fixed lamp's beam, and a box.
fn spawn_room(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let wall = materials.add(StandardMaterial {
        base_color: Color::srgb(0.74, 0.73, 0.71),
        perceptual_roughness: 0.9,
        ..default()
    });
    let floor = materials.add(StandardMaterial {
        base_color: Color::srgb(0.48, 0.46, 0.44),
        perceptual_roughness: 0.8,
        ..default()
    });
    let w = ROOM_HALF_WIDTH;
    let h = ROOM_HEIGHT;
    let thickness = 0.2;
    // Floor and ceiling.
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(
            2.0 * w + 2.0 * thickness,
            thickness,
            2.0 * w + 2.0 * thickness,
        ))),
        MeshMaterial3d(floor),
        Transform::from_xyz(0.0, -0.5 * thickness, 0.0),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(
            2.0 * w + 2.0 * thickness,
            thickness,
            2.0 * w + 2.0 * thickness,
        ))),
        MeshMaterial3d(wall.clone()),
        Transform::from_xyz(0.0, h + 0.5 * thickness, 0.0),
    ));
    // The four walls.
    for (center, size) in [
        (
            vec3(0.0, 0.5 * h, -w - 0.5 * thickness),
            vec3(2.0 * w, h, thickness),
        ),
        (
            vec3(0.0, 0.5 * h, w + 0.5 * thickness),
            vec3(2.0 * w, h, thickness),
        ),
        (
            vec3(-w - 0.5 * thickness, 0.5 * h, 0.0),
            vec3(thickness, h, 2.0 * w),
        ),
        (
            vec3(w + 0.5 * thickness, 0.5 * h, 0.0),
            vec3(thickness, h, 2.0 * w),
        ),
    ] {
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::from_size(size))),
            MeshMaterial3d(wall.clone()),
            Transform::from_translation(center),
        ));
    }

    let stone = materials.add(StandardMaterial {
        base_color: Color::srgb(0.62, 0.55, 0.48),
        perceptual_roughness: 0.7,
        ..default()
    });
    let pole_height = BALL_POSITION.y - BALL_RADIUS;
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.035, pole_height))),
        MeshMaterial3d(stone.clone()),
        Transform::from_xyz(BALL_POSITION.x, 0.5 * pole_height, BALL_POSITION.z),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(BALL_RADIUS).mesh().uv(32, 18))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.75, 0.2, 0.15),
            perceptual_roughness: 0.4,
            ..default()
        })),
        Transform::from_translation(BALL_POSITION),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.6, 0.6, 0.6))),
        MeshMaterial3d(stone),
        Transform::from_xyz(-2.4, 0.3, 0.2).with_rotation(Quat::from_rotation_y(0.5)),
    ));
}

/// The two lamps, each hanging from the ceiling, and for each lamp a light
/// per mirror, the light that mirror sends back.
fn spawn_lamps(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let housing = materials.add(StandardMaterial {
        base_color: Color::srgb(0.1, 0.1, 0.11),
        perceptual_roughness: 0.5,
        ..default()
    });
    let lens = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        emissive: LinearRgba::rgb(40.0, 36.0, 30.0),
        ..default()
    });
    let back_mirror = mirror_places()[0].center;
    for (lamp, position, direction, color, intensity, outer_angle) in [
        (
            Lamp::Fixed,
            FIXED_LAMP_POSITION,
            (back_mirror - FIXED_LAMP_POSITION).normalize(),
            Color::srgb(1.0, 0.9, 0.75),
            2_500_000.0,
            0.5,
        ),
        (
            Lamp::Moving,
            MOVING_LAMP_POSITION,
            moving_lamp_direction(0.0),
            Color::srgb(0.75, 0.85, 1.0),
            2_000_000.0,
            0.35,
        ),
    ] {
        let lamp_entity = commands
            .spawn((
                SpotLight {
                    color,
                    intensity,
                    range: 25.0,
                    inner_angle: 0.8 * outer_angle,
                    outer_angle,
                    shadow_maps_enabled: true,
                    ..default()
                },
                Transform::from_translation(position).looking_to(direction, Vec3::Y),
                lamp,
            ))
            .with_children(|lamp_head| {
                // The lamp's housing, along its beam, and its lens.
                lamp_head.spawn((
                    Mesh3d(meshes.add(Cylinder::new(0.09, 0.22))),
                    MeshMaterial3d(housing.clone()),
                    Transform::from_xyz(0.0, 0.0, 0.11)
                        .with_rotation(Quat::from_rotation_x(FRAC_PI_2)),
                    bevy::light::NotShadowCaster,
                ));
                lamp_head.spawn((
                    Mesh3d(meshes.add(Circle::new(0.08))),
                    MeshMaterial3d(lens.clone()),
                    Transform::from_xyz(0.0, 0.0, -0.001).with_rotation(Quat::from_rotation_y(PI)),
                    bevy::light::NotShadowCaster,
                ));
            })
            .id();
        // Its rod, from the ceiling down to the lamp.
        let rod = ROOM_HEIGHT - position.y;
        commands.spawn((
            Mesh3d(meshes.add(Cylinder::new(0.02, rod))),
            MeshMaterial3d(housing.clone()),
            Transform::from_xyz(position.x, position.y + 0.5 * rod, position.z),
            bevy::light::NotShadowCaster,
        ));
        for mirror in 0..mirror_places().len() {
            commands.spawn((
                SpotLight::default(),
                Transform::default(),
                Visibility::Hidden,
                MirrorLight {
                    lamp: lamp_entity,
                    mirror,
                },
            ));
        }
    }
}

/// The image a mirror's camera draws into, the size of the window.
fn mirror_image(images: &mut Assets<Image>, size: UVec2) -> Handle<Image> {
    images.add(Image::new_target_texture(
        size.x,
        size.y,
        TextureFormat::Rgba16Float,
        None,
    ))
}

/// The main camera's transform and projection at viewpoint `index`.
fn view(index: usize) -> (Transform, PerspectiveProjection) {
    let (eye, target) = match index {
        // Before the back mirror, the floor it lights.
        2 => (vec3(2.8, 1.8, 0.6), vec3(0.1, 0.3, -2.9)),
        // From the side: the ball in the lamp's beam, its shadow on the
        // mirror and in what the mirror lights.
        3 => (vec3(-3.6, 1.6, 0.4), vec3(0.3, 1.0, -3.4)),
        // The whole room.
        _ => (vec3(4.2, 2.6, 4.4), vec3(-0.6, 0.6, -2.0)),
    };
    (
        Transform::from_translation(eye).looking_at(target, Vec3::Y),
        PerspectiveProjection::default(),
    )
}

fn change_settings(keys: Res<ButtonInput<KeyCode>>, mut settings: ResMut<Settings>) {
    if keys.just_pressed(KeyCode::Space) {
        settings.mirror_light = !settings.mirror_light;
    }
    if keys.just_pressed(KeyCode::KeyT) {
        settings.kind = match settings.kind {
            MirrorLightKind::Framed => MirrorLightKind::PlainWithShadows,
            MirrorLightKind::PlainWithShadows => MirrorLightKind::PlainWithoutShadows,
            MirrorLightKind::PlainWithoutShadows => MirrorLightKind::Framed,
        };
    }
    if keys.just_pressed(KeyCode::KeyM) {
        settings.mirrors = settings.mirrors % 3 + 1;
    }
    if keys.just_pressed(KeyCode::KeyL) {
        settings.lamps = match settings.lamps {
            Lamps::Both => Lamps::FixedOnly,
            Lamps::FixedOnly => Lamps::MovingOnly,
            Lamps::MovingOnly => Lamps::Both,
        };
    }
    if keys.just_pressed(KeyCode::KeyP) {
        settings.moving_lamp_paused = !settings.moving_lamp_paused;
    }
    if keys.just_pressed(KeyCode::KeyF) {
        settings.fox_paused = !settings.fox_paused;
    }
}

fn switch_view(
    keys: Res<ButtonInput<KeyCode>>,
    mut cameras: Query<&mut Transform, With<MainCamera>>,
) {
    for (key, index) in [
        (KeyCode::Digit1, 1),
        (KeyCode::Digit2, 2),
        (KeyCode::Digit3, 3),
    ] {
        if keys.just_pressed(key) {
            for mut transform in &mut cameras {
                *transform = view(index).0;
            }
        }
    }
}

/// Orbits the main camera around [`ORBIT_TARGET`] while the left mouse button
/// is down.
fn orbit_camera(
    mut cameras: Query<&mut Transform, With<MainCamera>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
) {
    if !buttons.pressed(MouseButton::Left) || motion.delta == Vec2::ZERO {
        return;
    }
    for mut transform in &mut cameras {
        let distance = transform.translation.distance(ORBIT_TARGET);
        let (yaw, pitch, _) = transform.rotation.to_euler(EulerRot::YXZ);
        let yaw = yaw - motion.delta.x * 0.004;
        let pitch = (pitch - motion.delta.y * 0.003).clamp(-1.2, 0.6);
        transform.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
        transform.translation = ORBIT_TARGET - transform.forward() * distance;
        // Stay inside the room.
        transform.translation = transform
            .translation
            .clamp(vec3(-4.6, 0.3, -4.6), vec3(4.6, ROOM_HEIGHT - 0.3, 4.6));
    }
}

/// Turns the lamps on or off as chosen, and sweeps the moving lamp.
fn move_lamps(
    time: Res<Time>,
    mut settings: ResMut<Settings>,
    mut lamps: Query<(&Lamp, &mut Transform, &mut Visibility)>,
) {
    if !settings.moving_lamp_paused {
        settings.moving_lamp_time += time.delta_secs();
    }
    for (lamp, mut transform, mut visibility) in &mut lamps {
        let on = match settings.lamps {
            Lamps::Both => true,
            Lamps::FixedOnly => *lamp == Lamp::Fixed,
            Lamps::MovingOnly => *lamp == Lamp::Moving,
        };
        visibility.set_if_neq(if on {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if *lamp == Lamp::Moving {
            transform.look_to(moving_lamp_direction(settings.moving_lamp_time), Vec3::Y);
        }
    }
}

/// Walks the fox around its circle.
fn walk_fox(
    time: Res<Time>,
    mut settings: ResMut<Settings>,
    mut foxes: Query<&mut Transform, With<Fox>>,
) {
    if !settings.fox_paused {
        settings.fox_time += time.delta_secs();
    }
    let angle = settings.fox_time * FOX_SPEED / FOX_PATH_RADIUS;
    for mut transform in &mut foxes {
        transform.translation =
            FOX_PATH_CENTER + vec3(ops::cos(angle), 0.0, ops::sin(angle)) * FOX_PATH_RADIUS;
        // Facing along the circle.
        transform.rotation = Quat::from_rotation_y(-angle);
    }
}

/// Shows the mirrors chosen and hides the others, with their cameras.
fn show_mirrors(
    settings: Res<Settings>,
    mut faces: Query<(&MirrorFace, &mut Visibility), Without<MirrorPart>>,
    mut parts: Query<(&MirrorPart, &mut Visibility), Without<MirrorFace>>,
    mut cameras: Query<(&MirrorCamera, &mut Camera)>,
) {
    for (MirrorFace(index), mut visibility) in &mut faces {
        let shown = *index < settings.mirrors;
        visibility.set_if_neq(if shown {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    for (MirrorPart(index), mut visibility) in &mut parts {
        let shown = *index < settings.mirrors;
        visibility.set_if_neq(if shown {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    for (MirrorCamera(index), mut camera) in &mut cameras {
        let active = *index < settings.mirrors;
        if camera.is_active != active {
            camera.is_active = active;
        }
    }
}

/// Places each light a mirror sends back at its lamp's reflection in that
/// mirror, with the lamp's beam reflected, and keeps it to the mirror's frame.
fn update_mirror_lights(
    settings: Res<Settings>,
    lamps: Query<(&SpotLight, &GlobalTransform, &Visibility), (With<Lamp>, Without<MirrorLight>)>,
    mut mirror_lights: Query<(
        Entity,
        &MirrorLight,
        &mut SpotLight,
        &mut Transform,
        &mut Visibility,
    )>,
    mut commands: Commands,
) {
    let mirrors = mirror_places();
    for (entity, mirror_light, mut light, mut transform, mut visibility) in &mut mirror_lights {
        let mirror = &mirrors[mirror_light.mirror];
        let Ok((lamp, lamp_transform, lamp_visibility)) = lamps.get(mirror_light.lamp) else {
            continue;
        };
        let lamp_position = lamp_transform.translation();
        // A mirror sends back nothing of a lamp behind it.
        let in_front = mirror.normal.dot(lamp_position - mirror.center) > 0.0;
        let on = settings.mirror_light
            && mirror_light.mirror < settings.mirrors
            && *lamp_visibility != Visibility::Hidden
            && in_front;
        visibility.set_if_neq(if on {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if !on {
            continue;
        }

        // The lamp's reflection: its place and its beam's direction mirrored.
        let reflection = mirror.reflection();
        let position = reflection.transform_point3(lamp_position);
        let direction = reflection.transform_vector3(lamp_transform.forward().as_vec3());
        let up = if direction.y.abs() > 0.99 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        *transform = Transform::from_translation(position).looking_to(direction, up);

        *light = SpotLight {
            intensity: lamp.intensity * MIRROR_REFLECTANCE,
            shadow_maps_enabled: settings.kind != MirrorLightKind::PlainWithoutShadows,
            ..*lamp
        };
        if settings.kind == MirrorLightKind::Framed {
            commands
                .entity(entity)
                .insert(mirror.frame(mirror_light.lamp));
        } else {
            commands.entity(entity).remove::<SpotLightFrame>();
        }
    }
}

/// Places each mirror's camera at the main camera's reflection in that
/// mirror, its near plane on the mirror, as in the `mirror` example.
fn update_mirror_cameras(
    main_cameras: Query<(&Transform, &Projection), (With<MainCamera>, Without<MirrorCamera>)>,
    mut mirror_cameras: Query<
        (&MirrorCamera, &mut Transform, &mut Projection),
        Without<MainCamera>,
    >,
) {
    let Some((main_transform, Projection::Perspective(main_projection))) =
        main_cameras.iter().next()
    else {
        return;
    };
    let mirrors = mirror_places();
    for (MirrorCamera(index), mut transform, mut projection) in &mut mirror_cameras {
        let mirror = &mirrors[*index];
        *transform = Transform::from_matrix(mirror.reflection() * main_transform.to_matrix());
        // The near plane on the mirror: its normal pointing away from the
        // room, in the main camera's view space, and its distance.
        let distance = InfinitePlane3d::new(mirror.normal).signed_distance(
            Isometry3d::IDENTITY,
            mirror.center - main_transform.translation,
        );
        let view_from_world = main_transform.compute_affine().matrix3.inverse();
        let normal = (view_from_world * -mirror.normal).normalize();
        *projection = Projection::Perspective(PerspectiveProjection {
            near_clip_plane: normal.extend(distance),
            ..main_projection.clone()
        });
    }
}

/// Gives each mirror an image the window's new size when it changes.
fn resize_mirror_images(
    windows: Query<&Window>,
    mut resized: MessageReader<WindowResized>,
    mut images: ResMut<Assets<Image>>,
    mut mirror_images: ResMut<MirrorImages>,
    mut cameras: Query<(&MirrorCamera, &mut RenderTarget)>,
    faces: Query<(&MirrorFace, &MeshMaterial3d<MirrorFaceMaterial>)>,
    mut face_materials: ResMut<Assets<MirrorFaceMaterial>>,
) {
    let Some(message) = resized.read().last() else {
        return;
    };
    let Ok(window) = windows.get(message.window) else {
        return;
    };
    let size = uvec2(window.physical_width(), window.physical_height());
    if size.x == 0 || size.y == 0 {
        return;
    }
    for image in mirror_images.0.iter_mut() {
        images.remove(image.id());
        *image = mirror_image(&mut images, size);
    }
    for (MirrorCamera(index), mut target) in &mut cameras {
        *target = RenderTarget::Image(mirror_images.0[*index].clone().into());
    }
    for (MirrorFace(index), material) in &faces {
        if let Some(mut material) = face_materials.get_mut(&material.0) {
            material.base.emissive_texture = Some(mirror_images.0[*index].clone());
        }
    }
}

/// Plays the fox's walk.
fn play_fox_animation(
    mut commands: Commands,
    mut players: Query<(Entity, &mut AnimationPlayer), Without<BlendGraphHandle>>,
    asset_server: Res<AssetServer>,
    mut blend_graphs: ResMut<Assets<BlendGraph>>,
) {
    if players.is_empty() {
        return;
    }
    // The fox's clips: 0 survey, 1 walk, 2 run.
    let walk = asset_server.load(GltfAssetLabel::Animation(1).from_asset(FOX_ASSET_PATH));
    let (graph, node) = BlendGraph::from_clip(walk);
    let graph = blend_graphs.add(graph);
    for (entity, mut player) in &mut players {
        commands
            .entity(entity)
            .insert(BlendGraphHandle(graph.clone()));
        player.play(node).repeat();
    }
}

fn update_help_text(
    settings: Res<Settings>,
    diagnostics: Res<DiagnosticsStore>,
    mirror_lights: Query<&Visibility, With<MirrorLight>>,
    mut texts: Query<&mut Text, With<HelpText>>,
) {
    let shining = mirror_lights
        .iter()
        .filter(|visibility| **visibility != Visibility::Hidden)
        .count();
    let frame_time = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|frame_time| frame_time.smoothed())
        .unwrap_or(0.0);
    let on_off = |on: bool| if on { "on" } else { "off" };
    let kind = match settings.kind {
        MirrorLightKind::Framed => "through its frame (SpotLightFrame)",
        MirrorLightKind::PlainWithShadows => "a plain spot light, with shadows",
        MirrorLightKind::PlainWithoutShadows => "a plain spot light, without shadows",
    };
    let lamps = match settings.lamps {
        Lamps::Both => "both",
        Lamps::FixedOnly => "the fixed one",
        Lamps::MovingOnly => "the moving one",
    };
    for mut text in &mut texts {
        text.0 = format!(
            "(Space) Mirrors' light: {} ({} lights sent back)\n\
             (T) Each: {}\n\
             (M) Mirrors: {}\n\
             (L) Lamps: {}\n\
             (P) Moving lamp: {}\n\
             (F) Fox: {}\n\
             (1-3) Viewpoints, drag to orbit\n\
             Frame: {:.2} ms",
            on_off(settings.mirror_light),
            shining,
            kind,
            settings.mirrors,
            lamps,
            if settings.moving_lamp_paused {
                "paused"
            } else {
                "moving"
            },
            if settings.fox_paused {
                "paused"
            } else {
                "walking"
            },
            frame_time,
        );
    }
}

/// For the issue's pictures and timings, not part of the example: with
/// `MIRROR_LIGHT_PICTURES=<folder>`, the example goes through a list of
/// settings, takes a picture of each into that folder and prints the GPU
/// passes' times, then films the moving lamp's sweep frame by frame, and
/// quits. With `MIRROR_LIGHT_TIMING` too, it only times the mirrors' light,
/// off and on in turn, five rounds, without waiting for the screen.
/// `MIRROR_LIGHT_SIZE=<width>x<height>` sets the window's size.
mod pictures {
    use super::*;
    use bevy::window::{PresentMode, WindowResolution};

    /// One picture: the settings and the viewpoint.
    struct Step {
        name: String,
        view: usize,
        mirror_light: bool,
        kind: MirrorLightKind,
        mirrors: usize,
        lamps: Lamps,
        moving_lamp_time: f32,
        fox_time: f32,
    }

    fn step(
        name: &str,
        view: usize,
        mirror_light: bool,
        mirrors: usize,
        lamps: Lamps,
        moving_lamp_time: f32,
        fox_time: f32,
    ) -> Step {
        Step {
            name: name.to_string(),
            view,
            mirror_light,
            kind: MirrorLightKind::Framed,
            mirrors,
            lamps,
            moving_lamp_time,
            fox_time,
        }
    }

    /// The same with plain spot lights at the lamps' reflections.
    fn plain(name: &str, kind: MirrorLightKind) -> Step {
        Step {
            kind,
            ..step(name, 2, true, 1, Lamps::FixedOnly, 0.0, 5.9)
        }
    }

    /// The timing: each number of mirrors, their light off then on, five
    /// rounds, so that the GPU's clocks drifting over the run weigh alike on
    /// both.
    fn timing_steps() -> Vec<Step> {
        let mut steps = Vec::new();
        for round in 1..=5 {
            for mirrors in 1..=3 {
                // Off; plain shadowed spot lights at the lamps' reflections,
                // the cost of as many lights without the frame; framed.
                for (way, on, kind) in [
                    ("off", false, MirrorLightKind::Framed),
                    ("plain", true, MirrorLightKind::PlainWithShadows),
                    ("framed", true, MirrorLightKind::Framed),
                ] {
                    let name = format!("round_{round}_mirrors_{mirrors}_{way}");
                    steps.push(Step {
                        kind,
                        ..step(&name, 1, on, mirrors, Lamps::Both, 1.2, 4.0)
                    });
                }
            }
        }
        steps
    }

    fn picture_steps() -> Vec<Step> {
        vec![
            step("1_overview_bevy_today", 1, false, 3, Lamps::Both, 1.2, 2.0),
            step("1_overview_mirror_light", 1, true, 3, Lamps::Both, 1.2, 2.0),
            step(
                "2_floor_bevy_today",
                2,
                false,
                1,
                Lamps::FixedOnly,
                0.0,
                5.9,
            ),
            step(
                "2_floor_mirror_light",
                2,
                true,
                1,
                Lamps::FixedOnly,
                0.0,
                5.9,
            ),
            plain(
                "2_floor_plain_spot_light_with_shadows",
                MirrorLightKind::PlainWithShadows,
            ),
            plain(
                "2_floor_plain_spot_light_without_shadows",
                MirrorLightKind::PlainWithoutShadows,
            ),
            step("3_ball_bevy_today", 3, false, 1, Lamps::FixedOnly, 0.0, 2.0),
            step(
                "3_ball_mirror_light",
                3,
                true,
                1,
                Lamps::FixedOnly,
                0.0,
                2.0,
            ),
            // The cost: each number of mirrors, their light off then on.
            step("cost_1_mirror_off", 1, false, 1, Lamps::Both, 1.2, 4.0),
            step("cost_1_mirror_on", 1, true, 1, Lamps::Both, 1.2, 4.0),
            step("cost_2_mirrors_off", 1, false, 2, Lamps::Both, 1.2, 4.0),
            step("cost_2_mirrors_on", 1, true, 2, Lamps::Both, 1.2, 4.0),
            step("cost_3_mirrors_off", 1, false, 3, Lamps::Both, 1.2, 4.0),
            step("cost_3_mirrors_on", 1, true, 3, Lamps::Both, 1.2, 4.0),
        ]
    }

    /// The film after the pictures: the moving lamp's whole sweep, with the
    /// mirrors' light, `FILM_STEP` seconds of the sweep a picture.
    const FILM_FRAMES: u32 = 360;
    const FILM_STEP: f32 = 0.05;

    /// Frames to wait before each picture (more before the first, while the
    /// pipelines are made), and to measure after it.
    const WARM_UP: u32 = 90;
    const FIRST_WARM_UP: u32 = 600;
    const MEASURED: u32 = 240;

    #[derive(Resource)]
    struct Run {
        folder: String,
        steps: Vec<Step>,
        step: usize,
        frame: u32,
        /// Each GPU pass's times over the measured frames, in ms, and when
        /// its last measure was taken, to take each measure once.
        gpu: Vec<(String, Vec<f64>, Option<std::time::Instant>)>,
        frame_times: Vec<f64>,
        /// `MIRROR_LIGHT_QUICK`: the pictures only, a few frames measured, no
        /// film.
        quick: bool,
        /// `MIRROR_LIGHT_TIMING`: the timing steps, no pictures, no film.
        timing: bool,
    }

    impl Run {
        fn warm_up(&self) -> u32 {
            if self.step == 0 {
                FIRST_WARM_UP
            } else {
                WARM_UP
            }
        }

        fn measured(&self) -> u32 {
            if self.quick {
                20
            } else {
                MEASURED
            }
        }
    }

    pub(super) fn resolution() -> WindowResolution {
        let size = std::env::var("MIRROR_LIGHT_SIZE").ok().and_then(|size| {
            let (width, height) = size.split_once('x')?;
            Some((width.parse::<u32>().ok()?, height.parse::<u32>().ok()?))
        });
        let (width, height) = size.unwrap_or((1280, 720));
        WindowResolution::new(width, height)
    }

    /// Timing, frames are not held back to the screen's rate: the GPU works
    /// without a pause, its clocks steadier.
    pub(super) fn present_mode() -> PresentMode {
        if std::env::var("MIRROR_LIGHT_TIMING").is_ok() {
            PresentMode::AutoNoVsync
        } else {
            PresentMode::default()
        }
    }

    pub(super) fn add(app: &mut App) {
        let Ok(folder) = std::env::var("MIRROR_LIGHT_PICTURES") else {
            return;
        };
        let _ = std::fs::create_dir_all(format!("{folder}/film"));
        let timing = std::env::var("MIRROR_LIGHT_TIMING").is_ok();
        app.add_plugins(RenderDiagnosticsPlugin)
            .insert_resource(Run {
                folder,
                steps: if timing {
                    timing_steps()
                } else {
                    picture_steps()
                },
                step: 0,
                frame: 0,
                gpu: Vec::new(),
                frame_times: Vec::new(),
                quick: std::env::var("MIRROR_LIGHT_QUICK").is_ok(),
                timing,
            })
            .add_systems(First, apply_step)
            .add_systems(Last, (hide_help, record));
    }

    /// The pictures without the help text.
    fn hide_help(mut texts: Query<&mut Visibility, With<HelpText>>) {
        for mut visibility in &mut texts {
            visibility.set_if_neq(Visibility::Hidden);
        }
    }

    /// Holds the settings of the current step, whatever the clock says; in
    /// the film, a step of the sweep every third frame.
    fn apply_step(
        run: Res<Run>,
        mut settings: ResMut<Settings>,
        mut cameras: Query<&mut Transform, With<MainCamera>>,
    ) {
        settings.moving_lamp_paused = true;
        settings.fox_paused = true;
        let Some(step) = run.steps.get(run.step) else {
            // The film.
            let picture = (run.frame / 3) as f32;
            settings.mirror_light = true;
            settings.kind = MirrorLightKind::Framed;
            settings.mirrors = 3;
            settings.lamps = Lamps::Both;
            settings.moving_lamp_time = picture * FILM_STEP;
            settings.fox_time = picture * FILM_STEP;
            for mut transform in &mut cameras {
                *transform = view(1).0;
            }
            return;
        };
        settings.mirror_light = step.mirror_light;
        settings.kind = step.kind;
        settings.mirrors = step.mirrors;
        settings.lamps = step.lamps;
        settings.moving_lamp_time = step.moving_lamp_time;
        settings.fox_time = step.fox_time;
        for mut transform in &mut cameras {
            *transform = view(step.view).0;
        }
    }

    fn record(
        mut commands: Commands,
        mut run: ResMut<Run>,
        store: Res<DiagnosticsStore>,
        time: Res<Time<Real>>,
        mut exit: MessageWriter<AppExit>,
    ) {
        let Some(step) = run.steps.get(run.step) else {
            if run.quick || run.timing {
                exit.write(AppExit::Success);
                return;
            }
            // The film: a picture of each step of the sweep, on its third
            // frame, once the shadow maps have caught up.
            if run.frame % 3 == 2 {
                let path = format!("{}/film/{:04}.png", run.folder, run.frame / 3);
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(save_to_disk(path));
            }
            run.frame += 1;
            // A few frames more for the last pictures to be written.
            if run.frame >= 3 * FILM_FRAMES + 30 {
                exit.write(AppExit::Success);
            }
            return;
        };
        let name = step.name.clone();
        run.frame += 1;
        let warm_up = run.warm_up();
        if run.frame == warm_up && !run.timing {
            let path = format!("{}/{}.png", run.folder, name);
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }
        if run.frame > warm_up + 10 {
            run.frame_times.push(time.delta_secs_f64() * 1000.0);
            for diagnostic in store.iter() {
                let path = diagnostic.path().as_str();
                if !path.ends_with("/elapsed_gpu") {
                    continue;
                }
                let Some(measurement) = diagnostic.measurement() else {
                    continue;
                };
                match run.gpu.iter_mut().find(|(p, _, _)| p == path) {
                    Some((_, values, last)) => {
                        if *last != Some(measurement.time) {
                            values.push(measurement.value);
                            *last = Some(measurement.time);
                        }
                    }
                    None => run.gpu.push((
                        path.to_string(),
                        vec![measurement.value],
                        Some(measurement.time),
                    )),
                }
            }
        }
        if run.frame >= warm_up + 10 + run.measured() {
            let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len().max(1) as f64;
            println!("RESULT {} frame {:.3} ms", name, mean(&run.frame_times));
            let mut passes: Vec<_> = run
                .gpu
                .iter()
                .map(|(p, v, _)| (p.clone(), mean(v)))
                .collect();
            passes.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (path, value) in passes {
                println!("  {path} {value:.4} ms");
            }
            run.step += 1;
            run.frame = 0;
            run.gpu.clear();
            run.frame_times.clear();
        }
    }
}
