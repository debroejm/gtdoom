use async_trait::async_trait;
use educe::Educe;
use gtether::Engine;
use gtether::app::Application;
use gtether::console::Console;
use gtether::console::command::{Command, CommandError, CommandRegistry, CommandTree, ParamCountCheck};
use gtether::console::gui::{BackgroundImage, ConsoleGui, ConsoleGuiBackground};
use gtether::console::log::ConsoleLog;
use gtether::gui::input::{InputDelegateEvent, InputStateLayer, KeyCode, MouseButton, MouseScrollDelta};
use gtether::gui::window::winit::{CreateWindowInfo, WindowAttributes, WindowHandle, WinitDriver};
use gtether::net::driver::NoNetDriver;
use gtether::render::font::glyph::GlyphFontLoader;
use gtether::render::font::sheet::{FontSheetLoader, UnicodeFontSheetMap};
use gtether::render::render_pass::EngineRenderPassBuilder;
use gtether::render::uniform::Uniform;
use gtether::resource::manager::ResourceManager;
use gtether::resource::source::fs::ResourceSourceFilesHandle;
use gtether::util::tick_loop::{TickLoopBuilder, TickLoopHandle};
use gtether::worker::WorkerPool;
use parking_lot::{Mutex, RwLock};
use parry3d::na::{Isometry3, Point3, Translation3};
use std::sync::Arc;
use tracing::info;
use vulkano::device::{DeviceExtensions, Features};
use vulkano::format::Format;
use vulkano::image::SampleCount;
use vulkano::render_pass::{AttachmentDescription, AttachmentLoadOp, AttachmentStoreOp};

use crate::WorkerPriority;
use crate::render::camera::{Camera, VP};
use crate::resource::lump::{AddSourceCommand, ListSourcesCommand, LumpFile, MoveSourceCommand, RemoveSourceCommand};
use crate::resource::map::model::MapRenderer;
use crate::resource::map::model::MapModel;
use crate::resource::patch::PatchViewLoader;

#[derive(Debug)]
pub struct DebugConfig {
    pub wireframe: bool,
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            wireframe: false,
        }
    }
}

#[derive(Educe)]
#[educe(Debug)]
struct DebugConfigWireframeCommand {
    debug_config: Arc<RwLock<DebugConfig>>,
}

#[async_trait]
impl Command for DebugConfigWireframeCommand {
    async fn handle(&self, parameters: &[String]) -> Result<(), CommandError> {
        ParamCountCheck::OneOf(vec![
            ParamCountCheck::Equal(0),
            ParamCountCheck::Equal(1),
        ]).check(parameters.len() as u32)?;

        match parameters.first().map(String::as_str) {
            None | Some("toggle") => {
                let mut debug_config = self.debug_config.write();
                debug_config.wireframe = !debug_config.wireframe;
                info!(wireframe = ?debug_config.wireframe, "Toggled DEBUG option");
            },
            Some("on") => {
                let mut debug_config = self.debug_config.write();
                debug_config.wireframe = true;
                info!(wireframe = ?debug_config.wireframe, "Set DEBUG option");
            },
            Some("off") => {
                let mut debug_config = self.debug_config.write();
                debug_config.wireframe = false;
                info!(wireframe = ?debug_config.wireframe, "Set DEBUG option");
            },
            Some(val) => return Err(CommandError::InvalidParameter(val.to_string())),
        }

        Ok(())
    }
}

#[derive(Educe)]
#[educe(Debug)]
struct ChangeMapCommand {
    window: WindowHandle,
    #[educe(Debug(ignore))]
    resources: Arc<ResourceManager>,
    #[educe(Debug(ignore))]
    debug_config: Arc<RwLock<DebugConfig>>,
    #[educe(Debug(ignore))]
    console_gui: Arc<ConsoleGui>,
    #[educe(Debug(ignore))]
    camera: Arc<Uniform<VP, Camera>>,
}

#[async_trait]
impl Command for ChangeMapCommand {
    async fn handle(&self, parameters: &[String]) -> Result<(), CommandError> {
        ParamCountCheck::Equal(1).check(parameters.len() as u32)?;

        let map_name = parameters[0].as_str();
        let map_model = self.resources.get_with_loader(
            map_name,
            MapModel::loader(self.window.renderer().clone()),
        ).await.map_err(|e| CommandError::CommandFailure(Box::new(e)))?;
        info!(?map_name, "Loaded map");

        let renderer_camera = self.camera.clone();
        {
            let mut lock = renderer_camera.write();
            lock.view_mut().set_eye(glm::vec3(-500.0, -500.0, 1000.0));
            lock.view_mut().set_target(glm::vec3(0.0, 0.0, 0.0));
        }

        let debug_config = self.debug_config.clone();
        let render_pass = EngineRenderPassBuilder::new(self.window.renderer().clone())
            .attachment("depth", AttachmentDescription {
                format: Format::D16_UNORM,
                samples: SampleCount::Sample1,
                load_op: AttachmentLoadOp::Clear,
                store_op: AttachmentStoreOp::DontCare,
                ..Default::default()
            }, Some(1.0))
            .final_color_attachment("color", [0.0, 0.0, 0.0, 1.0]).unwrap()
            .begin_subpass()
            .depth_stencil_attachment("depth")
            .color_attachment("color")
            .handler(move |renderer, subpass| MapRenderer::new(
                debug_config,
                renderer_camera,
                map_model,
                renderer,
                subpass.clone(),
            ).unwrap())
            .end_subpass()
            .begin_subpass()
            .color_attachment("color")
            .handler(self.console_gui.bootstrap_renderer())
            .end_subpass()
            .build().unwrap();
        self.window.renderer().set_render_pass(render_pass);

        Ok(())
    }
}

pub struct GtdoomClient {
    lump_files: ResourceSourceFilesHandle<LumpFile>,
    console: Arc<Console>,
    input_join_handle: Mutex<Option<TickLoopHandle>>,
}

impl GtdoomClient {
    pub fn new(
        workers: &WorkerPool<WorkerPriority>,
        lump_files: ResourceSourceFilesHandle<LumpFile>,
    ) -> Self {
        let console = Arc::new(Console::builder()
            .log(ConsoleLog::new(1000))
            .worker_config(WorkerPriority::Secondary, workers)
            .build());

        Self {
            lump_files,
            console,
            input_join_handle: Mutex::new(None),
        }
    }

    #[inline]
    pub fn console(&self) -> &Arc<Console> {
        &self.console
    }
}

#[async_trait(?Send)]
impl Application for GtdoomClient {
    type ApplicationDriver = WinitDriver;
    type NetworkingDriver = NoNetDriver;

    async fn init(&self, engine: &Arc<Engine<Self>>) {
        let window = engine.window_manager().create_window(CreateWindowInfo {
            attributes: WindowAttributes::default()
                .with_title("GTDoom"),
            device_extensions: DeviceExtensions {
                khr_fragment_shader_barycentric: true,
                ..Default::default()
            },
            device_features: Features {
                // These are used for texture array sizes determined at runtime
                runtime_descriptor_array: true,
                shader_sampled_image_array_non_uniform_indexing: true,
                fragment_shader_barycentric: true,
                ..Default::default()
            },
            ..Default::default()
        }).await;

        let (titlepic, console_font) = async {
            let titlepic = engine.resources().get_with_loader(
                "TITLEPIC",
                PatchViewLoader::new(window.renderer().clone()),
            );
            let console_font = engine.resources().get_with_loader(
                "console_font",
                FontSheetLoader::new(
                    GlyphFontLoader::new(window.renderer().clone()),
                    window.renderer().clone(),
                    64.0,
                    Arc::new(UnicodeFontSheetMap::basic_latin()),
                )
            );

            (
                titlepic.await.unwrap(),
                console_font.await.unwrap(),
            )
        }.await;

        let camera = Camera::new_uniform(
            window.renderer(),
            glm::vec3(-500.0, -500.0, 1000.0),
            glm::vec3(0.0, 0.0, 0.0),
        ).unwrap();
        let input_camera = camera.clone();

        let console_gui = ConsoleGui::builder(self.console.clone())
            .window(&window)
            .font_sheet(console_font)
            .background(ConsoleGuiBackground::Image(BackgroundImage::from_image(titlepic.clone())))
            .build().unwrap();

        let render_pass = EngineRenderPassBuilder::new(window.renderer().clone())
            .final_color_attachment("color", [0.0, 0.0, 0.0, 1.0]).unwrap()
            .begin_subpass()
                .color_attachment("color")
                .handler(console_gui.bootstrap_renderer())
            .end_subpass()
            .build().unwrap();
        window.renderer().set_render_pass(render_pass);

        let input = window.input_state().create_delegate();

        let mut input_join_handle = self.input_join_handle.lock();
        input_join_handle.take();
        *input_join_handle = Some(TickLoopBuilder::new()
            .name("camera-control")
            .tick_rate(60)
            .init(|| Ok::<(), ()>(()))
            .tick(move |_, delta| {
                let speed = 512.0;
                let rotate_speed = 0.005;
                let distance = delta.as_secs_f32() * speed;

                let mut view = input_camera.read().view().clone();

                let mut orient = view.orient();
                let mut right = view.right();

                // Only move on the X/Y plane
                orient.z = 0.0;
                right.z = 0.0;
                let orient = orient.normalize();
                let right = right.normalize();

                for event in input.events() {
                    match event {
                        InputDelegateEvent::MouseWheel(event) => {
                            let diff = match event.delta {
                                MouseScrollDelta::LineDelta(_, vert) => -100.0 * vert,
                                MouseScrollDelta::PixelDelta(pos) => -pos.y as f32,
                            };
                            let mut eye = *view.eye();
                            eye.z = (eye.z + diff).max(64.0);
                            view.set_eye(eye);
                        },
                        InputDelegateEvent::MouseMotion(motion) => {
                            if input.is_mouse_pressed(MouseButton::Middle).unwrap_or(false)
                                    && motion.x.abs() > 0.01 {
                                let offset: Point3<f32> = (view.eye() - view.target()).into();
                                let rotate_angle = (motion.x as f32) * rotate_speed;
                                let offset = Isometry3::rotation(glm::TVec3::z() * rotate_angle) * offset;
                                view.set_eye(*view.target() + glm::vec3(offset.x, offset.y, offset.z));
                            }
                        },
                        _ => {},
                    }
                }

                let mut translation = Translation3::default();
                if input.is_key_pressed(KeyCode::KeyW, None).unwrap_or(false) {
                    translation *= Translation3::from(orient * distance);
                }
                if input.is_key_pressed(KeyCode::KeyS, None).unwrap_or(false) {
                    translation *= Translation3::from(orient * -distance);
                }
                if input.is_key_pressed(KeyCode::KeyD, None).unwrap_or(false) {
                    translation *= Translation3::from(right * distance);
                }
                if input.is_key_pressed(KeyCode::KeyA, None).unwrap_or(false) {
                    translation *= Translation3::from(right * -distance);
                }
                view.translate(translation);

                {
                    let mut camera = input_camera.write();
                    *camera.view_mut() = view;
                    camera.tick(delta);
                }

                true
            })
            .spawn().unwrap()
        );

        let debug_config = Arc::new(RwLock::new(DebugConfig::default()));

        let mut cmd_registry = self.console.registry();
        cmd_registry.register_command("changemap", Box::new(ChangeMapCommand {
            window,
            resources: engine.resources().clone(),
            debug_config: debug_config.clone(),
            console_gui,
            camera,
        })).unwrap();

        let mut debug_subcommands = CommandTree::default();
        debug_subcommands.register_command(
            "wireframe",
            Box::new(DebugConfigWireframeCommand { debug_config: debug_config.clone() }),
        ).unwrap();
        cmd_registry
            .register_command("debug", Box::new(debug_subcommands)).unwrap();

        let mut sources_subcommands = CommandTree::default();
        sources_subcommands.register_command(
            "list",
            Box::new(ListSourcesCommand::new(self.lump_files.clone())),
        ).unwrap();
        sources_subcommands.register_command(
            "move",
            Box::new(MoveSourceCommand::new(self.lump_files.clone())),
        ).unwrap();
        sources_subcommands.register_command(
            "add",
            Box::new(AddSourceCommand::new(self.lump_files.clone())),
        ).unwrap();
        sources_subcommands.register_command(
            "remove",
            Box::new(RemoveSourceCommand::new(self.lump_files.clone())),
        ).unwrap();
        sources_subcommands.register_alias("delete", "remove").unwrap();
        cmd_registry
            .register_command("sources", Box::new(sources_subcommands)).unwrap()
            .register_alias("wads", "sources").unwrap();
    }

    async fn terminate(&self, _engine: &Arc<Engine<Self>>) {
        self.input_join_handle.lock().take();
    }
}