use ahash::HashMap;
use async_trait::async_trait;
use fixed::traits::LossyFrom;
use gtether::render::descriptor_set::EngineDescriptorSet;
use gtether::render::image::{EngineResourceImages, EngineSampler};
use gtether::render::pipeline::{EngineGraphicsPipeline, VKGraphicsPipelineSource, ViewportType};
use gtether::render::render_pass::EngineRenderHandler;
use gtether::render::uniform::Uniform;
use gtether::render::{EngineDevice, Renderer, RendererId, VulkanoError};
use gtether::resource::id::ResourceId;
use gtether::resource::manager::dependency::DependencyType;
use gtether::resource::manager::{LoadConfigOptions, LoadPriority, ResourceLoadContext};
use gtether::resource::{Resource, ResourceLoadDataSet, ResourceLoadError, ResourceLoadResult, ResourceLoader, ResourceLoaderSourceType, ResourceUpdateCallback};
use i_triangle::float::triangulation::Triangulation;
use i_triangle::float::triangulator::Triangulator;
use i_triangle::i_overlay::core::solver::Solver;
use i_triangle::int::validation::Validation;
use parking_lot::{Mutex, RwLock};
use smol::future::FutureExt;
use std::fmt::{Debug, Formatter};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Weak};
use tracing::{trace, warn};
use vulkano::Validated;
use vulkano::buffer::{AllocateBufferError, Buffer, BufferContents, BufferCreateInfo, BufferUsage, IndexBuffer, Subbuffer};
use vulkano::command_buffer::{AutoCommandBufferBuilder, PrimaryAutoCommandBuffer};
use vulkano::image::sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo};
use vulkano::memory::allocator::{AllocationCreateInfo, MemoryTypeFilter};
use vulkano::pipeline::graphics::GraphicsPipelineCreateInfo;
use vulkano::pipeline::graphics::color_blend::{ColorBlendAttachmentState, ColorBlendState};
use vulkano::pipeline::graphics::depth_stencil::{DepthState, DepthStencilState};
use vulkano::pipeline::graphics::input_assembly::InputAssemblyState;
use vulkano::pipeline::graphics::multisample::MultisampleState;
use vulkano::pipeline::graphics::rasterization::{CullMode, RasterizationState};
use vulkano::pipeline::graphics::vertex_input::{Vertex as VkVertex, VertexDefinition};
use vulkano::pipeline::layout::PipelineDescriptorSetLayoutCreateInfo;
use vulkano::pipeline::{Pipeline, PipelineBindPoint, PipelineLayout, PipelineShaderStageCreateInfo};
use vulkano::render_pass::Subpass;

use crate::client::DebugConfig;
use crate::geometry::line::Line;
use crate::render::camera::{Camera, VP};
use crate::resource::map::Map;
use crate::resource::map::blockmap::{Blockmap, BlockmapDimensions};
use crate::resource::map::linedef::{Linedef, LinedefFlags};
use crate::resource::map::sector::Sector;
use crate::resource::map::sidedef::{Sidedef, SidedefLocation};
use crate::resource::map::vertex::{FixedFloat, FixedVertex};
use crate::resource::texture::{Texture, TextureId, TextureMetadata};

const MAP_VERTEX_EPSILON: f32 = 0.1;
pub const RENDER_CHUNK_SIZE: u32 = 1024;
pub type MapVertexIndex = u32;
pub type MapTextureIndex = u16;

#[derive(BufferContents, VkVertex, Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct MapVertex {
    #[format(R32G32B32_SFLOAT)]
    position: glm::TVec3<f32>,
    #[format(R32G32_SFLOAT)]
    uv: glm::TVec2<f32>,
    #[format(R32_SFLOAT)]
    light: f32,
    #[format(R16_UINT)]
    tag: u16,
    #[format(R16_UINT)]
    tex_id: u16,
}

impl MapVertex {
    pub fn equal_eps(&self, other: &MapVertex, epsilon: f32) -> bool {
        let pos = glm::equal_eps(&self.position, &other.position, epsilon);
        if !(pos.x && pos.y && pos.z) {
            return false
        }
        let uv = glm::equal_eps(&self.uv, &other.uv, 0.001);
        if !(uv.x && uv.y) {
            return false
        }
        if (self.light - other.light).abs() >= 0.001 {
            return false
        }
        self.tag == other.tag && self.tex_id == other.tex_id
    }
}

#[derive(thiserror::Error, Debug)]
pub enum ChunkBuildError {
    #[error(transparent)]
    AllocateBufferError(#[from] AllocateBufferError),
    #[error(transparent)]
    ResourceLoadError(#[from] ResourceLoadError),
}

impl From<Validated<AllocateBufferError>> for ChunkBuildError {
    #[inline]
    fn from(value: Validated<AllocateBufferError>) -> Self {
        Self::AllocateBufferError(value.unwrap())
    }
}

impl From<ChunkBuildError> for ResourceLoadError {
    #[inline]
    fn from(value: ChunkBuildError) -> Self {
        match value {
            ChunkBuildError::AllocateBufferError(error) => {
                ResourceLoadError::from_error(error)
            },
            ChunkBuildError::ResourceLoadError(error) => error,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct MapVertices(Vec<MapVertex>);

impl MapVertices {
    fn find_index(&self, search_vertex: &MapVertex) -> Option<MapVertexIndex> {
        for (idx, vertex) in self.0.iter().enumerate() {
            if vertex.equal_eps(search_vertex, MAP_VERTEX_EPSILON) {
                return Some(idx as MapVertexIndex);
            }
        }
        None
    }

    #[inline]
    pub fn get_or_insert(&mut self, vertex: MapVertex) -> MapVertexIndex {
        if let Some(idx) = self.find_index(&vertex) {
            idx
        } else {
            let idx = self.0.len();
            self.0.push(vertex);
            idx as MapVertexIndex
        }
    }

    pub fn adjust_texture_indices(&mut self, remap: &Vec<MapTextureIndex>) {
        for vertex in &mut self.0 {
            vertex.tex_id = remap[vertex.tex_id as usize];
        }
    }

    #[inline]
    pub fn extend(&mut self, other: impl IntoIterator<Item=MapVertex>) -> Vec<MapVertexIndex> {
        other.into_iter()
            .map(|v| self.get_or_insert(v))
            .collect()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub fn into_vertex_buffer(
        self,
        device: &Arc<EngineDevice>,
    ) -> Result<Subbuffer<[MapVertex]>, AllocateBufferError> {
        Buffer::from_iter(
            device.memory_allocator().clone(),
            BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            self.0,
        ).map_err(Validated::unwrap)
    }
}

impl IntoIterator for MapVertices {
    type Item = MapVertex;
    type IntoIter = std::vec::IntoIter<MapVertex>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

#[derive(Default, Debug, Clone)]
pub struct MapVertexIndices(Vec<MapVertexIndex>);

impl MapVertexIndices {
    #[inline]
    pub fn extend(&mut self, other: impl IntoIterator<Item=MapVertexIndex>) {
        self.0.extend(other.into_iter())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn into_index_buffer(
        self,
        device: &Arc<EngineDevice>,
    ) -> Result<IndexBuffer, AllocateBufferError> {
        Ok(Buffer::from_iter(
            device.memory_allocator().clone(),
            BufferCreateInfo {
                usage: BufferUsage::INDEX_BUFFER,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            self.0,
        ).map_err(Validated::unwrap)?.into())
    }
}

impl IntoIterator for MapVertexIndices {
    type Item = MapVertexIndex;
    type IntoIter = std::vec::IntoIter<MapVertexIndex>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

enum TextureLoadMapStatus<'ctx, T: Send + Sync + ?Sized + 'static> {
    Loading(Pin<Box<dyn Future<Output=ResourceLoadResult<T>> + Send + 'ctx>>),
    Loaded(ResourceLoadResult<T>),
}

impl<'ctx, T: Send + Sync + ?Sized + 'static> TextureLoadMapStatus<'ctx, T> {
    async fn resolve(&mut self) -> ResourceLoadResult<T> {
        match self {
            Self::Loading(fut) => {
                let result = fut.await;
                *self = Self::Loaded(result.clone());
                result
            },
            Self::Loaded(result) => result.clone(),
        }
    }
}

struct TextureLoadMapEntry<'ctx> {
    id: TextureId,
    texture: TextureLoadMapStatus<'ctx, Texture>,
    metadata: TextureLoadMapStatus<'ctx, TextureMetadata>,
}

struct TextureLoadMap<'ctx> {
    ctx: &'ctx ResourceLoadContext,
    renderer: Arc<Renderer>,
    entries: Vec<TextureLoadMapEntry<'ctx>>,
    index_map: HashMap<TextureId, MapTextureIndex>,
}

impl<'ctx> TextureLoadMap<'ctx> {
    fn new(
        ctx: &'ctx ResourceLoadContext,
        renderer: Arc<Renderer>,
    ) -> Self {
        Self {
            ctx,
            renderer,
            entries: Vec::default(),
            index_map: HashMap::default(),
        }
    }

    fn register(&mut self, texture_id: TextureId) {
        if !self.index_map.contains_key(&texture_id) {
            let tex_priority = match self.ctx.config().priority {
                LoadPriority::Immediate(p) => LoadPriority::Immediate(p - 1),
                LoadPriority::Delayed(p) => LoadPriority::Delayed(p - 1),
            };
            let (metadata, texture) = match texture_id {
                TextureId::Texture(id) => {
                    let tex_id = ResourceId::from(PathBuf::from("Textures").join(id.as_str()));
                    let flat_id = ResourceId::from(PathBuf::from("Flats").join(id.as_str()));
                    // Prefer wall textures first
                    let metadata = self.ctx
                        .get::<TextureMetadata>(tex_id)
                        .or_get_with_loader(flat_id, TextureMetadata::flat_loader())
                        .boxed();
                    let texture = self.ctx
                        .get_with_loader_config(
                            tex_id,
                            Texture::loader(self.renderer.clone()),
                            LoadConfigOptions {
                                priority: Some(tex_priority),
                                dependency_type: Some(DependencyType::Relaxed),
                                ..Default::default()
                            }
                        )
                        .or_get_with_loader(
                            flat_id,
                            Texture::flat_loader(self.renderer.clone()),
                        )
                        .boxed();
                    (metadata, texture)
                },
                TextureId::Flat(id) => {
                    let tex_id = ResourceId::from(PathBuf::from("Textures").join(id.as_str()));
                    let flat_id = ResourceId::from(PathBuf::from("Flats").join(id.as_str()));
                    // Prefer flats first
                    let metadata = self.ctx
                        .get_with_loader(flat_id, TextureMetadata::flat_loader())
                        .or_get(tex_id)
                        .boxed();
                    let texture = self.ctx
                        .get_with_loader_config(
                            flat_id,
                            Texture::flat_loader(self.renderer.clone()),
                            LoadConfigOptions {
                                priority: Some(tex_priority),
                                dependency_type: Some(DependencyType::Relaxed),
                                ..Default::default()
                            }
                        )
                        .or_get_with_loader(
                            tex_id,
                            Texture::loader(self.renderer.clone()),
                        )
                        .boxed();
                    (metadata, texture)
                },
            };

            let idx = self.entries.len() as MapTextureIndex;
            self.entries.push(TextureLoadMapEntry {
                id: texture_id,
                texture: TextureLoadMapStatus::Loading(texture),
                metadata: TextureLoadMapStatus::Loading(metadata),
            });
            self.index_map.insert(texture_id, idx);
        }
    }

    fn get_index(
        &mut self,
        texture_id: TextureId,
    ) -> MapTextureIndex {
        self.register(texture_id);
        self.index_map[&texture_id]
    }

    async fn get_metadata(
        &mut self,
        texture_id: TextureId,
    ) -> Result<(MapTextureIndex, Arc<Resource<TextureMetadata>>), ResourceLoadError> {
        let idx = self.get_index(texture_id);
        let entry = &mut self.entries[idx as usize];
        entry.metadata.resolve().await
            .map(|tex| (idx, tex))
    }
}

#[derive(Default, Clone)]
pub struct MapTextures {
    textures: Vec<Arc<Resource<Texture>>>,
    index_map: HashMap<TextureId, MapTextureIndex>,
}

impl Debug for MapTextures {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let mut map = f.debug_map();
        for (idx, tex) in self.textures.iter().enumerate() {
            map.entry(&idx, &tex.key().id());
        }
        map.finish()
    }
}

impl MapTextures {
    #[inline]
    pub fn get_index(&self, texture_id: TextureId) -> Option<MapTextureIndex> {
        self.index_map.get(&texture_id).cloned()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.textures.len()
    }

    async fn extend_from_load_map<'ctx>(
        &mut self,
        load_map: TextureLoadMap<'ctx>,
    ) -> Result<Vec<MapTextureIndex>, ResourceLoadError> {
        let mut remap = vec![];
        for mut entry in load_map.entries {
            if let Some(idx) = self.index_map.get(&entry.id) {
                remap.push(*idx);
            } else {
                let idx = self.textures.len() as MapTextureIndex;
                let texture = entry.texture.resolve().await?;
                self.textures.push(texture);
                self.index_map.insert(entry.id, idx);
                remap.push(idx);
            }
        }
        Ok(remap)
    }

    #[inline]
    pub fn into_descriptor_images(self) -> Arc<EngineResourceImages<Texture>> {
        EngineResourceImages::new(self.textures)
    }
}

#[derive(Default, Debug, Clone)]
pub struct MapModelData {
    pub vertices: MapVertices,
    pub vertex_indices: MapVertexIndices,
    pub textures: MapTextures,
}

struct ChunkBuilder<'ctx> {
    vertices: MapVertices,
    textures: TextureLoadMap<'ctx>,
    indices: Vec<MapVertexIndex>,
    triangulator: Triangulator<MapVertexIndex>,
    triangulation: Triangulation<FixedVertex, MapVertexIndex>,
}

impl<'ctx> ChunkBuilder<'ctx> {
    // TODO: increase this if necessary
    const TRIANGULATOR_BASE_CAPACITY: usize = 256;

    fn new(
        ctx: &'ctx ResourceLoadContext,
        renderer: Arc<Renderer>,
    ) -> Self {
        let textures = TextureLoadMap::new(ctx, renderer);
        let mut triangulator = Triangulator::new(
            Self::TRIANGULATOR_BASE_CAPACITY,
            Validation::default(),
            Solver::default(),
        );
        triangulator.delaunay(true);
        triangulator.earcut(true);

        let triangulation = Triangulation::with_capacity(Self::TRIANGULATOR_BASE_CAPACITY);

        Self {
            vertices: MapVertices::default(),
            textures,
            indices: vec![],
            triangulator,
            triangulation,
        }
    }

    async fn add_vertical_quad(
        &mut self,
        a: glm::TVec3<f32>,
        b: glm::TVec3<f32>,
        anchor: glm::TVec2<f32>,
        linedef: &Linedef,
        sidedef: &Sidedef,
        location: SidedefLocation,
    ) -> Result<(), ResourceLoadError> {
        let texture_id = sidedef.texture_id(location);
        if let Some(texture_id) = texture_id {
            let light = sidedef.light() as f32 / 255.0;
            let tag = sidedef.sector.tag;

            let mut uv_offset = sidedef.offset(location);
            // adjust the uv_offset by the segment's offset
            uv_offset.x += glm::distance(&a.xy(), &anchor);
            let uv_scale = sidedef.scale(location);

            let (tex_id, tex_size) = {
                let (tex_id, texture) = self.textures.get_metadata(texture_id).await?;
                let tex_lock = texture.read();
                (tex_id, glm::vec2(tex_lock.size.x as f32, tex_lock.size.y as f32))
            };

            // Normalize the offset
            let uv_offset = glm::vec2(
                uv_offset.x / tex_size.x,
                uv_offset.y / tex_size.y,
            );

            // Normalize the size
            let uv_size = glm::vec2(
                glm::distance(&a.xy(), &b.xy()) / (tex_size.x * uv_scale.x),
                (b.z - a.z).abs() / (tex_size.y * uv_scale.y),
            );

            let pin_top = match location {
                SidedefLocation::Upper => linedef.flags.contains(LinedefFlags::DontPegTop),
                SidedefLocation::Middle | SidedefLocation::Lower =>
                    !linedef.flags.contains(LinedefFlags::DontPegBottom),
            };

            let (uv_a, uv_b) = if pin_top {
                // Pinned to top of quad
                (
                    glm::vec2(uv_offset.x, uv_size.y + uv_offset.y),
                    glm::vec2(uv_size.x + uv_offset.x, 0.0 + uv_offset.y),
                )
            } else {
                // Pinned to bottom of quad
                (
                    glm::vec2(uv_offset.x, 1.0 + uv_offset.y),
                    glm::vec2(uv_size.x + uv_offset.x, (1.0 - uv_size.y) + uv_offset.y),
                )
            };

            // c - b
            // | / |
            // a - d
            let i_a = self.vertices.get_or_insert(MapVertex {
                position: a,
                uv: uv_a,
                light,
                tag,
                tex_id,
            });
            let i_b = self.vertices.get_or_insert(MapVertex {
                position: b,
                uv: uv_b,
                light,
                tag,
                tex_id,
            });
            let i_c = self.vertices.get_or_insert(MapVertex {
                position: glm::vec3(a.x, a.y, b.z),
                uv: glm::vec2(uv_a.x, uv_b.y),
                light,
                tag,
                tex_id,
            });
            let i_d = self.vertices.get_or_insert(MapVertex {
                position: glm::vec3(b.x, b.y, a.z),
                uv: glm::vec2(uv_b.x, uv_a.y),
                light,
                tag,
                tex_id,
            });

            self.indices.extend([i_a, i_b, i_c, i_a, i_d, i_b]);
            Ok(())
        } else {
            Err(ResourceLoadError::from(format!("Missing texture for quad (a={a:?}, b={b:?})")))
        }
    }

    pub async fn add_linedef(
        &mut self,
        linedef: &Linedef,
        segment: Line<FixedFloat>,
    ) -> Result<(), ResourceLoadError> {
        let start_vertex = FixedVertex::from(segment.a);
        let end_vertex = FixedVertex::from(segment.b);
        match (&linedef.front_sidedef, &linedef.back_sidedef) {
            (Some(front), Some(back)) => {
                // Lower
                if front.sector.floor_height < back.sector.floor_height {
                    self.add_vertical_quad(
                        start_vertex.to_3d(front.sector.floor_height as f32),
                        end_vertex.to_3d(back.sector.floor_height as f32),
                        *linedef.start_vertex.to_float(),
                        linedef,
                        front,
                        SidedefLocation::Lower,
                    ).await?;
                } else if front.sector.floor_height > back.sector.floor_height {
                    self.add_vertical_quad(
                        end_vertex.to_3d(back.sector.floor_height as f32),
                        start_vertex.to_3d(front.sector.floor_height as f32),
                        *linedef.end_vertex.to_float(),
                        linedef,
                        back,
                        SidedefLocation::Lower,
                    ).await?;
                }

                // Upper
                if front.sector.ceil_height > back.sector.ceil_height {
                    self.add_vertical_quad(
                        start_vertex.to_3d(back.sector.ceil_height as f32),
                        end_vertex.to_3d(front.sector.ceil_height as f32),
                        *linedef.start_vertex.to_float(),
                        linedef,
                        front,
                        SidedefLocation::Upper,
                    ).await?;
                } else if front.sector.ceil_height < back.sector.ceil_height {
                    self.add_vertical_quad(
                        end_vertex.to_3d(front.sector.ceil_height as f32),
                        start_vertex.to_3d(back.sector.ceil_height as f32),
                        *linedef.end_vertex.to_float(),
                        linedef,
                        back,
                        SidedefLocation::Upper,
                    ).await?;
                }

                // TODO: Add double-sided middle textures
            },
            (Some(front), None) => {
                // Middle
                self.add_vertical_quad(
                    start_vertex.to_3d(front.sector.floor_height as f32),
                    end_vertex.to_3d(front.sector.ceil_height as f32),
                    *linedef.start_vertex.to_float(),
                    linedef,
                    front,
                    SidedefLocation::Middle,
                ).await?;
            },
            (None, Some(back)) => {
                // Middle
                self.add_vertical_quad(
                    end_vertex.to_3d(back.sector.floor_height as f32),
                    start_vertex.to_3d(back.sector.ceil_height as f32),
                    *linedef.end_vertex.to_float(),
                    linedef,
                    back,
                    SidedefLocation::Middle,
                ).await?;
            },
            _ => {},
        }
        Ok(())
    }

    pub fn add_ssector(&mut self, sector: &Sector, contour: Vec<FixedVertex>) {
        let light = sector.light_level as f32 / 255.0;
        let tag = sector.tag;

        let floor_tex_id = self.textures.get_index(sector.floor_tex);
        let ceil_tex_id = self.textures.get_index(sector.ceil_tex);

        self.triangulator.triangulate_into(&contour, &mut self.triangulation);

        let (floor_indices, ceil_indices): (Vec<_>, Vec<_>) = self.triangulation.points.iter()
            .map(|v| {
                // Floor/Ceil flat texture UVs are based off of a global grid of 64x64 flats
                let uv = glm::vec2(f32::lossy_from(v.x) / 64.0, f32::lossy_from(v.y) / 64.0);
                let floor_idx = self.vertices.get_or_insert(MapVertex {
                    position: v.to_3d(sector.floor_height as f32),
                    uv, light, tag,
                    tex_id: floor_tex_id,
                });
                let ceil_idx = self.vertices.get_or_insert(MapVertex {
                    position: v.to_3d(sector.ceil_height as f32),
                    uv, light, tag,
                    tex_id: ceil_tex_id,
                });
                (floor_idx, ceil_idx)
            })
            .unzip();

        for idx in self.triangulation.indices.iter() {
            self.indices.push(floor_indices[*idx as usize]);
        }
        // Ceiling textures need reversed indices because the triangles face the
        // opposite direction
        for idx in self.triangulation.indices.iter().rev() {
            self.indices.push(ceil_indices[*idx as usize]);
        }
    }

    pub async fn build(
        self,
        model_data: &mut MapModelData,
    ) -> Result<Chunk, ChunkBuildError> {
        trace!(
            vertices = ?self.vertices.len(),
            "Building chunk"
        );

        let tex_index_remap = model_data.textures.extend_from_load_map(self.textures).await?;
        let mut vertices = self.vertices;
        vertices.adjust_texture_indices(&tex_index_remap);
        let vertex_index_remap = model_data.vertices.extend(vertices);

        let first_index = model_data.vertex_indices.len() as MapVertexIndex;
        let index_count = self.indices.len() as u32;
        model_data.vertex_indices.extend(
            self.indices.into_iter()
                .map(|idx| vertex_index_remap[idx as usize])
        );

        Ok(Chunk {
            first_index,
            index_count,
        })
    }
}

pub struct Chunk {
    first_index: MapVertexIndex,
    index_count: u32,
}

impl Chunk {
    #[inline]
    fn builder<'ctx>(
        ctx: &'ctx ResourceLoadContext,
        renderer: Arc<Renderer>,
    ) -> ChunkBuilder<'ctx> {
        ChunkBuilder::new(ctx, renderer)
    }

    pub fn draw(
        &self,
        builder: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    ) {
        if self.index_count > 0 {
            builder
                .draw_indexed(
                    self.index_count,
                    1,
                    self.first_index,
                    0,
                    0,
                ).unwrap();
        }
    }
}

pub struct MapModel {
    pub chunks: Arc<Blockmap<RENDER_CHUNK_SIZE, Chunk>>,
    vertex_buffer: Subbuffer<[MapVertex]>,
    index_buffer: IndexBuffer,
    textures: Arc<EngineResourceImages<Texture>>,
    textures_count: u32,
}

impl MapModel {
    #[inline(always)]
    pub fn loader(renderer: Arc<Renderer>) -> MapModelLoader {
        MapModelLoader {
            renderer,
        }
    }
}

pub struct MapModelLoader {
    renderer: Arc<Renderer>,
}

#[async_trait]
impl ResourceLoader for MapModelLoader {
    type Output = MapModel;
    type Key = RendererId;

    async fn load(
        &self,
        _data: ResourceLoadDataSet,
        ctx: &ResourceLoadContext,
    ) -> Result<Box<Self::Output>, ResourceLoadError> {
        let map_id = ctx.key().id();

        let map = ctx.get::<Map>(map_id).await?;

        let (chunks, model_data) = {
            let map = map.read();
            let gl_nodes = map.gl_nodes().read();
            let gl_vertices = gl_nodes.gl_vertices.read();
            let linedefs = map.linedefs().read();

            let map_bounds = gl_vertices.calculate_bounds().map(|v| v.to_num::<i16>());
            let block_dims = BlockmapDimensions::<RENDER_CHUNK_SIZE>::new(
                map_bounds.min.cast(),
                // Add +1 to size to force inclusive coverage of edges
                (map_bounds.max - map_bounds.min).map(|v| v as u32 + 1),
            );
            let builders = Blockmap::from_fn(
                block_dims,
                |_| Mutex::new(Chunk::builder(
                    ctx,
                    self.renderer.clone(),
                ))
            );

            for linedef in linedefs.iter() {
                let line = Line::<FixedFloat>::new(
                    FixedVertex::from(linedef.start_vertex),
                    FixedVertex::from(linedef.end_vertex),
                );
                for (builder, metadata) in builders.query(line) {
                    builder.lock().add_linedef(&linedef, metadata.segment).await?;
                }
            }

            for ssector in &gl_nodes.gl_ssectors {
                let contour = ssector.contour(&gl_vertices)
                    .map(|v| *v.to_fixed().into_inner())
                    .collect::<Vec<_>>();
                debug_assert!(
                    crate::geometry::contour_angle(&contour) > FixedFloat::ZERO,
                    "CCW contour found: {contour:?}",
                );
                for (builder, metadata) in builders.query(contour) {
                    let contour = metadata.contour.into_iter()
                        .map(FixedVertex::from)
                        .collect::<Vec<_>>();
                    builder.lock().add_ssector(&ssector.sector, contour);
                }
            }

            let mut map_model_data = MapModelData::default();
            let mut chunks = Vec::with_capacity(builders.dimensions().total_block_count());
            for (_, builder) in builders.into_iter() {
                let chunk = builder.into_inner().build(&mut map_model_data).await?;
                chunks.push(chunk);
            }
            let chunks = Blockmap::from_parts(block_dims, chunks);

            (Arc::new(chunks), map_model_data)
        };

        let vertex_buffer = model_data.vertices.into_vertex_buffer(self.renderer.device())
            .map_err(|err| ResourceLoadError::from_error(err))?;
        let index_buffer = model_data.vertex_indices.into_index_buffer(self.renderer.device())
            .map_err(|err| ResourceLoadError::from_error(err))?;

        let textures_count = model_data.textures.len() as u32;
        let textures = model_data.textures.into_descriptor_images();

        Ok(Box::new(MapModel {
            chunks,
            vertex_buffer,
            index_buffer,
            textures,
            textures_count,
        }))
    }

    #[inline(always)]
    fn key(&self) -> Self::Key {
        self.renderer.id()
    }

    #[inline(always)]
    fn source_type(&self) -> ResourceLoaderSourceType {
        ResourceLoaderSourceType::Virtual
    }
}

mod shaders {
    pub mod vert {
        vulkano_shaders::shader! {
            ty: "vertex",
            path: "assets/shaders/map.vert",
        }
    }

    pub mod frag {
        vulkano_shaders::shader! {
            ty: "fragment",
            path: "assets/shaders/map.frag",
        }
    }

    pub mod frag_wireframe {
        vulkano_shaders::shader! {
            ty: "fragment",
            path: "assets/shaders/map.frag",
            define: [("WIREFRAME", "1")],
        }
    }
}

struct MapRendererGraphicsPipeline {
    graphics: Arc<EngineGraphicsPipeline>,
    descriptor_set_0: EngineDescriptorSet,
    descriptor_set_1: EngineDescriptorSet,
}

impl MapRendererGraphicsPipeline {
    fn new(
        wireframe: bool,
        camera: Arc<Uniform<VP, Camera>>,
        textures: Arc<EngineResourceImages<Texture>>,
        textures_count: u32,
        renderer: &Arc<Renderer>,
        subpass: &Subpass,
    ) -> Result<Self, VulkanoError> {
        let vert = shaders::vert::load(renderer.device().vk_device().clone())
            .expect("Failed to create vertex shader module")
            .entry_point("main").unwrap();
        let frag = match wireframe {
            false => shaders::frag::load(renderer.device().vk_device().clone())
                .expect("Failed to create fragment shader module")
                .entry_point("main").unwrap(),
            true => shaders::frag_wireframe::load(renderer.device().vk_device().clone())
                .expect("Failed to create fragment shader module")
                .entry_point("main").unwrap(),
        };

        let vertex_input_state = Some(MapVertex::per_vertex()
            .definition(&vert.info().input_interface)
            .unwrap());

        let stages = [
            PipelineShaderStageCreateInfo::new(vert),
            PipelineShaderStageCreateInfo::new(frag),
        ];

        let pipeline_layout = {
            let mut layout_create_info = PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages);
            // Set the ImageView count for the runtime descriptor array
            layout_create_info.set_layouts[1].bindings
                .get_mut(&1).unwrap()
                .descriptor_count = textures_count;
            PipelineLayout::new(
                renderer.device().vk_device().clone(),
                layout_create_info
                    .into_pipeline_layout_create_info(renderer.device().vk_device().clone()).unwrap()
            ).map_err(Validated::unwrap)?
        };
        let descriptor_layout_0 = pipeline_layout.set_layouts().get(0).unwrap().clone();
        let descriptor_layout_1 = pipeline_layout.set_layouts().get(1).unwrap().clone();

        let create_info = GraphicsPipelineCreateInfo {
            stages: stages.into_iter().collect(),
            vertex_input_state,
            subpass: Some(subpass.clone().into()),
            depth_stencil_state: Some(DepthStencilState {
                depth: Some(DepthState::simple()),
                ..Default::default()
            }),
            color_blend_state: Some(ColorBlendState::with_attachment_states(
                subpass.num_color_attachments(),
                ColorBlendAttachmentState::default(),
            )),
            input_assembly_state: Some(InputAssemblyState::default()),
            rasterization_state: Some(RasterizationState {
                cull_mode: CullMode::Back,
                ..Default::default()
            }),
            multisample_state: Some(MultisampleState::default()),
            ..GraphicsPipelineCreateInfo::layout(pipeline_layout)
        };

        let graphics = EngineGraphicsPipeline::new(
            renderer,
            create_info,
            ViewportType::BottomLeft,
        );

        let sampler = Arc::new(EngineSampler::new(Sampler::new(
            renderer.device().vk_device().clone(),
            SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Linear,
                address_mode: [
                    SamplerAddressMode::Repeat,
                    SamplerAddressMode::Repeat,
                    SamplerAddressMode::ClampToEdge,
                ],
                ..Default::default()
            }
        ).map_err(Validated::unwrap)?));

        let descriptor_set_0 = EngineDescriptorSet::builder(renderer.clone())
            .layout(descriptor_layout_0.clone())
            .descriptor_source(0, camera)
            .build();

        let descriptor_set_1 = EngineDescriptorSet::builder(renderer.clone())
            .layout(descriptor_layout_1.clone())
            .descriptor_source(0, sampler)
            .descriptor_source(1, textures)
            .build();

        Ok(Self {
            graphics,
            descriptor_set_0,
            descriptor_set_1,
        })
    }
}

struct MapRendererSharedState {
    chunks: Arc<Blockmap<RENDER_CHUNK_SIZE, Chunk>>,
    vertex_buffer: Subbuffer<[MapVertex]>,
    index_buffer: IndexBuffer,
    graphics: MapRendererGraphicsPipeline,
    // TODO: Not super efficient to create both immediately;
    //  defer this so its only created when needed
    graphics_wireframe: MapRendererGraphicsPipeline,
}

impl MapRendererSharedState {
    fn new(
        map_model: &Arc<Resource<MapModel>>,
        renderer: &Arc<Renderer>,
        camera: &Arc<Uniform<VP, Camera>>,
        subpass: &Subpass,
    ) -> Result<Self, VulkanoError> {
        let map_model = map_model.read();

        let chunks = map_model.chunks.clone();
        let vertex_buffer = map_model.vertex_buffer.clone();
        let index_buffer = map_model.index_buffer.clone();

        let graphics = MapRendererGraphicsPipeline::new(
            false,
            camera.clone(),
            map_model.textures.clone(),
            map_model.textures_count,
            renderer,
            subpass,
        )?;
        let graphics_wireframe = MapRendererGraphicsPipeline::new(
            true,
            camera.clone(),
            map_model.textures.clone(),
            map_model.textures_count,
            renderer,
            subpass,
        )?;

        Ok(Self {
            chunks,
            vertex_buffer,
            index_buffer,
            graphics,
            graphics_wireframe,
        })
    }
}

struct MapRendererShared {
    renderer: Weak<Renderer>,
    camera: Arc<Uniform<VP, Camera>>,
    subpass: Subpass,
    state: Mutex<MapRendererSharedState>,
}

impl MapRendererShared {
    fn new(
        map_model: &Arc<Resource<MapModel>>,
        renderer: &Arc<Renderer>,
        camera: Arc<Uniform<VP, Camera>>,
        subpass: Subpass,
    ) -> Result<Self, VulkanoError> {
        let state = Mutex::new(MapRendererSharedState::new(
            map_model,
            renderer,
            &camera,
            &subpass,
        )?);

        let renderer = Arc::downgrade(renderer);

        Ok(Self {
            renderer,
            camera,
            subpass,
            state,
        })
    }
}

#[async_trait]
impl ResourceUpdateCallback<MapModel> for MapRendererShared {
    async fn execute(&self, map_model: Arc<Resource<MapModel>>) -> bool {
        let renderer = match self.renderer.upgrade() {
            Some(r) => r,
            None => return false, // Renderer is gone, will never be able to update
        };

        let result = MapRendererSharedState::new(
            &map_model,
            &renderer,
            &self.camera,
            &self.subpass,
        );
        let new_state = match result {
            Ok(s) => s,
            Err(error) => {
                warn!(?error, "Failed to update renderer state");
                return true
            },
        };

        *self.state.lock() = new_state;
        true
    }
}

pub struct MapRenderer {
    debug_config: Arc<RwLock<DebugConfig>>,
    model: Arc<Resource<MapModel>>,
    shared: Arc<MapRendererShared>,
}

impl MapRenderer {
    pub fn new(
        debug_config: Arc<RwLock<DebugConfig>>,
        camera: Arc<Uniform<VP, Camera>>,
        model: Arc<Resource<MapModel>>,
        renderer: &Arc<Renderer>,
        subpass: Subpass,
    ) -> Result<Self, VulkanoError> {
        let shared = Arc::new(MapRendererShared::new(
            &model,
            renderer,
            camera,
            subpass,
        )?);
        model.attach_update_callback_blocking(Arc::downgrade(&shared));

        Ok(Self {
            debug_config,
            model,
            shared,
        })
    }
}

impl EngineRenderHandler for MapRenderer {
    fn build_commands(
        &self,
        builder: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    ) -> Result<(), VulkanoError> {
        let state = self.shared.state.lock();
        let pipeline = match self.debug_config.read().wireframe {
            false => &state.graphics,
            true => &state.graphics_wireframe,
        };
        let graphics = pipeline.graphics.vk_graphics();

        builder
            .bind_pipeline_graphics(graphics.clone()).unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                graphics.layout().clone(),
                0,
                pipeline.descriptor_set_0.descriptor_set().map_err(Validated::unwrap)?,
            ).unwrap()
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                graphics.layout().clone(),
                1,
                pipeline.descriptor_set_1.descriptor_set().map_err(Validated::unwrap)?,
            ).unwrap()
            .bind_vertex_buffers(0, state.vertex_buffer.clone()).unwrap()
            .bind_index_buffer(state.index_buffer.clone()).unwrap();
        for chunk in state.chunks.values() {
            chunk.draw(builder);
        }

        Ok(())
    }
}