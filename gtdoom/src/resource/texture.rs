use async_trait::async_trait;
use bitflags::bitflags;
use educe::Educe;
use gtether::render::image::VKImageViewSource;
use gtether::render::{Renderer, RendererId};
use gtether::resource::id::ResourceId;
use gtether::resource::manager::ResourceLoadContext;
use gtether::resource::manager::dependency::DependencyType;
use gtether::resource::{ResourceLoadDataSet, ResourceLoadError, ResourceLoader, ResourceLoaderSourceType, res_key};
use image::{DynamicImage, GenericImageView, Pixel, RgbaImage};
use smol::io::{AsyncRead, AsyncReadExt};
use std::path::PathBuf;
use std::sync::Arc;
use tracing::warn;
use vulkano::image::view::ImageView;

use crate::resource::flat::FlatLoader;
use crate::resource::patch::{PNames, Patch};
use crate::resource::upload_rgba_image;

bitflags! {
    #[derive(Debug, Clone, Copy)]
    pub struct TextureFlags: u16 {
        const WorldPanning = 0x8000;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    Doom,
    ZDoom,
}

impl TextureFormat {
    #[inline]
    pub fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            1 => Some(Self::Doom),
            2 => Some(Self::ZDoom),
            _ => None,
        }
    }

    #[inline]
    pub fn to_byte(&self) -> u8 {
        match self {
            Self::Doom => 1,
            Self::ZDoom => 2,
        }
    }
}

#[derive(Educe, Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[educe(Deref)]
pub enum TextureId {
    Flat(ResourceId),
    Texture(ResourceId),
}

impl TextureId {
    #[inline]
    pub fn no_texture() -> Self {
        Self::Flat(ResourceId::from("-"))
    }
}

impl Default for TextureId {
    #[inline]
    fn default() -> Self {
        Self::no_texture()
    }
}

impl From<TextureId> for ResourceId {
    #[inline]
    fn from(value: TextureId) -> Self {
        match value {
            TextureId::Flat(id) => id,
            TextureId::Texture(id) => id,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TextureMetadata {
    #[expect(unused, reason = "will be used in the future")]
    pub flags: TextureFlags,
    #[expect(unused, reason = "will be used in the future")]
    pub scale: glm::TVec2<u8>,
    pub size: glm::TVec2<u16>,
}

impl TextureMetadata {
    async fn read(reader: &mut (impl AsyncRead + Unpin)) -> Result<Self, std::io::Error> {
        let mut buf = [0; 8];
        reader.read_exact(&mut buf).await?;
        let flags = TextureFlags::from_bits_truncate(
            u16::from_le_bytes(buf[0..2].try_into().unwrap())
        );
        let scale = glm::vec2(buf[2], buf[3]);
        let size = glm::vec2(
            u16::from_le_bytes(buf[4..6].try_into().unwrap()),
            u16::from_le_bytes(buf[6..8].try_into().unwrap()),
        );

        Ok(Self {
            flags,
            scale,
            size,
        })
    }
}

impl From<glm::TVec2<u16>> for TextureMetadata {
    #[inline]
    fn from(size: glm::TVec2<u16>) -> Self {
        Self {
            flags: TextureFlags::empty(),
            scale: glm::vec2(8, 8),
            size,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Texture {
    pub metadata: TextureMetadata,
    pub image: Arc<RgbaImage>,
}

impl Texture {
    #[inline]
    pub fn loader(load_order: TextureLoadOrder) -> TextureLoader {
        TextureLoader {
            load_order,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct WallTextureLoader;

#[async_trait]
impl ResourceLoader for WallTextureLoader {
    type Output = Texture;
    type Key = ();

    async fn load(
        &self,
        mut data: ResourceLoadDataSet,
        ctx: &ResourceLoadContext,
    ) -> Result<Box<Texture>, ResourceLoadError> {
        let mut header = [0; 1];
        data.read_exact(&mut header).await?;
        let format = TextureFormat::from_byte(header[0])
            .ok_or(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unknown format type: {}", header[0]),
            ))?;
        match format {
            TextureFormat::Doom => {
                // Start loading pnames in the background
                let pnames_fut = ctx.get::<PNames>("PNAMES");

                let metadata = TextureMetadata::read(&mut data).await?;

                let mut buf = [0; 2];
                data.read_exact(&mut buf).await?;
                let patch_count = i16::from_le_bytes(buf) as usize;
                let (strife_format, patch_count) = if patch_count == 0 {
                    // Assume Doom format, which has extra unused bytes
                    let mut buf = [0; 4];
                    data.read_exact(&mut buf).await?;
                    let patch_count = i16::from_le_bytes(buf[2..4].try_into().unwrap()) as usize;
                    (false, patch_count)
                } else {
                    (true, patch_count)
                };

                struct PatchInfo {
                    offset: glm::TVec2<i16>,
                    idx: usize,
                }

                let mut patch_infos = Vec::new();
                let mut patch_buf = [0; 10];
                for _ in 0..patch_count {
                    if strife_format {
                        data.read_exact(&mut patch_buf[0..6]).await?;
                    } else {
                        data.read_exact(&mut patch_buf).await?;
                    }

                    patch_infos.push(PatchInfo {
                        offset: glm::vec2(
                            i16::from_le_bytes(patch_buf[0..2].try_into().unwrap()),
                            i16::from_le_bytes(patch_buf[2..4].try_into().unwrap()),
                        ),
                        idx: i16::from_le_bytes(patch_buf[4..6].try_into().unwrap()) as usize,
                    });
                }

                let mut rgba_image = DynamicImage::new_rgba8(
                    metadata.size.x as u32,
                    metadata.size.y as u32,
                ).to_rgba8();

                let pnames_res = pnames_fut.await?;
                let pnames = pnames_res.read();

                for patch_info in patch_infos {
                    let patch_name = pnames.get(patch_info.idx)
                        .ok_or(ResourceLoadError::from(
                            format!("No patch found for idx: {}", patch_info.idx)
                        ))?;
                    // Try the patches namespace first
                    let patch_res = ctx
                        .get::<Patch>(PathBuf::from("Patches").join(patch_name))
                        // If not found, try the global namespace
                        .or_get(patch_name)
                        .await?;
                    let patch = patch_res.read();

                    let (sub_x, sub_width, copy_x) = if patch_info.offset.x < 0 {
                        let sub_x = ((patch_info.offset.x * -1) as u32).min(patch.image.width() - 1);
                        let sub_width = (patch.image.width() - sub_x).min(rgba_image.width());
                        (sub_x, sub_width, 0)
                    } else {
                        let copy_x = (patch_info.offset.x as u32).min(rgba_image.width() - 1);
                        let sub_width = patch.image.width().min(rgba_image.width() - copy_x);
                        (0, sub_width, copy_x)
                    };

                    let (sub_y, sub_height, copy_y) = if patch_info.offset.y < 0 {
                        let sub_y = ((patch_info.offset.y * -1) as u32).min(patch.image.height() - 1);
                        let sub_height = (patch.image.height() - sub_y).min(rgba_image.height());
                        (sub_y, sub_height, 0)
                    } else {
                        let copy_y = (patch_info.offset.y as u32).min(rgba_image.height() - 1);
                        let sub_height = patch.image.height().min(rgba_image.height() - copy_y);
                        (0, sub_height, copy_y)
                    };

                    let patch_view = patch.image.view(sub_x, sub_y, sub_width, sub_height);
                    for k in 0..patch_view.height() {
                        for i in 0..patch_view.width() {
                            let p = patch_view.get_pixel(i, k);
                            rgba_image.get_pixel_mut(i + copy_x, k + copy_y).blend(&p);
                        }
                    }
                }

                Ok(Box::new(Texture {
                    metadata,
                    image: Arc::new(rgba_image),
                }))
            },
            TextureFormat::ZDoom => {
                unimplemented!("ZDoom texture format not yet supported")
            }
        }
    }

    #[inline(always)]
    fn key(&self) -> Self::Key {
        ()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureLoadOrder {
    PreferWall,
    PreferFlat,
}

#[derive(Debug, Clone)]
pub struct TextureLoader {
    load_order: TextureLoadOrder,
}

#[async_trait]
impl ResourceLoader for TextureLoader {
    type Output = Texture;
    type Key = TextureLoadOrder;

    async fn load(
        &self,
        _data: ResourceLoadDataSet,
        ctx: &ResourceLoadContext,
    ) -> Result<Box<Self::Output>, ResourceLoadError> {
        let id = ctx.key().id();

        let tex_res = if id.as_str() == "-" {
            // special-case for "no" texture
            ctx.get_with_loader("no_tex", FlatLoader).await?
        } else {
            let wall_id = ResourceId::from(PathBuf::from("Textures").join(id.as_str()));
            let flat_id = ResourceId::from(PathBuf::from("Flats").join(id.as_str()));

            let result = match self.load_order {
                TextureLoadOrder::PreferWall => {
                    ctx
                        .get_with_loader(wall_id, WallTextureLoader)
                        .or_get_with_loader(flat_id, FlatLoader)
                        .await
                },
                TextureLoadOrder::PreferFlat => {
                    ctx
                        .get_with_loader(flat_id, FlatLoader)
                        .or_get_with_loader(wall_id, WallTextureLoader)
                        .await
                },
            };

            // Ensure both types get added as dependencies, regardless of which is found
            ctx.add_dependency(res_key(wall_id, &WallTextureLoader), DependencyType::Strict);
            ctx.add_dependency(res_key(flat_id, &FlatLoader), DependencyType::Strict);

            match result {
                Ok(res) => res,
                Err(error) => {
                    warn!(?error, "Failed to load texture");
                    ctx.get_with_loader("missing_tex", FlatLoader).await?
                },
            }
        };

        let texture = tex_res.read().clone();
        Ok(Box::new(texture))
    }

    #[inline(always)]
    fn key(&self) -> Self::Key {
        self.load_order
    }

    #[inline(always)]
    fn source_type(&self) -> ResourceLoaderSourceType {
        ResourceLoaderSourceType::Virtual
    }
}

#[derive(Debug, Clone)]
pub struct GpuTexture {
    #[expect(unused, reason = "may be used in the future")]
    pub metadata: TextureMetadata,
    pub image_view: Arc<ImageView>,
}

impl VKImageViewSource for GpuTexture {
    #[inline(always)]
    fn image_view(&self) -> &Arc<ImageView> {
        &self.image_view
    }
}

pub struct GpuTextureLoader<L = TextureLoader> {
    loader: L,
    renderer: Arc<Renderer>,
}

pub trait GpuTextureLoaderExt {
    type Loader: ResourceLoader<Output=Texture> + Clone;

    fn gpu(self, renderer: Arc<Renderer>) -> GpuTextureLoader<Self::Loader>
    where
        Self: Sized;
}

impl<L> GpuTextureLoaderExt for L
where
    L: ResourceLoader<Output=Texture> + Clone,
{
    type Loader = L;

    #[inline]
    fn gpu(self, renderer: Arc<Renderer>) -> GpuTextureLoader<Self::Loader>
    where
        Self: Sized,
    {
        GpuTextureLoader {
            loader: self,
            renderer,
        }
    }
}

#[async_trait]
impl<L> ResourceLoader for GpuTextureLoader<L>
where
    L: ResourceLoader<Output=Texture> + Clone,
{
    type Output = GpuTexture;
    type Key = (L::Key, RendererId);

    async fn load(
        &self,
        _data: ResourceLoadDataSet,
        ctx: &ResourceLoadContext,
    ) -> Result<Box<Self::Output>, ResourceLoadError> {
        let texture = ctx.get_with_loader(ctx.key().id(), self.loader.clone()).await?;
        let (metadata, image) = {
            let texture = texture.read();
            (texture.metadata.clone(), texture.image.clone())
        };

        let image_view = upload_rgba_image(&self.renderer, &image).await?;

        Ok(Box::new(GpuTexture {
            metadata,
            image_view,
        }))
    }

    #[inline]
    fn key(&self) -> Self::Key {
        (self.loader.key(), self.renderer.id())
    }

    #[inline(always)]
    fn source_type(&self) -> ResourceLoaderSourceType {
        ResourceLoaderSourceType::Virtual
    }
}