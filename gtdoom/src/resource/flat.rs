use async_trait::async_trait;
use gtether::resource::manager::ResourceLoadContext;
use gtether::resource::{ResourceLoadDataSet, ResourceLoadError, ResourceLoader};
use image::{ImageBuffer, ImageReader, Rgba};
use smol::io::AsyncReadExt;
use std::io::Cursor;
use std::sync::Arc;

use crate::resource::palette::{Palette, Palettes};
use crate::resource::texture::{Texture, TextureFlags, TextureMetadata};

#[derive(Clone)]
pub struct PalettedFlat([u8; PalettedFlat::BYTE_COUNT]);

impl PalettedFlat {
    pub const BYTE_COUNT: usize = 4096;

    #[inline]
    pub fn load(data: &[u8]) -> Result<Self, std::io::Error> {
        Ok(Self(
            data.get(0..Self::BYTE_COUNT)
                .ok_or(std::io::Error::from(std::io::ErrorKind::UnexpectedEof))?
                .try_into().unwrap()
        ))
    }

    pub fn to_texture(&self, palette: &Palette) -> Texture {
        let metadata = TextureMetadata {
            flags: TextureFlags::empty(),
            scale: glm::vec2(8, 8),
            size: glm::vec2(64, 64),
        };
        let image = ImageBuffer::from_fn(
            metadata.size.x as u32, metadata.size.y as u32,
            |x, y| {
                let idx = self.0[x as usize + (64 * y as usize)];
                let px = palette[idx as usize];
                Rgba([px.x, px.y, px.z, 255])
            }
        );

        Texture {
            metadata,
            image: Arc::new(image),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FlatLoader;

#[async_trait]
impl ResourceLoader for FlatLoader {
    type Output = Texture;
    type Key = ();

    async fn load(
        &self,
        mut data: ResourceLoadDataSet,
        ctx: &ResourceLoadContext,
    ) -> Result<Box<Self::Output>, ResourceLoadError> {
        let mut raw = Vec::new();
        data.read_to_end(&mut raw).await?;

        let reader = ImageReader::new(Cursor::new(&raw))
            .with_guessed_format()?;
        if reader.format().is_some() {
            let image = reader.decode()
                .map_err(ResourceLoadError::from_error)?
                .into_rgba8();
            let metadata = TextureMetadata::from(glm::vec2(
                image.width() as u16,
                image.height() as u16,
            ));
            Ok(Box::new(Texture {
                metadata,
                image: Arc::new(image),
            }))
        } else {
            let palettes_fut = ctx.get::<Palettes>("PLAYPAL");

            let flat = PalettedFlat::load(&raw)?;
            let palettes = palettes_fut.await?;
            let palettes_read = palettes.read();
            let palette = &palettes_read[0];

            Ok(Box::new(flat.to_texture(palette)))
        }
    }

    #[inline(always)]
    fn key(&self) -> Self::Key {
        ()
    }
}