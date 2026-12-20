use async_trait::async_trait;
use educe::Educe;
use gtether::resource::id::ResourceId;
use gtether::resource::manager::ResourceLoadContext;
use gtether::resource::{Resource, ResourceLoadDataSet, ResourceLoadError, ResourceLoader};
use smol::io::AsyncReadExt;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::debug;

use crate::resource::indexed::{IndexedArc, IndexedVec};
use crate::resource::map::MapType;
use crate::resource::map::sector::{Sector, Sectors};
use crate::resource::string_from_bytes_until_nul_checked;
use crate::resource::texture::TextureId;

#[derive(thiserror::Error, Debug)]
pub enum SidedefLoadError {
    #[error("no sector found for idx: {0}")]
    MissingSector(u16),
    #[error(transparent)]
    IoError(#[from] std::io::Error),
}

impl From<SidedefLoadError> for ResourceLoadError {
    #[inline]
    fn from(value: SidedefLoadError) -> Self {
        ResourceLoadError::from_error(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SidedefLocation {
    Upper,
    Middle,
    Lower,
}

#[derive(Debug, Clone)]
pub struct SidedefProperties {
    #[expect(unused, reason = "will be used in the future")]
    pub alpha: f32,
    #[expect(unused, reason = "will be used in the future")]
    pub clip_mid_tex: bool,
    pub light: u8,
    pub light_absolute: bool,
    #[expect(unused, reason = "will be used in the future")]
    pub light_fog: bool,
    #[expect(unused, reason = "will be used in the future")]
    pub no_decals: bool,
    #[expect(unused, reason = "will be used in the future")]
    pub no_fake_contrast: bool,
    pub offset_bottom: glm::TVec2<f32>,
    pub offset_middle: glm::TVec2<f32>,
    pub offset_top: glm::TVec2<f32>,
    pub scale_bottom: glm::TVec2<f32>,
    pub scale_middle: glm::TVec2<f32>,
    pub scale_top: glm::TVec2<f32>,
    #[expect(unused, reason = "will be used in the future")]
    pub smooth_lighting: bool,
    #[expect(unused, reason = "will be used in the future")]
    pub wrap_mid_tex: bool,
}

impl Default for SidedefProperties {
    #[inline]
    fn default() -> Self {
        Self {
            alpha: 1.0,
            clip_mid_tex: false,
            light: 0,
            light_absolute: false,
            light_fog: false,
            no_decals: false,
            no_fake_contrast: false,
            offset_bottom: glm::vec2(0.0, 0.0),
            offset_middle: glm::vec2(0.0, 0.0),
            offset_top: glm::vec2(0.0, 0.0),
            scale_bottom: glm::vec2(1.0, 1.0),
            scale_middle: glm::vec2(1.0, 1.0),
            scale_top: glm::vec2(1.0, 1.0),
            smooth_lighting: false,
            wrap_mid_tex: false,
        }
    }
}

#[derive(Debug)]
pub struct Sidedef {
    pub offset: glm::TVec2<i16>,
    pub upper_tex: Option<TextureId>,
    pub lower_tex: Option<TextureId>,
    pub middle_tex: Option<TextureId>,
    pub sector: IndexedArc<Sector>,
    pub properties: SidedefProperties,
}

impl Sidedef {
    pub const BYTE_COUNT: usize = 30;

    fn parse_texture_id(name: &str) -> Option<TextureId> {
        if name == "-" {
            None
        } else {
            Some(TextureId::Texture(ResourceId::from(name)))
        }
    }

    async fn load(
        bytes: &[u8; Self::BYTE_COUNT],
        sectors: &Sectors,
    ) -> Result<Self, ResourceLoadError> {
        let offset = glm::vec2(
            i16::from_le_bytes(bytes[0..2].try_into().unwrap()),
            i16::from_le_bytes(bytes[2..4].try_into().unwrap()),
        );

        let upper_tex_name = string_from_bytes_until_nul_checked(&bytes[4..12]);
        let lower_tex_name = string_from_bytes_until_nul_checked(&bytes[12..20]);
        let middle_tex_name = string_from_bytes_until_nul_checked(&bytes[20..28]);

        let upper_tex = Self::parse_texture_id(&upper_tex_name);
        let lower_tex = Self::parse_texture_id(&lower_tex_name);
        let middle_tex = Self::parse_texture_id(&middle_tex_name);

        let sector_idx = i16::from_le_bytes(bytes[28..30].try_into().unwrap()) as u16;
        let sector = sectors.get(sector_idx as usize)
            .ok_or(SidedefLoadError::MissingSector(sector_idx))?
            .to_arc();
        let properties = SidedefProperties::default();
        Ok(Self {
            offset,
            upper_tex,
            lower_tex,
            middle_tex,
            sector,
            properties,
        })
    }

    #[inline]
    pub fn texture_id(&self, location: SidedefLocation) -> Option<TextureId> {
        match location {
            SidedefLocation::Upper => self.upper_tex,
            SidedefLocation::Middle => self.middle_tex,
            SidedefLocation::Lower => self.lower_tex,
        }
    }

    #[inline]
    pub fn offset(&self, location: SidedefLocation) -> glm::TVec2<f32> {
        let base = self.offset.cast::<f32>();
        match location {
            SidedefLocation::Upper => base + self.properties.offset_top,
            SidedefLocation::Middle => base + self.properties.offset_middle,
            SidedefLocation::Lower => base + self.properties.offset_bottom,
        }
    }

    #[inline]
    pub fn scale(&self, location: SidedefLocation) -> glm::TVec2<f32> {
        match location {
            SidedefLocation::Upper => self.properties.scale_top,
            SidedefLocation::Middle => self.properties.scale_middle,
            SidedefLocation::Lower => self.properties.scale_bottom,
        }
    }

    #[inline]
    pub fn light(&self) -> u8 {
        if self.properties.light_absolute {
            self.properties.light
        } else {
            (self.sector.light_level as u16 + self.properties.light as u16).min(255) as u8
        }
    }
}

#[derive(Educe)]
#[educe(Deref)]
pub struct Sidedefs {
    #[educe(Deref)]
    inner: IndexedVec<Sidedef>,
    #[expect(unused, reason = "holds a resource reference to prevent dropping")]
    sectors: Arc<Resource<Sectors>>,
}

impl Sidedefs {
    #[inline]
    pub fn lump_loader(map_type: MapType) -> SidedefsLumpLoader {
        SidedefsLumpLoader {
            map_type,
        }
    }
}

pub struct SidedefsLumpLoader {
    map_type: MapType,
}

#[async_trait]
impl ResourceLoader for SidedefsLumpLoader {
    type Output = Sidedefs;
    type Key = MapType;

    async fn load(
        &self,
        mut data: ResourceLoadDataSet,
        ctx: &ResourceLoadContext,
    ) -> Result<Box<Sidedefs>, ResourceLoadError> {
        let id = ctx.key().id();
        let root = PathBuf::from(id.as_str());

        let sectors = ctx.get_with_loader(
            root.parent().unwrap().join("SECTORS"),
            Sectors::lump_loader(self.map_type),
        ).await?;

        let mut sidedefs = Vec::new();

        {
            let sectors_lock = sectors.read();
            let mut bytes = [0; Sidedef::BYTE_COUNT];
            loop {
                match data.read_exact(&mut bytes).await {
                    Ok(()) => sidedefs.push(Sidedef::load(
                        &bytes,
                        &sectors_lock,
                    ).await?),
                    Err(error) => match error.kind() {
                        std::io::ErrorKind::UnexpectedEof => break,
                        _ => return Err(error.into()),
                    }
                }
            }
        }
        debug!(count = ?sidedefs.len(), "Loaded Sidedefs");

        Ok(Box::new(Sidedefs {
            inner: sidedefs.into(),
            sectors,
        }))
    }

    #[inline(always)]
    fn key(&self) -> Self::Key {
        self.map_type
    }
}