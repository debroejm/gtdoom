use ahash::{HashMap, HashMapExt};
use async_trait::async_trait;
use async_zip::base::read::seek::ZipFileReader;
use async_zip::error::ZipError;
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use educe::Educe;
use gtether::console::command::{Command, CommandError, ParamCountCheck};
use gtether::resource::id::{ResourceId, ResourceIdSelectSlice};
use gtether::resource::manager::ResourceLoadContext;
use gtether::resource::source::fs::{ResourceSourceFile, ResourceSourceFilesHandle};
use gtether::resource::source::{ResourceMetadata, ResourceMetadataResult, ResourceSource, ResourceUpdate};
use gtether::resource::watcher::ResourceWatcher;
use gtether::resource::{ResourceDefaultLoader, ResourceLoadDataSet, ResourceLoadError, ResourceLoader, ResourceLoaderSourceType};
use ouroboros::self_referencing;
use parking_lot::RwLock;
use pin_project::pin_project;
use quick_cache::Weighter;
use quick_cache::sync::{Cache, EntryAction, EntryResult};
use regex::RegexBuilder;
use sha2::{Digest, Sha256};
use smol::future;
use smol::io::{AsyncRead, AsyncReadExt, AsyncSeekExt, BufReader, Cursor};
use std::error::Error;
use std::ffi::OsStr;
use std::fmt::{Debug, Display, Formatter};
use std::io::{Error as IoError, ErrorKind as IoErrorKind, IoSliceMut, SeekFrom};
use std::iter::FusedIterator;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::SystemTime;
use strum::VariantArray;
use tracing::{debug, error, info, trace, warn};

use crate::resource::string_from_bytes_until_nul_checked;
use crate::resource::texture::TextureFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WadType {
    Iwad,
    Pwad,
    Unknown,
}

impl Display for WadType {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Iwad => write!(f, "IWAD"),
            Self::Pwad => write!(f, "PWAD"),
            Self::Unknown => write!(f, "<unknown>"),
        }
    }
}

impl<S: AsRef<str>> From<S> for WadType {
    #[inline]
    fn from(value: S) -> Self {
        match value.as_ref() {
            "IWAD" => Self::Iwad,
            "PWAD" => Self::Pwad,
            _ => Self::Unknown,
        }
    }
}

#[derive(VariantArray, Debug, Clone, Copy, PartialEq, Eq)]
pub enum LumpType {
    Global,
    Marker,
    Patch,
    Sprite,
    Flat,
    Graphic,
    Colormap,
    AcsLibrary,
    Texture,
    HiResTexture,
    Voice,
    Sound,
    Music,
    Voxel,
    Map,
    Unknown,
}

impl Display for LumpType {
    #[inline]
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Global => write!(f, "<global>"),
            Self::Marker => write!(f, "<marker>"),
            Self::Patch => write!(f, "P:<patch>"),
            Self::Sprite => write!(f, "S:<sprite>"),
            Self::Flat => write!(f, "F:<flat>"),
            Self::Graphic => write!(f, "<graphic>"),
            Self::Colormap => write!(f, "C:<colormap>"),
            Self::AcsLibrary => write!(f, "A:<acs_library>"),
            Self::Texture => write!(f, "TX:<texture>"),
            Self::HiResTexture => write!(f, "HI:<hi-res-texture>"),
            Self::Voice => write!(f, "V:<voice>"),
            Self::Sound => write!(f, "<sound>"),
            Self::Music => write!(f, "<music>"),
            Self::Voxel => write!(f, "VX:<voxel>"),
            Self::Map => write!(f, "<map>"),
            Self::Unknown => write!(f, "<unknown>"),
        }
    }
}

impl From<&str> for LumpType {
    #[inline]
    fn from(value: &str) -> Self {
        match value {
            "P" | "PP" => Self::Patch,
            "S" | "SS" => Self::Sprite,
            "F" | "FF" => Self::Flat,
            "C" => Self::Colormap,
            "A" => Self::AcsLibrary,
            "TX" => Self::Texture,
            "HI" => Self::HiResTexture,
            "V" => Self::Voice,
            "VX" => Self::Voxel,
            _ => Self::Unknown,
        }
    }
}

impl LumpType {
    #[inline]
    pub fn path_prefix(&self) -> Option<PathBuf> {
        match self {
            Self::Patch => Some(PathBuf::from("Patches")),
            Self::Sprite => Some(PathBuf::from("Sprites")),
            Self::Flat => Some(PathBuf::from("Flats")),
            Self::Graphic => Some(PathBuf::from("Graphics")),
            Self::Colormap => Some(PathBuf::from("Colormaps")),
            Self::AcsLibrary => Some(PathBuf::from("ACS")),
            Self::Texture => Some(PathBuf::from("Textures")),
            Self::HiResTexture => Some(PathBuf::from("HiRes")),
            Self::Voice => Some(PathBuf::from("Voices")),
            Self::Sound => Some(PathBuf::from("Sounds")),
            Self::Music => Some(PathBuf::from("Music")),
            Self::Voxel => Some(PathBuf::from("Voxels")),
            _ => None,
        }
    }

    pub fn for_path(path: &Path) -> Self {
        let mut iter = path.iter();
        let first = match iter.next() {
            Some(e) => e,
            None => return Self::Unknown,
        };
        if iter.count() == 0 {
            Self::Global
        } else {
            let first = match first.to_str() {
                Some(s) => s.to_lowercase(),
                None => return Self::Unknown,
            };
            match first.as_str() {
                "patches" => Self::Patch,
                "sprites" => Self::Sprite,
                "flats" => Self::Flat,
                "graphics" => Self::Graphic,
                "colormaps" => Self::Colormap,
                "acs" => Self::AcsLibrary,
                "textures" => Self::Texture,
                "hires" => Self::HiResTexture,
                "voices" => Self::Voice,
                "sounds" => Self::Sound,
                "music" => Self::Music,
                "voxels" => Self::Voxel,
                _ => Self::Unknown,
            }
        }
    }
}

#[inline]
fn lump_data_fmt<T>(_: &T, f: &mut Formatter<'_>) -> std::fmt::Result {
    write!(f, "<data>")
}

#[derive(Educe)]
#[educe(Debug)]
pub struct Lump {
    l_type: LumpType,
    #[educe(Debug(method(lump_data_fmt)))]
    data: Vec<u8>,
    hash: String,
}

impl Lump {
    #[inline]
    pub async fn read(
        l_type: LumpType,
        mut reader: impl AsyncRead + Send + Unpin,
    ) -> Result<Self, std::io::Error> {
        let mut data = vec![];
        reader.read_to_end(&mut data).await?;
        let hash = BASE64_STANDARD.encode(Sha256::digest(&data));

        Ok(Self {
            l_type,
            data,
            hash,
        })
    }

    #[inline]
    pub fn check_hash(self, expected_hash: impl AsRef<str>) -> Result<Self, LumpLoadError> {
        let expected_hash = expected_hash.as_ref();
        if &self.hash != expected_hash {
            Err(LumpLoadError::MismatchedHash {
                actual: self.hash,
                expected: expected_hash.to_owned(),
            })
        } else {
            Ok(self)
        }
    }

    #[inline]
    pub fn l_type(&self) -> LumpType {
        self.l_type
    }

    #[inline]
    pub fn data(&self) -> &Vec<u8> {
        &self.data
    }

    #[inline]
    pub fn hash(&self) -> &str {
        &self.hash
    }
}

#[self_referencing]
struct LumpDataHandle {
    lump: Arc<Lump>,
    #[borrows(lump)]
    #[covariant]
    cursor: Pin<Box<Cursor<&'this [u8]>>>,
}

impl AsyncRead for LumpDataHandle {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<std::io::Result<usize>> {
        self.with_cursor_mut(|cursor| {
            cursor.as_mut().poll_read(cx, buf)
        })
    }
}

impl From<Arc<Lump>> for LumpDataHandle {
    #[inline]
    fn from(lump: Arc<Lump>) -> Self {
        LumpDataHandleBuilder {
            lump,
            cursor_builder: |lump| Box::pin(Cursor::new(&lump.data)),
        }.build()
    }
}

#[derive(Clone, Copy)]
struct LumpWeighter;

impl Weighter<ResourceId, Arc<Lump>> for LumpWeighter {
    #[inline(always)]
    fn weight(&self, _key: &ResourceId, val: &Arc<Lump>) -> u64 {
        val.data.len() as u64
    }
}

#[derive(thiserror::Error, Debug)]
pub enum LumpLoadError {
    #[error("failed to read WAD file: {0}")]
    ReadError(#[from] std::io::Error),
    #[error("lump not found: {0}")]
    NotFound(ResourceId),
    #[error("actual hash ({actual}) does not match expected ({expected})")]
    MismatchedHash {
        actual: String,
        expected: String,
    },
    #[error(transparent)]
    Other(Box<dyn Error + Send + Sync>),
}

impl From<ZipError> for LumpLoadError {
    #[inline]
    fn from(value: ZipError) -> Self {
        Self::Other(Box::new(value))
    }
}

impl From<LumpLoadError> for ResourceLoadError {
    #[inline]
    fn from(value: LumpLoadError) -> Self {
        match value {
            LumpLoadError::NotFound(id) => Self::NotFound(id),
            value => Self::from_error(value),
        }
    }
}

#[derive(thiserror::Error, Debug)]
pub enum LumpFileError {
    #[error("failed to read WAD file: {0}")]
    ReadError(#[from] std::io::Error),
    #[error("unknown file type: {0}")]
    UnknownFileType(String),
    #[error("start marker ({start}) does not match end marker ({end})")]
    MismatchedMarker {
        start: LumpType,
        end: LumpType,
    },
    #[error(transparent)]
    Other(Box<dyn Error + Send + Sync>),
}

impl From<ZipError> for LumpFileError {
    #[inline]
    fn from(value: ZipError) -> Self {
        Self::Other(Box::new(value))
    }
}

impl From<regex::Error> for LumpFileError {
    #[inline]
    fn from(value: regex::Error) -> Self {
        Self::Other(Box::new(value))
    }
}

impl From<LumpFileError> for ResourceLoadError {
    #[inline(always)]
    fn from(value: LumpFileError) -> Self {
        Self::from_error(value)
    }
}

#[derive(Debug, Clone)]
pub struct LumpDirectoryEntry {
    offset: i32,
    size: i32,
    name: String,
}

impl LumpDirectoryEntry {
    pub const BYTE_COUNT: usize = size_of::<i32>() + size_of::<i32>() + 8;

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IoError> {
        if bytes.len() < Self::BYTE_COUNT {
            return Err(IoErrorKind::UnexpectedEof.into())
        }

        let offset = i32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let size = i32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let name = string_from_bytes_until_nul_checked(&bytes[8..16]);

        Ok(Self {
            offset,
            size,
            name,
        })
    }

    pub async fn read(mut reader: impl AsyncRead + Unpin) -> Result<Self, IoError> {
        let mut bytes = [0; Self::BYTE_COUNT];
        reader.read_exact(&mut bytes).await?;
        Self::from_bytes(&bytes)
    }

    #[inline]
    pub fn offset(&self) -> u32 {
        self.offset as u32
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size as usize
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }
}

#[pin_project(project = WadEntryFileReaderProj)]
enum WadEntryFileReader<'entry, 'file> {
    Standard(#[pin] smol::io::Take<&'file mut smol::fs::File>),
    StaticPrefix(#[pin] smol::io::Chain<Cursor<&'entry Vec<u8>>, smol::io::Take<&'file mut smol::fs::File>>)
}

impl<'entry, 'file> AsyncRead for WadEntryFileReader<'entry, 'file> {
    fn poll_read(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut [u8]) -> Poll<std::io::Result<usize>> {
        match self.project() {
            WadEntryFileReaderProj::Standard(reader) => reader.poll_read(cx, buf),
            WadEntryFileReaderProj::StaticPrefix(reader) => reader.poll_read(cx, buf),
        }
    }

    fn poll_read_vectored(self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &mut [IoSliceMut<'_>]) -> Poll<std::io::Result<usize>> {
        match self.project() {
            WadEntryFileReaderProj::Standard(reader) => reader.poll_read_vectored(cx, bufs),
            WadEntryFileReaderProj::StaticPrefix(reader) => reader.poll_read_vectored(cx, bufs),
        }
    }
}

#[derive(Debug)]
enum WadEntryExtra {
    None,
    StaticPrefix(Vec<u8>),
}

#[derive(Debug)]
struct WadEntry {
    l_type: LumpType,
    size: usize,
    offset: u32,
    hash: String,
    extra: WadEntryExtra,
}

impl WadEntry {
    async fn read<'file>(&self, file: &'file mut smol::fs::File) -> Result<WadEntryFileReader<'_, 'file>, std::io::Error> {
        file.seek(SeekFrom::Start(self.offset as u64)).await?;
        let reader = file.take(self.size as u64);
        let reader = match &self.extra {
            WadEntryExtra::None => WadEntryFileReader::Standard(reader),
            WadEntryExtra::StaticPrefix(prefix) => {
                let reader = Cursor::new(prefix).chain(reader);
                WadEntryFileReader::StaticPrefix(reader)
            }
        };
        Ok(reader)
    }

    async fn read_lump(&self, mut file: smol::fs::File) -> Result<Lump, LumpLoadError> {
        let lump = Lump::read(self.l_type, self.read(&mut file).await?).await?;
        lump.check_hash(&self.hash)
    }
}

#[derive(Debug)]
struct Wad {
    #[allow(unused)]
    w_type: WadType,
    data: HashMap<ResourceId, Arc<WadEntry>>,
}

impl Wad {
    const MAP_LUMP_NAMES: [&'static str; 15] = [
        "TEXTMAP",
        "THINGS",
        "LINEDEFS",
        "SIDEDEFS",
        "VERTEXES",
        "SEGS",
        "SSECTORS",
        "NODES",
        "ZNODES",
        "SECTORS",
        "REJECT",
        "BLOCKMAP",
        "BEHAVIOR",
        "SCRIPTS",
        "ENDMAP",
    ];

    async fn read_textures(
        file: &mut smol::fs::File,
        start_offset: u64,
        data: &mut HashMap<ResourceId, WadEntry>,
    ) -> Result<(), LumpFileError> {
        let orig_pos = file.seek(SeekFrom::Current(0)).await?;
        file.seek(SeekFrom::Start(start_offset)).await?;

        let mut header_buf = [0; 4];
        file.read_exact(&mut header_buf).await?;
        let num_textures = i32::from_le_bytes(header_buf) as u32;

        let mut offsets = Vec::with_capacity(num_textures as usize);
        for _ in 0..num_textures {
            file.read_exact(&mut header_buf).await?;
            offsets.push(i32::from_le_bytes(header_buf) as u32);
        }

        let textures_namespace = PathBuf::from("Textures");

        for offset in offsets {
            file.seek(SeekFrom::Start(start_offset + offset as u64)).await?;
            let mut buf = [0; 18];
            file.read_exact(&mut buf).await?;
            let name = string_from_bytes_until_nul_checked(&buf[0..8]);
            let patch_count = i16::from_le_bytes(buf[16..18].try_into().unwrap());
            let size = if patch_count == 0 {
                // Doom format
                let mut buf = [0; 4];
                file.read_exact(&mut buf).await?;
                let patch_count = i16::from_le_bytes(buf[2..4].try_into().unwrap());
                22 + (patch_count as usize) * 10
            } else {
                // Strife format
                18 + (patch_count as usize) * 6
            };

            let prefix = vec![TextureFormat::Doom.to_byte()];

            data.insert(textures_namespace.join(name).into(), WadEntry {
                l_type: LumpType::Texture,
                size: size - 8, // subtract 8 for the name, which we're dropping
                offset: (start_offset as u32) + offset + 8, // Add 8 for the name
                hash: String::new(),
                extra: WadEntryExtra::StaticPrefix(prefix),
            });
        }

        file.seek(SeekFrom::Start(orig_pos)).await?;
        Ok(())
    }

    async fn read(file: &mut smol::fs::File) -> Result<Self, LumpFileError> {
        file.seek(SeekFrom::Start(0)).await?;
        let (w_type, dir_size, dir_offset) = {
            let mut buffer = [0; 12];
            file.read_exact(&mut buffer).await?;

            let w_type = WadType::from(
                String::from_utf8_lossy(&buffer[0..4]).trim_matches(char::from(0))
            );
            let size = i32::from_le_bytes(buffer[4..8].try_into().unwrap()) as usize;
            let offset = i32::from_le_bytes(buffer[8..12].try_into().unwrap()) as u64;

            (w_type, size, offset)
        };

        enum LumpBuilder {
            Type(LumpType),
            Map(String),
        }
        let map_re = RegexBuilder::new(r"^E\dM\d|MAP\d\d$")
            .case_insensitive(true)
            .build()?;

        file.seek(SeekFrom::Start(dir_offset)).await?;
        let mut lump_builder_stack = vec![LumpBuilder::Type(LumpType::Global)];
        let mut data = HashMap::with_capacity(dir_size);

        fn try_map_pop(stack: &mut Vec<LumpBuilder>) {
            if let Some(top) = stack.pop() {
                match top {
                    LumpBuilder::Map(_) => {},
                    _ => stack.push(top),
                }
            }
        }

        for _ in 0..dir_size {
            let entry = LumpDirectoryEntry::read(&mut *file).await?;
            trace!(?entry, "Processing lump");

            let offset = entry.offset();
            let size = entry.size();
            let name = entry.name().to_string();

            if name.ends_with("_START") {
                try_map_pop(&mut lump_builder_stack);

                let marker = &name[0..(name.len() - 6)];
                let lump_type = LumpType::from(marker);
                if lump_type == LumpType::Unknown {
                    warn!(marker, "Unknown START lump type");
                }

                data.insert(ResourceId::from(&name), WadEntry {
                    l_type: LumpType::Marker,
                    size,
                    offset,
                    hash: name,
                    extra: WadEntryExtra::None,
                });
                lump_builder_stack.push(LumpBuilder::Type(lump_type));
            } else if name.ends_with("_END") {
                try_map_pop(&mut lump_builder_stack);
                let curr_lump_builder = lump_builder_stack.last().unwrap();

                let marker = &name[0..(name.len() - 4)];
                let lump_type = LumpType::from(marker);
                if lump_type == LumpType::Unknown {
                    warn!(marker, "Unknown END lump type");
                }
                match curr_lump_builder {
                    LumpBuilder::Type(curr_lump_type) => {
                        if lump_type != *curr_lump_type {
                            return Err(LumpFileError::MismatchedMarker { start: *curr_lump_type, end: lump_type })
                        }
                    },
                    LumpBuilder::Map { .. } => {
                        return Err(LumpFileError::MismatchedMarker { start: LumpType::Map, end: lump_type })
                    }
                }

                data.insert(ResourceId::from(&name), WadEntry {
                    l_type: LumpType::Marker,
                    size,
                    offset,
                    hash: name,
                    extra: WadEntryExtra::None,
                });
                lump_builder_stack.pop();
            } else if &name == "TEXTURE1" || &name == "TEXTURE2" {
                try_map_pop(&mut lump_builder_stack);
                Self::read_textures(file, offset as u64, &mut data).await?;
            } else if map_re.is_match(&name) { // TODO: Also check map names from MAPINFO
                try_map_pop(&mut lump_builder_stack);
                data.insert(ResourceId::from(&name), WadEntry {
                    l_type: LumpType::Map,
                    size,
                    offset,
                    hash: name.clone(),
                    extra: WadEntryExtra::None,
                });
                lump_builder_stack.push(LumpBuilder::Map(name));
            } else {
                if !Self::MAP_LUMP_NAMES.contains(&name.as_str()) {
                    try_map_pop(&mut lump_builder_stack);
                }
                match lump_builder_stack.last().unwrap() {
                    LumpBuilder::Type(l_type) => {
                        let id = if let Some(prefix) = l_type.path_prefix() {
                            ResourceId::from(prefix.join(&name))
                        } else {
                            ResourceId::from(&name)
                        };
                        data.insert(id, WadEntry {
                            l_type: *l_type,
                            size,
                            offset,
                            hash: String::new(),
                            extra: WadEntryExtra::None,
                        });
                    },
                    LumpBuilder::Map(map_name) => {
                        data.insert(PathBuf::from(map_name).join(name).into(), WadEntry {
                            l_type: LumpType::Map,
                            size,
                            offset,
                            hash: String::new(),
                            extra: WadEntryExtra::None,
                        });
                    }
                }
            }
        }
        try_map_pop(&mut lump_builder_stack);

        for entry in data.values_mut() {
            if entry.hash != "" {
                // Lump already has a hash
                continue
            }
            let mut sha256 = Sha256::new();
            smol::io::copy(
                entry.read(file).await?,
                smol::io::AssertAsync::new(&mut sha256),
            ).await?;
            entry.hash = BASE64_STANDARD.encode(sha256.finalize());
        }

        let data = data.into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect::<HashMap<_, _>>();

        Ok(Self {
            w_type,
            data,
        })
    }
}

#[derive(Debug)]
struct ZipEntry {
    l_type: LumpType,
    path: PathBuf,
    hash: String,
}

impl ZipEntry {
    async fn read_lump(&self, file: smol::fs::File) -> Result<Lump, LumpLoadError> {
        let reader = ZipFileReader::new(BufReader::new(file)).await?;
        for idx in 0..reader.file().entries().len() {
            let entry = reader.file().entries().get(idx).unwrap();
            let path = Zip::sanitize_path(entry.filename().as_str()?);
            if path == self.path {
                let entry_reader = reader.into_entry(idx).await?;
                let lump = Lump::read(self.l_type, entry_reader).await?;
                return lump.check_hash(&self.hash)
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("zip file missing entry path: '{}'", self.path.display()),
        ).into())
    }
}

#[derive(Debug)]
struct Zip {
    data: HashMap<ResourceId, Arc<ZipEntry>>,
}

impl Zip {
    fn sanitize_path(path: &str) -> PathBuf {
        path.replace('\\', "/")
            .split('/')
            .map(sanitize_filename::sanitize)
            .collect()
    }

    async fn read(file: &mut smol::fs::File) -> Result<Self, LumpFileError> {
        let mut reader = ZipFileReader::new(BufReader::new(file)).await?;
        let entry_count = reader.file().entries().len();
        let mut data = HashMap::with_capacity(entry_count);
        for idx in 0..entry_count {
            let entry = reader.file().entries().get(idx).unwrap();
            if entry.dir()? {
                continue
            }
            let path = Self::sanitize_path(entry.filename().as_str()?);

            let l_type = LumpType::for_path(&path);
            if l_type == LumpType::Unknown {
                trace!(lump = ?path, "Ignoring unknown lump type");
                continue
            }

            let id = match path.file_name().and_then(OsStr::to_str) {
                Some(name) => ResourceId::from(name),
                None => continue,
            };

            let mut sha256 = Sha256::new();
            smol::io::copy(
                reader.reader_without_entry(idx).await?,
                smol::io::AssertAsync::new(&mut sha256),
            ).await?;
            let hash = BASE64_STANDARD.encode(sha256.finalize());

            data.insert(id, Arc::new(ZipEntry {
                l_type,
                path,
                hash,
            }));
        }

        Ok(Self {
            data,
        })
    }
}

#[derive(Debug)]
enum LumpFileType {
    None,
    Wad {
        wad: Wad,
        modified: SystemTime,
    },
    Zip {
        zip: Zip,
        modified: SystemTime,
    },
}

impl LumpFileType {
    async fn read(path: &Path) -> Result<Self, LumpFileError> {
        loop {
            let mut file = smol::fs::File::open(path).await?;
            let start_modified = file.metadata().await?.modified()?;
            let file_type = match path.extension().and_then(OsStr::to_str).map(|s| s.to_lowercase()) {
                Some(ext) => {
                    match ext.as_str() {
                        "wad" | "iwad" => {
                            Self::Wad {
                                wad: Wad::read(&mut file).await?,
                                modified: start_modified,
                            }
                        },
                        "zip" | "pk3" | "pkz" | "pke" | "ipk3" => {
                            Self::Zip {
                                zip: Zip::read(&mut file).await?,
                                modified: start_modified,
                            }
                        },
                        _ => return Err(LumpFileError::UnknownFileType(path.to_string_lossy().to_string())),
                    }
                },
                None => return Err(LumpFileError::UnknownFileType(path.to_string_lossy().to_string())),
            };
            let end_modified = file.metadata().await?.modified()?;
            if start_modified != end_modified {
                debug!(?path, "Lump file modified during read, retrying");
                continue
            }
            return Ok(file_type)
        }
    }

    async fn load_lump(&self, path: &Path, id: ResourceId) -> Result<Lump, LumpLoadError> {
        match self {
            Self::None => Err(LumpLoadError::NotFound(id)),
            Self::Wad { wad, .. } => {
                let file = smol::fs::File::open(path).await?;
                wad.data.get(&id)
                    .ok_or(LumpLoadError::NotFound(id))?
                    .read_lump(file).await
            },
            Self::Zip { zip, .. } => {
                let file = smol::fs::File::open(path).await?;
                zip.data.get(&id)
                    .ok_or(LumpLoadError::NotFound(id))?
                    .read_lump(file).await
            },
        }
    }

    fn modified(&self) -> Option<SystemTime> {
        match self {
            Self::None => None,
            Self::Wad { modified, .. } |
            Self::Zip { modified, .. } => Some(*modified),
        }
    }

    fn lump_count(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Wad { wad, .. } => wad.data.len(),
            Self::Zip { zip, .. } => zip.data.len(),
        }
    }

    fn notify_watcher_remove(&self, watcher: &Arc<ResourceWatcher>) {
        let iter = watcher.watched_ids()
            .into_iter()
            .map_hashes_for_ids(self)
            .map(|(id, hash)| (id, ResourceUpdate::Removed(hash.clone())));
        watcher.notify_bulk_update(iter);
    }

    fn notify_watcher_added(&self, watcher: &Arc<ResourceWatcher>) {
        let iter = watcher.watched_ids()
            .into_iter()
            .map_hashes_for_ids(self)
            .map(|(id, hash)| (id, ResourceUpdate::Added(hash.clone())));
        watcher.notify_bulk_update(iter);
    }
}

struct LumpFileHashForIdIter<'a, I> {
    lump_file: &'a LumpFileType,
    ids: I,
}

impl<'a, I> Iterator for LumpFileHashForIdIter<'a, I>
where
    I: Iterator<Item=ResourceId>,
{
    type Item = (ResourceId, &'a String);

    fn next(&mut self) -> Option<Self::Item> {
        let id = self.ids.next()?;
        match &self.lump_file {
            LumpFileType::None => None,
            LumpFileType::Wad { wad, .. } => {
                let hash = &wad.data.get(&id)?.hash;
                Some((id, hash))
            },
            LumpFileType::Zip { zip, .. } => {
                let hash = &zip.data.get(&id)?.hash;
                Some((id, hash))
            },
        }
    }
}

impl<'a, I> ExactSizeIterator for LumpFileHashForIdIter<'a, I>
where
    I: Iterator<Item=ResourceId> + ExactSizeIterator,
{}

impl<'a, I> FusedIterator for LumpFileHashForIdIter<'a, I>
where
    I: Iterator<Item=ResourceId> + FusedIterator,
{}

trait LumpFileHashForIdIterExt {
    fn map_hashes_for_ids(self, lump_file: &LumpFileType) -> LumpFileHashForIdIter<'_, Self>
    where
        Self: Sized;
}

impl<I> LumpFileHashForIdIterExt for I
where
    I: Iterator<Item=ResourceId>
{
    #[inline(always)]
    fn map_hashes_for_ids(self, lump_file: &LumpFileType) -> LumpFileHashForIdIter<'_, Self> {
        LumpFileHashForIdIter {
            ids: self,
            lump_file,
        }
    }
}

#[derive(Debug)]
pub struct LumpFile {
    path: PathBuf,
    cache: smol::lock::RwLock<Cache<ResourceId, Arc<Lump>, LumpWeighter>>,
    inner: smol::lock::RwLock<LumpFileType>,
    watcher: RwLock<Option<Arc<ResourceWatcher>>>,
}

impl LumpFile {
    #[inline]
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, LumpFileError> {
        Self::open_impl(path.as_ref()).await
    }

    async fn open_impl(path: &Path) -> Result<Self, LumpFileError> {
        // TODO: configure cache size
        let cache = smol::lock::RwLock::new(Cache::with_weighter(
            1024,
            1024 * 1024 * 64, // 64 MB
            LumpWeighter,
        ));

        let path = path.canonicalize()?;
        let lump_file = LumpFileType::read(&path).await?;
        let inner = smol::lock::RwLock::new(lump_file);

        Ok(Self {
            path,
            cache,
            inner,
            watcher: RwLock::new(None),
        })
    }

    fn watcher_update(
        watcher: &Arc<ResourceWatcher>,
        prev_lump_file: &LumpFileType,
        new_lump_file: &LumpFileType,
    ) {
        let _watcher_lock = watcher.lock_updates();

        let watched_ids = watcher.watched_ids();

        let prev_iter = watched_ids.iter()
            .copied()
            .map_hashes_for_ids(prev_lump_file)
            .map(|(id, hash)| (id, ResourceUpdate::Removed(hash.clone())));
        watcher.notify_bulk_update(prev_iter);

        let new_iter = watched_ids.into_iter()
            .map_hashes_for_ids(new_lump_file)
            .map(|(id, hash)| (id, ResourceUpdate::Added(hash.clone())));
        watcher.notify_bulk_update(new_iter);
    }

    async fn reload_inner(
        &self,
        cache: &smol::lock::RwLockWriteGuard<'_, Cache<ResourceId, Arc<Lump>, LumpWeighter>>,
        inner: &mut smol::lock::RwLockWriteGuard<'_, LumpFileType>,
    ) -> Result<(), LumpFileError> {
        cache.clear();

        let result = LumpFileType::read(&self.path).await;
        let (new_lump_file, result) = match result {
            Ok(new_lump_file) => {
                debug!(
                    path = ?self.path, lump_count = ?new_lump_file.lump_count(),
                    "Reloaded lump file source"
                );
                (new_lump_file, Ok(()))
            },
            Err(error) => {
                error!(path = ?self.path, ?error, "Failed to reload lump file source");
                (LumpFileType::None, Err(error))
            },
        };

        {
            let watcher = self.watcher.read();
            if let Some(watcher) = watcher.as_ref() {
                Self::watcher_update(watcher, &**inner, &new_lump_file);
            }
        }
        **inner = new_lump_file;
        result
    }
}

impl ResourceSourceFile for LumpFile {
    #[inline]
    fn path(&self) -> &Path {
        &self.path
    }

    fn reload(&self) {
        trace!(path = ?self.path, "Lump file reload triggered by file watcher");
        future::block_on(async {
            let cache = self.cache.write().await;
            let mut inner = self.inner.write().await;
            let _ = self.reload_inner(&cache, &mut inner).await;
        });
    }

    fn invalidate(&self) {
        future::block_on(async {
            let cache = self.cache.write().await;
            let mut inner = self.inner.write().await;
            cache.clear();
            {
                let watcher = self.watcher.read();
                if let Some(watcher) = watcher.as_ref() {
                    Self::watcher_update(watcher, &*inner, &LumpFileType::None);
                }
            }
            *inner = LumpFileType::None;
        });
    }
}

#[async_trait]
impl ResourceSource for LumpFile {
    async fn find_data(
        &self,
        id: ResourceId,
        _src_type: ResourceLoaderSourceType,
        _src_select: ResourceIdSelectSlice<'_>,
    ) -> ResourceMetadataResult {
        loop {
            let start_modified = 'check_cache: {
                let cache = self.cache.read().await;
                let entry_result = cache.entry_async(
                    &id,
                    |_, lump| EntryAction::Retain(lump.clone()),
                ).await;
                let entry = match entry_result {
                    EntryResult::Retained(lump) => {
                        let hash = lump.hash.clone();
                        let lump_handle = LumpDataHandle::from(lump.clone());
                        return Ok(vec![ResourceMetadata::new(lump_handle, hash)])
                    },
                    EntryResult::Vacant(entry) => entry,
                    _ => unreachable!(),
                };

                let inner = self.inner.read().await;
                let lump = match inner.load_lump(&self.path, id).await {
                    Ok(lump) => Arc::new(lump),
                    Err(LumpLoadError::MismatchedHash { actual, expected }) => {
                        trace!(path = ?self.path, %id, %actual, %expected, "Mismatched hashed, triggering lump file reload");
                        break 'check_cache inner.modified()
                    },
                    Err(e) => return Err(e.into()),
                };

                let _ = entry.insert(lump.clone());
                let hash = lump.hash.clone();
                let lump_handle = LumpDataHandle::from(lump);
                return Ok(vec![ResourceMetadata::new(lump_handle, hash)])
            };

            let mut cache = self.cache.write().await;
            let mut inner = self.inner.write().await;

            if start_modified != inner.modified() {
                // 'inner' was already reloaded between lock acquires, attempt to read again
                continue
            }

            self.reload_inner(&mut cache, &mut inner).await?;
        }
    }

    fn set_watcher(&self, new_watcher: Option<Arc<ResourceWatcher>>) {
        let inner = self.inner.read_blocking();
        let mut old_watcher = self.watcher.write();
        if let Some(old_watcher) = old_watcher.as_ref() {
            inner.notify_watcher_remove(old_watcher);
        }
        if let Some(new_watcher) = &new_watcher {
            inner.notify_watcher_added(new_watcher);
        }
        *old_watcher = new_watcher;
    }
}

#[derive(Educe)]
#[educe(Debug)]
pub struct ListSourcesCommand {
    #[educe(Debug(ignore))]
    lump_files: ResourceSourceFilesHandle<LumpFile>,
}

impl ListSourcesCommand {
    #[inline]
    pub fn new(lump_files: ResourceSourceFilesHandle<LumpFile>) -> Self {
        Self {
            lump_files,
        }
    }
}

#[async_trait]
impl Command for ListSourcesCommand {
    async fn handle(&self, parameters: &[String]) -> Result<(), CommandError> {
        ParamCountCheck::Equal(0).check(parameters.len() as u32)?;

        info!("Lump Sources:");
        for (idx, (_, lump_file)) in self.lump_files.read().iter().enumerate() {
            info!("{idx}: {:?}", lump_file.path());
        }

        Ok(())
    }
}

#[derive(Educe)]
#[educe(Debug)]
pub struct MoveSourceCommand {
    #[educe(Debug(ignore))]
    lump_files: ResourceSourceFilesHandle<LumpFile>,
}

impl MoveSourceCommand {
    #[inline]
    pub fn new(lump_files: ResourceSourceFilesHandle<LumpFile>) -> Self {
        Self {
            lump_files,
        }
    }
}

#[async_trait]
impl Command for MoveSourceCommand {
    async fn handle(&self, parameters: &[String]) -> Result<(), CommandError> {
        ParamCountCheck::Equal(2).check(parameters.len() as u32)?;

        let src_idx = parameters[0].parse::<usize>()
            .map_err(|_| CommandError::InvalidParameter(parameters[0].clone()))?;
        let dst_idx = parameters[1].parse::<usize>()
            .map_err(|_| CommandError::InvalidParameter(parameters[1].clone()))?;

        let mut lump_files = self.lump_files.write();
        let len = lump_files.len();
        if src_idx >= len {
            return Err(CommandError::InvalidParameter(format!("{src_idx} must be < {len}")))
        }
        if dst_idx >= len {
            return Err(CommandError::InvalidParameter(format!("{dst_idx} must be < {len}")))
        }
        let dst_idx = if src_idx < dst_idx {
            // adjust if inserting after the removal
            dst_idx - 1
        } else {
            dst_idx
        };

        let (src_id, source) = lump_files.remove(src_idx);
        lump_files.insert_with_id(dst_idx, src_id, source);
        info!("Moved {src_idx} => {dst_idx}");

        Ok(())
    }
}

#[derive(Educe)]
#[educe(Debug)]
pub struct AddSourceCommand {
    #[educe(Debug(ignore))]
    lump_files: ResourceSourceFilesHandle<LumpFile>,
}

impl AddSourceCommand {
    #[inline]
    pub fn new(lump_files: ResourceSourceFilesHandle<LumpFile>) -> Self {
        Self {
            lump_files,
        }
    }
}

#[async_trait]
impl Command for AddSourceCommand {
    async fn handle(&self, parameters: &[String]) -> Result<(), CommandError> {
        ParamCountCheck::Range { min: 1, max: 2 }.check(parameters.len() as u32)?;

        let (idx, path) = match parameters.len() {
            1 => (None, PathBuf::from(&parameters[0])),
            2 => {
                let idx = parameters[0].parse::<usize>()
                    .map_err(|_| CommandError::InvalidParameter(parameters[0].clone()))?;
                (Some(idx), PathBuf::from(&parameters[1]))
            },
            _ => unreachable!(),
        };

        let lump_file = LumpFile::open(path).await
            .map_err(|error| CommandError::CommandFailure(Box::new(error)))?;

        match idx {
            Some(idx) => {
                let mut lump_files = self.lump_files.write();
                let len = lump_files.len();
                if idx > len {
                    return Err(CommandError::InvalidParameter(format!("{idx} must be < {len}")))
                }
                let path = lump_file.path.clone();
                lump_files.insert(idx, lump_file);
                info!("Added {idx}: {path:?}");
            },
            None => {
                let path = lump_file.path.clone();
                self.lump_files.write().push(lump_file);
                info!("Added {path:?}");
            },
        }

        Ok(())
    }
}

#[derive(Educe)]
#[educe(Debug)]
pub struct RemoveSourceCommand {
    #[educe(Debug(ignore))]
    lump_files: ResourceSourceFilesHandle<LumpFile>,
}

impl RemoveSourceCommand {
    #[inline]
    pub fn new(lump_files: ResourceSourceFilesHandle<LumpFile>) -> Self {
        Self {
            lump_files,
        }
    }
}

#[async_trait]
impl Command for RemoveSourceCommand {
    async fn handle(&self, parameters: &[String]) -> Result<(), CommandError> {
        ParamCountCheck::Equal(1).check(parameters.len() as u32)?;

        let idx = parameters[0].parse::<usize>()
            .map_err(|_| CommandError::InvalidParameter(parameters[0].clone()))?;

        let mut lump_files = self.lump_files.write();
        let len = lump_files.len();
        if idx > len {
            return Err(CommandError::InvalidParameter(format!("{idx} must be < {len}")))
        }

        let (_, source) = lump_files.remove(idx);
        info!("Removed {idx}: {:?}", source.path);

        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MarkerLump;

impl ResourceDefaultLoader for MarkerLump {
    type Loader = MarkerLumpLoader;

    fn default_loader() -> Self::Loader {
        MarkerLumpLoader
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MarkerLumpLoader;

#[async_trait]
impl ResourceLoader for MarkerLumpLoader {
    type Output = MarkerLump;
    type Key = ();

    async fn load(
        &self,
        _data: ResourceLoadDataSet,
        _ctx: &ResourceLoadContext,
    ) -> Result<Box<MarkerLump>, ResourceLoadError> {
        // Marker lumps don't actually have data
        Ok(Box::new(MarkerLump))
    }

    #[inline(always)]
    fn key(&self) -> Self::Key {
        ()
    }
}