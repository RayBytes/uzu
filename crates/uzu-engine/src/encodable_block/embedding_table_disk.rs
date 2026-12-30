use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use thiserror::Error;

use crate::{
    backends::Backend,
    safetensors::{ParameterLoaderError, ParameterTree},
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    data_type::DataType,
    utils::file::{self, open_random_access},
};

/// Like [`EmbeddingTable`](super::embedding_table::EmbeddingTable), but stored on disk (used for ngram embeddings).
#[cfg(not(target_arch = "wasm32"))]
pub struct EmbeddingTableDisk {
    file: Arc<std::fs::File>,
    range: std::range::Range<u64>,
    num_rows: u32,
    row_size: usize,
    gguf_q5: bool,
    cache: parking_lot::Mutex<RowCache>,
}

/// Immutable n-gram records are much smaller than an OS page (69 bytes on Qwen4).
/// Direct mapping bounds memory and lets a collision evict a row without invalidating a pending lookup.
#[cfg(not(target_arch = "wasm32"))]
struct RowCache {
    tags: Vec<u32>,
    bytes: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
impl RowCache {
    fn new(
        num_rows: u32,
        row_size: usize,
    ) -> Self {
        const BYTES: usize = 16 * 1024 * 1024;
        let slots = (num_rows as usize).min(BYTES / (row_size + size_of::<u32>()));
        Self {
            tags: vec![u32::MAX; slots],
            bytes: vec![0; slots * row_size],
        }
    }

    fn slot(
        &mut self,
        id: u32,
        row_size: usize,
    ) -> Option<(&mut u32, &mut [u8])> {
        let index = (id as usize).checked_rem(self.tags.len())?;
        let offset = index * row_size;
        Some((&mut self.tags[index], &mut self.bytes[offset..offset + row_size]))
    }
}

// Uninhabited type on wasm
#[cfg(target_arch = "wasm32")]
pub enum EmbeddingTableDisk {}

#[derive(Default)]
pub struct SharedFiles {
    #[cfg(not(target_arch = "wasm32"))]
    files: HashMap<PathBuf, Arc<std::fs::File>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SharedFiles {
    fn open(
        &mut self,
        path: &Path,
    ) -> io::Result<Arc<std::fs::File>> {
        if let Some(file) = self.files.get(path) {
            return Ok(file.clone());
        }
        let file = Arc::new(open_random_access(path)?);
        self.files.insert(path.to_path_buf(), file.clone());
        Ok(file)
    }
}

#[derive(Debug, Error)]
pub enum EmbeddingTableDiskError<B: Backend> {
    #[error("On-disk embedding tables are not supported on this platform")]
    UnsupportedPlatform,
    #[error("ParameterLoader error: {0}")]
    ParameterLoaderError(#[from] ParameterLoaderError<B>),
    #[error("Failed to open table: {0}")]
    Open(#[source] io::Error),
}

#[cfg(target_arch = "wasm32")]
impl EmbeddingTableDisk {
    pub async fn load<B: Backend>(
        _: u32,
        _: usize,
        _: &ParameterTree<'_, B>,
        _: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        Err(EmbeddingTableDiskError::UnsupportedPlatform)
    }
}

#[cfg(target_arch = "wasm32")]
pub struct PendingLookup<'a>(std::marker::PhantomData<&'a EmbeddingTableDisk>);

#[cfg(target_arch = "wasm32")]
pub fn start_lookup<'a>(
    lookups: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)],
    _: Option<PendingLookup<'a>>,
) -> PendingLookup<'a> {
    match lookups.first() {
        None => PendingLookup(std::marker::PhantomData),
        Some((table, _)) => match **table {},
    }
}

#[cfg(target_arch = "wasm32")]
impl PendingLookup<'_> {
    pub fn finish(self) -> io::Result<Vec<Vec<u8>>> {
        Ok(Vec::new())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl EmbeddingTableDisk {
    pub async fn load<B: Backend>(
        num_rows: u32,
        row_size: usize,
        tree: &ParameterTree<'_, B>,
        files: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        // Q5_0 stores a half, a bit plane and 16 pairs of nibbles per 32 values.
        let gguf_q5 = tree.is_gguf("records");
        let row_size = if gguf_q5 {
            4 * 22
        } else {
            row_size
        };
        let region = tree.claim("records", &[num_rows, row_size as u32], DataType::U8)?;
        let file = files.open(&region.path).map_err(EmbeddingTableDiskError::Open)?;
        Ok(Self {
            file,
            range: region.range,
            num_rows,
            row_size,
            gguf_q5,
            cache: parking_lot::Mutex::new(RowCache::new(num_rows, row_size)),
        })
    }

    fn offset(
        &self,
        id: u32,
    ) -> u64 {
        assert!(id < self.num_rows, "n-gram id {id} out of range for a table with {} rows", self.num_rows);
        self.range.start + id as u64 * self.row_size as u64
    }
}

/// Reads only the rows `ahead` doesn't.
#[cfg(not(target_arch = "wasm32"))]
pub fn start_lookup<'a>(
    query: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)],
    ahead: Option<PendingLookup<'a>>,
) -> PendingLookup<'a> {
    let PendingLookup {
        mut unique_index,
        mut reads,
        ..
    } = ahead.unwrap_or_default();
    let mut new_reads = Vec::new();
    let tables = query
        .iter()
        .map(|(table, ids)| {
            let ids = ids.as_ref();
            let mut rows = vec![0; ids.len() * table.row_size];
            let mut misses = Vec::new();
            let mut cache = table.cache.lock();
            for (position, &id) in ids.iter().enumerate() {
                let offset = table.offset(id);
                let start = position * table.row_size;
                if let Some((tag, bytes)) = cache.slot(id, table.row_size)
                    && *tag == id
                {
                    rows[start..start + table.row_size].copy_from_slice(bytes);
                    continue;
                }
                let next = unique_index.len();
                let index = *unique_index.entry((Arc::as_ptr(&table.file).addr(), offset)).or_insert_with(|| {
                    new_reads.push((table.file.clone(), offset, vec![0u8; table.row_size]));
                    next
                });
                misses.push((start, id, index));
            }
            TableLookup {
                table,
                rows,
                misses,
            }
        })
        .collect();
    if !new_reads.is_empty() {
        reads.push(file::start_read_exact_at(new_reads));
    }
    PendingLookup {
        tables,
        unique_index,
        reads,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct PendingLookup<'a> {
    tables: Vec<TableLookup<'a>>,
    /// (file address, offset) to row index in `reads`.
    unique_index: HashMap<(usize, u64), usize>,
    reads: Vec<file::PendingRead>,
}

#[cfg(not(target_arch = "wasm32"))]
struct TableLookup<'a> {
    table: &'a EmbeddingTableDisk,
    rows: Vec<u8>,
    /// Output byte offset, n-gram id, index into the concatenated read results.
    misses: Vec<(usize, u32, usize)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingLookup<'_> {
    /// Returns each table's rows in id order.
    pub fn finish(self) -> io::Result<Vec<Vec<u8>>> {
        let mut unique_rows = Vec::new();
        for read in self.reads {
            unique_rows.extend(read.wait()?);
        }
        let outputs = self
            .tables
            .into_iter()
            .map(|mut lookup| {
                let size = lookup.table.row_size;
                let mut cache = lookup.table.cache.lock();
                for (start, id, index) in lookup.misses {
                    let row = &unique_rows[index];
                    lookup.rows[start..start + size].copy_from_slice(row);
                    if let Some((tag, bytes)) = cache.slot(id, size) {
                        *tag = id;
                        bytes.copy_from_slice(row);
                    }
                }
                drop(cache);
                if lookup.table.gguf_q5 {
                    decode_q5_0(&lookup.rows)
                } else {
                    lookup.rows
                }
            })
            .collect();
        Ok(outputs)
    }
}

/// Keep the disk cache compressed. Only the requested PLE rows are expanded.
#[cfg(not(target_arch = "wasm32"))]
fn decode_q5_0(blocks: &[u8]) -> Vec<u8> {
    use half::{bf16, f16};
    debug_assert!(blocks.len().is_multiple_of(22));
    let mut result = vec![0; blocks.len() / 22 * 64];
    for (block, out) in blocks.chunks_exact(22).zip(result.chunks_exact_mut(64)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
        for (i, dst) in out.chunks_exact_mut(2).enumerate() {
            let q = (block[6 + i % 16] >> (i / 16 * 4)) & 15;
            let code = q | (((high >> i) & 1) as u8) << 4;
            dst.copy_from_slice(&bf16::from_f32(d * (code as i32 - 16) as f32).to_le_bytes());
        }
    }
    result
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/encodable_block/embedding_table_disk_test.rs"]
mod tests;
