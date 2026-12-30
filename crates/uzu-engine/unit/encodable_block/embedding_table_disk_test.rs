use std::{panic::AssertUnwindSafe, path::PathBuf, sync::Arc};

use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::cpu::Cpu,
    encodable_block::embedding_table_disk::{EmbeddingTableDisk, EmbeddingTableDiskError, SharedFiles, start_lookup},
    safetensors::{ParameterLoader, ParameterLoaderError},
    tests::helpers::create_context,
};

const NUM_ROWS: u32 = 37;
const ROW_DIM: u32 = 6;
const ROW_SIZE: usize = ROW_DIM as usize * 2;

#[cfg(backend = "metal")]
#[uzu_test]
fn gguf_q5_disk_offsets_and_high_bits() {
    let dir = std::env::temp_dir().join(format!("uzu-q5-{}-{}", std::process::id(), rand::random::<u64>()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("model.safetensors");
    let mut gguf = vec![0u8; 32];
    gguf[..8].copy_from_slice(b"GGUF\x03\0\0\0");
    let mut expected = Vec::new();
    for row in 0..3 {
        let mut values = Vec::new();
        for group in 0..4 {
            let d = (row + 1) as f32 * 0.25;
            gguf.extend(half::f16::from_f32(d).to_le_bytes());
            let high = 0xa55a970bu32.rotate_left(group + row);
            gguf.extend(high.to_le_bytes());
            gguf.extend((0..16u8).map(|i| i | ((15 - i) << 4)));
            for i in 0..32 {
                let q = if i < 16 {
                    i
                } else {
                    31 - i
                };
                let v = q as f32 + (high >> i & 1) as f32 * 16.0 - 16.0;
                values.extend(bf16::from_f32(v * d).to_le_bytes());
            }
        }
        expected.push(values);
    }
    let index = serde_json::json!({
        "file_bytes": gguf.len(),
        "tensors": {"records": {"dtype":"U8", "shape":[3, 88], "data_offsets":[32, gguf.len()]}}
    });
    let header = serde_json::to_vec(&serde_json::json!({"__metadata__":{"uzu.gguf.v1":index.to_string()}})).unwrap();
    std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header].concat()).unwrap();
    let companion = dir.join("model.gguf");
    std::fs::write(&companion, &gguf).unwrap();
    let context = create_context::<Cpu>();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.unwrap();
        assert!(loader.assert_all_tensors_read().is_err());
        let table = EmbeddingTableDisk::load(3, 256, &loader.tree(), &mut SharedFiles::default()).await.unwrap();
        loader.assert_all_tensors_read().unwrap();
        for ids in [[2, 0, 2], [0, 1, 2]] {
            let actual = start_lookup(&[(&table, ids)], None).finish().unwrap();
            assert_eq!(actual[0], ids.map(|row| expected[row as usize].clone()).concat());
        }
        std::fs::write(&companion, &gguf[..gguf.len() - 1]).unwrap();
        assert!(matches!(
            ParameterLoader::<Cpu>::new(&path, &context).await,
            Err(ParameterLoaderError::InvalidGguf(_))
        ));
    });
    std::fs::remove_file(companion).unwrap();
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

/// Row `index` holds `index * 100 + column` so any misread is attributable.
fn row(index: u32) -> Vec<u8> {
    (0..ROW_DIM).flat_map(|column| bf16::from_f32((index * 100 + column) as f32).to_le_bytes()).collect()
}

fn write_table(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("uzu-{name}-{}.safetensors", std::process::id()));
    let bytes = (0..NUM_ROWS).flat_map(row).collect::<Vec<u8>>();
    let header = serde_json::to_vec(&serde_json::json!({
        "ngram_embedding.records": {"dtype": "U8", "shape": [NUM_ROWS, ROW_SIZE], "data_offsets": [0, bytes.len()]}
    }))
    .expect("safetensors header");
    std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &bytes].concat())
        .expect("write safetensors");
    path
}

/// Loads the table and drops the loader, so what comes back only has the
/// duplicated descriptor to read from.
fn load_table(name: &str) -> (EmbeddingTableDisk, PathBuf) {
    let path = write_table(name);
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let table = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let table = EmbeddingTableDisk::load(
            NUM_ROWS,
            ROW_SIZE,
            &loader.tree().subtree("ngram_embedding"),
            &mut SharedFiles::default(),
        )
        .await
        .expect("load table");
        loader.assert_all_tensors_read().expect("claim marks the tensor as read");
        table
    });
    (table, path)
}

#[uzu_test]
fn load_shares_file_handles() {
    let path = write_table("ngram-table-shared");
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let (first, second, separate) = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        let load = async |files: &mut SharedFiles| {
            EmbeddingTableDisk::load(NUM_ROWS, ROW_SIZE, &tree, files).await.expect("load table")
        };
        let mut files = SharedFiles::default();
        let first = load(&mut files).await;
        let second = load(&mut files).await;
        let separate = load(&mut SharedFiles::default()).await;
        (first, second, separate)
    });
    std::fs::remove_file(&path).expect("remove safetensors");

    assert!(Arc::ptr_eq(&first.file, &second.file), "tables loaded with the same `SharedFiles` share a handle");
    assert!(!Arc::ptr_eq(&first.file, &separate.file), "tables loaded with different `SharedFiles` don't");
}

fn lookup(query: &[(&EmbeddingTableDisk, impl AsRef<[u32]>)]) -> std::io::Result<Vec<Vec<u8>>> {
    start_lookup(query, None).finish()
}

#[uzu_test]
fn lookup_reads_rows_after_loader_and_file_are_gone() {
    let (table, path) = load_table("ngram-table");
    std::fs::remove_file(&path).expect("remove safetensors");

    let ids = [0, NUM_ROWS - 1, 5, 5, 17];
    let rows = lookup(&[(&table, ids)]).expect("lookup").pop().unwrap();
    assert_eq!(rows.len(), ids.len() * ROW_SIZE);
    for (&id, actual) in ids.iter().zip(rows.as_chunks::<ROW_SIZE>().0) {
        assert_eq!(actual, row(id).as_slice(), "row {id}");
    }
}

#[uzu_test]
fn lookup_keeps_lookups_in_order() {
    let (table, path) = load_table("ngram-table-many");
    std::fs::remove_file(&path).expect("remove safetensors");

    let lookups = [(&table, vec![9, 2, 9]), (&table, vec![]), (&table, vec![2, 30])];
    let rows = lookup(&lookups).expect("lookup");
    assert_eq!(rows.len(), lookups.len());
    for ((_, ids), rows) in lookups.iter().zip(&rows) {
        assert_eq!(*rows, ids.iter().flat_map(|&id| row(id)).collect::<Vec<_>>());
    }
}

#[uzu_test]
fn lookup_reuses_rows_read_ahead() {
    let (table, path) = load_table("ngram-table-ahead");
    std::fs::remove_file(&path).expect("remove safetensors");

    let lookups = [(&table, vec![9, 2, 9]), (&table, vec![2, 30])];
    let ahead = start_lookup(&[(&table, [30, 4, 9])], None);
    let rows = start_lookup(&lookups, Some(ahead)).finish().expect("lookup");
    assert_eq!(rows, lookup(&lookups).expect("lookup"));
}

#[uzu_test]
fn lookup_snapshots_cache_hits_across_collisions_and_read_ahead() {
    let (table, path) = load_table("ngram-table-collision");
    std::fs::remove_file(&path).expect("remove safetensors");
    table.cache.lock().tags.truncate(2);
    lookup(&[(&table, [1])]).unwrap();
    let ahead = start_lookup(&[(&table, [1, 2])], None);
    let pending = start_lookup(&[(&table, [1, 2, 3, 1])], Some(ahead));
    assert_eq!(pending.unique_index.len(), 2);
    lookup(&[(&table, [5])]).unwrap();
    assert_eq!(pending.finish().unwrap()[0], [1, 2, 3, 1].into_iter().flat_map(row).collect::<Vec<_>>());
    let cached = start_lookup(&[(&table, [2, 3])], None);
    assert!(cached.reads.is_empty());
    assert_eq!(cached.finish().unwrap()[0], [row(2), row(3)].concat());
}

#[uzu_test]
fn lookup_rejects_out_of_range_id() {
    let (table, path) = load_table("ngram-table-range");
    std::fs::remove_file(&path).expect("remove safetensors");

    let result = std::panic::catch_unwind(AssertUnwindSafe(|| lookup(&[(&table, [NUM_ROWS])])));
    assert!(result.is_err(), "id equal to the row count must not be read");
}

#[uzu_test]
fn load_rejects_wrong_shape_without_claiming() {
    let path = write_table("ngram-table-shape");
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        let result = EmbeddingTableDisk::load(NUM_ROWS, ROW_SIZE + 1, &tree, &mut SharedFiles::default()).await;
        assert!(matches!(
            result,
            Err(EmbeddingTableDiskError::ParameterLoaderError(ParameterLoaderError::InvalidTensor { .. }))
        ));
        assert!(
            matches!(loader.assert_all_tensors_read(), Err(ParameterLoaderError::UnreadTensors(_))),
            "a failed claim must leave the tensor unread"
        );
    });
    std::fs::remove_file(&path).expect("remove safetensors");
}
