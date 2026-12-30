use std::io::{Error, ErrorKind, Read};

// The optional candidate heads are small flat f32 sidecars, not target tensors.
pub(super) fn load<const N: usize>(name: &str) -> std::io::Result<Option<[f32; N]>> {
    let Some(path) = std::env::var_os(name) else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.take((N * 4 + 1) as u64).read_to_end(&mut bytes)?;
    if bytes.len() != N * 4 {
        return Err(Error::new(ErrorKind::InvalidData, format!("expected {N} f32 values in {name}")));
    }
    let weights: [f32; N] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()));
    if !weights.iter().all(|x| x.is_finite() && x.abs() < 1000.0) {
        return Err(Error::new(ErrorKind::InvalidData, format!("invalid weights in {name}")));
    }
    Ok(Some(weights))
}
