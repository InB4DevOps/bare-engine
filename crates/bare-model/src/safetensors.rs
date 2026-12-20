use std::collections::{hash_map::Entry, HashMap};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

use bare_runtime::comm::ShardConfig;
use serde::{de, Deserialize, Deserializer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
    F16,
    F8E4M3,
    U8,
    I32,
    I64,
    Bool,
}

impl DType {
    pub fn from_str_tag(tag: &str) -> Result<Self, String> {
        match tag {
            "F32" => Ok(DType::F32),
            "BF16" => Ok(DType::BF16),
            "F16" => Ok(DType::F16),
            "F8_E4M3" => Ok(DType::F8E4M3),
            "U8" => Ok(DType::U8),
            "I32" => Ok(DType::I32),
            "I64" => Ok(DType::I64),
            "BOOL" => Ok(DType::Bool),
            other => Err(format!("unsupported safetensors dtype: {other}")),
        }
    }

    pub fn element_size_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::F8E4M3 | DType::U8 | DType::Bool => 1,
            DType::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub meta: &'a TensorMeta,
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn numel(&self) -> usize {
        self.meta.shape.iter().product()
    }

    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    pub fn expect_dtype(&self, expected: DType) -> Result<(), String> {
        if self.meta.dtype != expected {
            return Err(format!(
                "tensor '{}' dtype mismatch: expected {:?}, got {:?}",
                self.meta.name, expected, self.meta.dtype
            ));
        }
        Ok(())
    }

    pub fn expect_shape(&self, expected: &[usize]) -> Result<(), String> {
        if self.meta.shape.as_slice() != expected {
            return Err(format!(
                "tensor '{}' shape mismatch: expected {:?}, got {:?}",
                self.meta.name, expected, self.meta.shape
            ));
        }
        Ok(())
    }
}

pub struct MmapFile {
    ptr: *mut libc::c_void,
    len: usize,
}

// SAFETY: `MmapFile` uniquely owns a `PROT_READ`, `MAP_PRIVATE` mapping. The mapping is
// never written through this type (only `as_slice(&self) -> &[u8]` is exposed), so
// sharing it between threads is equivalent to sharing a `&[u8]`. `munmap` happens once,
// in `Drop`, which requires ownership, so no borrowed slice can outlive the mapping.
// (Concurrent truncation of the file by another process can SIGBUS any mmap reader; that
// is outside Rust's memory model and independent of these impls.)
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let file =
            File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("failed to stat {}: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
            });
        }
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!(
                "mmap failed for {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self { ptr, len })
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            unsafe {
                let _ = libc::munmap(self.ptr, self.len);
            }
        }
    }
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

// Unlike deserializing a JSON object into a HashMap, MapAccess exposes every
// key occurrence. Ignore excluded values without interpreting tensor metadata.
type SelectTensor<'a> = dyn Fn(&str) -> Result<bool, String> + 'a;

struct SelectedHeader<'a> {
    select: &'a SelectTensor<'a>,
}

impl<'de> de::Visitor<'de> for SelectedHeader<'_> {
    type Value = HashMap<String, serde_json::Value>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a safetensors header object")
    }

    fn visit_map<A: de::MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
        let mut tensors = HashMap::new();
        while let Some(name) = entries.next_key::<String>()? {
            if !(self.select)(&name).map_err(de::Error::custom)? {
                entries.next_value::<de::IgnoredAny>()?;
                continue;
            }
            match tensors.entry(name) {
                Entry::Occupied(entry) => {
                    return Err(de::Error::custom(format!("duplicate tensor {}", entry.key())));
                }
                Entry::Vacant(entry) => {
                    entry.insert(entries.next_value()?);
                }
            }
        }
        Ok(tensors)
    }
}

pub struct SafetensorsArchive {
    path: std::path::PathBuf,
    mmap: MmapFile,
    data_start: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsArchive {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        Self::open_impl(path.as_ref(), None)
    }

    pub(crate) fn open_selected(path: &Path, select: &SelectTensor<'_>) -> Result<Self, String> {
        Self::open_impl(path, Some(select))
    }

    fn open_impl(path: &Path, select: Option<&SelectTensor<'_>>) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        if bytes.len() < 8 {
            return Err(format!(
                "safetensors file {} too small ({} bytes)",
                path.display(),
                bytes.len()
            ));
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        // Bound strict inventory scans before touching even the header pages.
        // The safetensors format's reference implementation uses this same cap.
        const MAX_HEADER_BYTES: u64 = 100_000_000;
        if select.is_some() && header_len > MAX_HEADER_BYTES {
            return Err(format!(
                "{}: safetensors header exceeds {MAX_HEADER_BYTES}-byte limit",
                path.display()
            ));
        }
        let header_len =
            usize::try_from(header_len).map_err(|_| "safetensors header length overflow")?;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| String::from("safetensors header length overflow"))?;
        if data_start > bytes.len() {
            return Err(format!(
                "safetensors header ({data_start} bytes) exceeds file size ({})",
                bytes.len()
            ));
        }

        let header_json = std::str::from_utf8(&bytes[8..data_start])
            .map_err(|e| format!("invalid UTF-8 in safetensors header: {e}"))?;
        let raw_map = if let Some(select) = select {
            let mut reader = serde_json::Deserializer::from_str(header_json);
            let tensors = reader
                .deserialize_map(SelectedHeader { select })
                .map_err(|e| format!("{}: invalid safetensors header: {e}", path.display()))?;
            reader
                .end()
                .map_err(|e| format!("{}: invalid safetensors header: {e}", path.display()))?;
            tensors
        } else {
            serde_json::from_str(header_json)
                .map_err(|e| format!("failed to parse safetensors header JSON: {e}"))?
        };

        let payload_len = bytes.len() - data_start;
        let mut tensors = HashMap::with_capacity(raw_map.len());

        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let raw: RawTensorEntry = serde_json::from_value(val)
                .map_err(|e| format!("invalid metadata for tensor '{name}': {e}"))?;
            let dtype = DType::from_str_tag(&raw.dtype).map_err(|e| match select {
                Some(_) => format!("tensor '{name}' in {}: {e}", path.display()),
                None => e,
            })?;
            let start = raw.data_offsets[0];
            let end = raw.data_offsets[1];
            if start > end || end > payload_len {
                return Err(format!(
                    "tensor '{name}' offsets [{start}, {end}) out of bounds (payload {payload_len})"
                ));
            }
            let expected_bytes = raw
                .shape
                .iter()
                .try_fold(dtype.element_size_bytes(), |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("tensor '{name}' shape overflow"))?;
            if end - start != expected_bytes {
                return Err(format!(
                    "tensor '{name}' byte length {} != expected {} for {:?} {:?}",
                    end - start,
                    expected_bytes,
                    dtype,
                    raw.shape
                ));
            }
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name,
                    dtype,
                    shape: raw.shape,
                    data_offsets: (start, end),
                },
            );
        }

        if select.is_some() {
            let mut ranges: Vec<_> = tensors.values()
                .filter(|t| t.data_offsets.0 < t.data_offsets.1)
                .collect();
            ranges.sort_unstable_by_key(|t| t.data_offsets);
            for pair in ranges.windows(2) {
                if pair[0].data_offsets.1 > pair[1].data_offsets.0 {
                    return Err(format!("overlapping tensors {} and {} in {}",
                        pair[0].name, pair[1].name, path.display()));
                }
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            data_start,
            tensors,
        })
    }

    pub fn file_path(&self) -> &Path {
        &self.path
    }

    pub fn tensor_file_offset(&self, view: &TensorView<'_>) -> u64 {
        let base = self.mmap.as_slice().as_ptr() as usize;
        let ptr = view.data.as_ptr() as usize;
        (ptr - base) as u64
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn file_size_bytes(&self) -> usize {
        self.mmap.len()
    }

    pub(crate) fn payload_len(&self) -> usize {
        self.mmap.len() - self.data_start
    }

    pub fn raw_file_slice(&self) -> &[u8] {
        self.mmap.as_slice()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Result<TensorView<'_>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let (s, e) = meta.data_offsets;
        let data = &self.mmap.as_slice()[self.data_start + s..self.data_start + e];
        Ok(TensorView { meta, data })
    }

    pub fn shard_row_range(total_rows: usize, shard: ShardConfig) -> Result<(usize, usize), String> {
        if shard.world_size == 0 || shard.rank >= shard.world_size {
            return Err(format!("invalid shard config: {:?}", shard));
        }
        if !total_rows.is_multiple_of(shard.world_size) {
            return Err(format!(
                "cannot evenly shard {total_rows} rows across world_size {}",
                shard.world_size
            ));
        }
        let rows_per_rank = total_rows / shard.world_size;
        let start = shard.rank * rows_per_rank;
        Ok((start, start + rows_per_rank))
    }

    pub fn sharded_view(&self, name: &str, shard: ShardConfig) -> Result<TensorView<'_>, String> {
        let view = self.get(name)?;
        if shard.world_size == 1 {
            return Ok(view);
        }
        let total_rows = *view
            .meta
            .shape
            .first()
            .ok_or_else(|| format!("cannot shard scalar tensor '{name}'"))?;
        let (start_row, end_row) = Self::shard_row_range(total_rows, shard)?;
        let row_stride_bytes = view.data.len() / total_rows;
        let byte_start = start_row * row_stride_bytes;
        let byte_end = end_row * row_stride_bytes;
        Ok(TensorView {
            meta: view.meta,
            data: &view.data[byte_start..byte_end],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_synthetic_safetensors_and_shards() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("bare_test_{}.safetensors", std::process::id()));
        let header = r#"{"w":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]}}"#;
        let hdr_bytes = header.as_bytes();
        let mut f = File::create(&path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_bytes).unwrap();
        for i in 0..8u32 {
            f.write_all(&(i as f32).to_le_bytes()).unwrap();
        }
        drop(f);

        let st = SafetensorsArchive::open(&path).unwrap();
        assert_eq!(st.len(), 1);
        let full = st.get("w").unwrap();
        assert_eq!(full.numel(), 8);
        assert_eq!(full.byte_len(), 32);

        let s0 = st.sharded_view("w", ShardConfig::new(0, 2).unwrap()).unwrap();
        let s1 = st.sharded_view("w", ShardConfig::new(1, 2).unwrap()).unwrap();
        assert_eq!(s0.byte_len(), 16);
        assert_eq!(s1.byte_len(), 16);
        let first_s1 = f32::from_le_bytes(s1.data[0..4].try_into().unwrap());
        assert_eq!(first_s1, 4.0);

        let _ = std::fs::remove_file(&path);
    }
}
