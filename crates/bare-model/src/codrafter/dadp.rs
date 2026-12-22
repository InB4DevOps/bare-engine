//! `.dadp` (`BAREDAD1`) sidecar persistence format.
//!
//! One deterministic, versioned, little-endian sidecar sits beside each `.bssd`
//! conversation state: `<dir>/<stem>-dadp.dadp`. The header binds the sidecar to the
//! exact `(model, target adapter, drafter)` triple plus LoRA rank, hidden size, step
//! count, last token position, and rolling gate statistics. The payload holds the
//! optional BF16 Low-Rank adapter pairs, optional FP32 Adam moments, and optional
//! sparse Mechanism B calibration tables.
//!
//! Reading a sidecar never modifies a `.bssd` file. A mismatch deletes only the
//! invalid `.dadp` sidecar when `remove_on_mismatch` is set.

use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::codrafter::calib::CalibSnapshot;
use crate::lora::AdapterFingerprint;
use crate::prefix_cache::ssd_cache::{checksum, SsdFingerprint};

const MAGIC: &[u8; 8] = b"BAREDAD1";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 154;
const FLAG_LORA: u32 = 1 << 0;
const FLAG_ADAM: u32 = 1 << 1;
const FLAG_CALIB: u32 = 1 << 2;
const ALL_FLAGS: u32 = FLAG_LORA | FLAG_ADAM | FLAG_CALIB;

/// Rolling Mechanism A self-gate statistics persisted in the sidecar header.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DadpGateStats {
    pub ema_base_err: f32,
    pub ema_adapt_err: f32,
    pub gate_scale: f32,
    pub gate_resets: u64,
}

/// Decoded `.dadp` header.
#[derive(Clone, Debug, PartialEq)]
pub struct DadpHeader {
    pub version: u32,
    pub ssd_fingerprint: SsdFingerprint,
    pub target_adapter_fp: AdapterFingerprint,
    pub drafter_fp: [u8; 32],
    pub rank: u16,
    pub hidden_size: u32,
    pub step_count: u64,
    pub last_pos: u64,
    pub gate_stats: DadpGateStats,
    pub flags: u32,
    pub header_checksum: u64,
    pub payload_len: u64,
    pub payload_checksum: u64,
}

impl Default for DadpHeader {
    fn default() -> Self {
        Self::new(
            SsdFingerprint {
                model: 0,
                geometry: 0,
                quant: 0,
            },
            crate::lora::BASE_ADAPTER_FP,
            [0; 32],
            0,
            0,
        )
    }
}

impl DadpHeader {
    pub const MAGIC: [u8; 8] = *MAGIC;
    pub const VERSION: u32 = VERSION;
    pub const HEADER_BYTES: usize = HEADER_BYTES;
    pub const FLAG_LORA: u32 = FLAG_LORA;
    pub const FLAG_ADAM: u32 = FLAG_ADAM;
    pub const FLAG_CALIB: u32 = FLAG_CALIB;

    pub fn new(
        ssd_fingerprint: SsdFingerprint,
        target_adapter_fp: AdapterFingerprint,
        drafter_fp: [u8; 32],
        rank: u16,
        hidden_size: u32,
    ) -> Self {
        Self {
            version: VERSION,
            ssd_fingerprint,
            target_adapter_fp,
            drafter_fp,
            rank,
            hidden_size,
            step_count: 0,
            last_pos: 0,
            gate_stats: DadpGateStats::default(),
            flags: 0,
            header_checksum: 0,
            payload_len: 0,
            payload_checksum: 0,
        }
    }

    pub fn identity(&self) -> DadpIdentity {
        DadpIdentity {
            ssd_fingerprint: self.ssd_fingerprint,
            target_adapter_fp: self.target_adapter_fp,
            drafter_fp: self.drafter_fp,
            rank: self.rank,
            hidden_size: self.hidden_size,
        }
    }
}

/// The exact `(model, target LoRA, drafter, shape)` identity a sidecar must match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DadpIdentity {
    pub ssd_fingerprint: SsdFingerprint,
    pub target_adapter_fp: AdapterFingerprint,
    pub drafter_fp: [u8; 32],
    pub rank: u16,
    pub hidden_size: u32,
}

impl DadpIdentity {
    pub fn new(
        ssd_fingerprint: SsdFingerprint,
        target_adapter_fp: AdapterFingerprint,
        drafter_fp: [u8; 32],
        rank: u16,
        hidden_size: u32,
    ) -> Self {
        Self {
            ssd_fingerprint,
            target_adapter_fp,
            drafter_fp,
            rank,
            hidden_size,
        }
    }
}

/// BF16 low-rank adapter pair: `A` is `rank * hidden_size` and `B` is
/// `hidden_size * rank`, both stored row-major as raw `u16` BF16 bits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DadpLoraPayload {
    pub a: Vec<u16>,
    pub b: Vec<u16>,
}

/// FP32 Adam first and second moments matching [`DadpLoraPayload`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DadpAdamMoments {
    pub m_a: Vec<f32>,
    pub v_a: Vec<f32>,
    pub m_b: Vec<f32>,
    pub v_b: Vec<f32>,
}

/// Complete sidecar payload plus header metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DadpFile {
    pub header: DadpHeader,
    pub lora: Option<DadpLoraPayload>,
    pub adam: Option<DadpAdamMoments>,
    pub calib: Option<CalibSnapshot>,
}

impl DadpFile {
    pub fn new(header: DadpHeader) -> Self {
        Self {
            header,
            lora: None,
            adam: None,
            calib: None,
        }
    }
}

/// Why a `.dadp` sidecar was rejected. Content mismatches are returned as
/// `Ok(Err(reason))` from [`load_dadp_verified`]; I/O failures are the outer `Err`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DadpRejectReason {
    Truncated,
    BadMagic,
    BadVersion(u32),
    HeaderChecksum,
    PayloadLength,
    PayloadChecksum,
    SsdFingerprintMismatch,
    TargetAdapterMismatch,
    DrafterMismatch,
    RankMismatch { expected: u16, found: u16 },
    HiddenSizeMismatch { expected: u32, found: u32 },
    BadPayload(String),
}

impl fmt::Display for DadpRejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "truncated .dadp file"),
            Self::BadMagic => write!(f, "bad .dadp magic"),
            Self::BadVersion(v) => write!(f, "unsupported .dadp version {v}"),
            Self::HeaderChecksum => write!(f, "header checksum mismatch"),
            Self::PayloadLength => write!(f, "payload length mismatch"),
            Self::PayloadChecksum => write!(f, "payload checksum mismatch"),
            Self::SsdFingerprintMismatch => write!(f, "SsdFingerprint mismatch"),
            Self::TargetAdapterMismatch => write!(f, "target adapter fingerprint mismatch"),
            Self::DrafterMismatch => write!(f, "drafter fingerprint mismatch"),
            Self::RankMismatch { expected, found } => {
                write!(f, "rank mismatch: expected {expected}, found {found}")
            }
            Self::HiddenSizeMismatch { expected, found } => {
                write!(
                    f,
                    "hidden size mismatch: expected {expected}, found {found}"
                )
            }
            Self::BadPayload(reason) => write!(f, "bad .dadp payload: {reason}"),
        }
    }
}

impl std::error::Error for DadpRejectReason {}

/// Sidecar path beside a `.bssd` file: `<dir>/<stem>-dadp.dadp`.
pub fn sidecar_path_for_bssd(bssd_path: &Path) -> PathBuf {
    let stem = bssd_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("entry");
    bssd_path.with_file_name(format!("{stem}-dadp.dadp"))
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn encode_payload(file: &DadpFile, flags: u32) -> Result<Vec<u8>, String> {
    let rank = usize::from(file.header.rank);
    let hidden = file.header.hidden_size as usize;
    let pair_len = rank
        .checked_mul(hidden)
        .ok_or_else(|| String::from("LoRA shape overflows usize"))?;
    let mut payload = Vec::new();

    if flags & FLAG_LORA != 0 {
        let Some(lora) = &file.lora else {
            return Err(String::from("LORA flag set without LoRA payload"));
        };
        if pair_len == 0 || lora.a.len() != pair_len || lora.b.len() != pair_len {
            return Err(format!(
                "LoRA payload lengths A={} B={} do not match rank*hidden={pair_len}",
                lora.a.len(),
                lora.b.len()
            ));
        }
        for &value in &lora.a {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        for &value in &lora.b {
            payload.extend_from_slice(&value.to_le_bytes());
        }
    }
    if flags & FLAG_ADAM != 0 {
        if flags & FLAG_LORA == 0 {
            return Err(String::from("Adam moments require a LoRA payload"));
        }
        let Some(adam) = &file.adam else {
            return Err(String::from("ADAM flag set without Adam moments"));
        };
        for (name, values) in [
            ("m_a", &adam.m_a),
            ("v_a", &adam.v_a),
            ("m_b", &adam.m_b),
            ("v_b", &adam.v_b),
        ] {
            if values.len() != pair_len {
                return Err(format!(
                    "Adam moment {name} length {} does not match rank*hidden={pair_len}",
                    values.len()
                ));
            }
        }
        for values in [&adam.m_a, &adam.v_a, &adam.m_b, &adam.v_b] {
            for value in values {
                payload.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    if flags & FLAG_CALIB != 0 {
        let Some(calib) = &file.calib else {
            return Err(String::from("CALIB flag set without calibration snapshot"));
        };
        calib.encode(&mut payload);
    }
    Ok(payload)
}

/// Serializes a `.dadp` file into its deterministic header + payload bytes.
fn encode_file(file: &DadpFile) -> Result<Vec<u8>, String> {
    let flags = (if file.lora.is_some() { FLAG_LORA } else { 0 })
        | (if file.adam.is_some() { FLAG_ADAM } else { 0 })
        | (if file.calib.is_some() { FLAG_CALIB } else { 0 });
    if flags & FLAG_LORA != 0 && (file.header.rank == 0 || file.header.hidden_size == 0) {
        return Err(String::from(
            "LoRA payload requires non-zero rank and hidden_size",
        ));
    }
    let payload = encode_payload(file, flags)?;
    let payload_sum = checksum(&payload);

    let mut bytes = Vec::with_capacity(HEADER_BYTES + payload.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&file.header.ssd_fingerprint.model.to_le_bytes());
    bytes.extend_from_slice(&file.header.ssd_fingerprint.geometry.to_le_bytes());
    bytes.extend_from_slice(&file.header.ssd_fingerprint.quant.to_le_bytes());
    bytes.extend_from_slice(&file.header.target_adapter_fp);
    bytes.extend_from_slice(&file.header.drafter_fp);
    bytes.extend_from_slice(&file.header.rank.to_le_bytes());
    bytes.extend_from_slice(&file.header.hidden_size.to_le_bytes());
    bytes.extend_from_slice(&file.header.step_count.to_le_bytes());
    bytes.extend_from_slice(&file.header.last_pos.to_le_bytes());
    bytes.extend_from_slice(&file.header.gate_stats.ema_base_err.to_le_bytes());
    bytes.extend_from_slice(&file.header.gate_stats.ema_adapt_err.to_le_bytes());
    bytes.extend_from_slice(&file.header.gate_stats.gate_scale.to_le_bytes());
    bytes.extend_from_slice(&file.header.gate_stats.gate_resets.to_le_bytes());
    bytes.extend_from_slice(&flags.to_le_bytes());
    debug_assert_eq!(bytes.len(), 130);
    bytes.extend_from_slice(&0u64.to_le_bytes()); // header checksum placeholder
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&payload_sum.to_le_bytes());
    debug_assert_eq!(bytes.len(), HEADER_BYTES);
    let header_sum = checksum(&bytes);
    bytes[130..138].copy_from_slice(&header_sum.to_le_bytes());
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

type DecodedPayload = (
    Option<DadpLoraPayload>,
    Option<DadpAdamMoments>,
    Option<CalibSnapshot>,
);

fn decode_payload(
    payload: &[u8],
    flags: u32,
    rank: u16,
    hidden_size: u32,
) -> Result<DecodedPayload, DadpRejectReason> {
    if flags & !ALL_FLAGS != 0 {
        return Err(DadpRejectReason::BadPayload(format!(
            "unknown section flags {flags:#x}"
        )));
    }
    let rank = usize::from(rank);
    let hidden = hidden_size as usize;
    let pair_len = rank
        .checked_mul(hidden)
        .ok_or_else(|| DadpRejectReason::BadPayload(String::from("LoRA shape overflow")))?;
    let mut offset = 0usize;

    let lora = if flags & FLAG_LORA != 0 {
        let bytes_needed = pair_len
            .checked_mul(4)
            .ok_or_else(|| DadpRejectReason::BadPayload(String::from("LoRA size overflow")))?;
        if payload.len().saturating_sub(offset) < bytes_needed {
            return Err(DadpRejectReason::BadPayload(String::from(
                "truncated LoRA payload",
            )));
        }
        let mut a = Vec::with_capacity(pair_len);
        for _ in 0..pair_len {
            a.push(read_u16(payload, offset));
            offset += 2;
        }
        let mut b = Vec::with_capacity(pair_len);
        for _ in 0..pair_len {
            b.push(read_u16(payload, offset));
            offset += 2;
        }
        Some(DadpLoraPayload { a, b })
    } else {
        None
    };

    let adam = if flags & FLAG_ADAM != 0 {
        if flags & FLAG_LORA == 0 {
            return Err(DadpRejectReason::BadPayload(String::from(
                "Adam moments require a LoRA payload",
            )));
        }
        let bytes_needed = pair_len
            .checked_mul(16)
            .ok_or_else(|| DadpRejectReason::BadPayload(String::from("Adam size overflow")))?;
        if payload.len().saturating_sub(offset) < bytes_needed {
            return Err(DadpRejectReason::BadPayload(String::from(
                "truncated Adam moments",
            )));
        }
        let mut read_vec = |count: usize| -> Vec<f32> {
            let mut values = Vec::with_capacity(count);
            for _ in 0..count {
                values.push(read_f32(payload, offset));
                offset += 4;
            }
            values
        };
        let m_a = read_vec(pair_len);
        let v_a = read_vec(pair_len);
        let m_b = read_vec(pair_len);
        let v_b = read_vec(pair_len);
        Some(DadpAdamMoments { m_a, v_a, m_b, v_b })
    } else {
        None
    };

    let calib = if flags & FLAG_CALIB != 0 {
        let (snapshot, consumed) =
            CalibSnapshot::decode(&payload[offset..]).map_err(DadpRejectReason::BadPayload)?;
        offset += consumed;
        Some(snapshot)
    } else {
        None
    };

    if offset != payload.len() {
        return Err(DadpRejectReason::BadPayload(format!(
            "{} trailing payload bytes",
            payload.len() - offset
        )));
    }
    Ok((lora, adam, calib))
}

fn decode_file(bytes: &[u8], expected: &DadpIdentity) -> Result<DadpFile, DadpRejectReason> {
    if bytes.len() < HEADER_BYTES {
        return Err(DadpRejectReason::Truncated);
    }
    if &bytes[0..8] != MAGIC {
        return Err(DadpRejectReason::BadMagic);
    }
    let version = read_u32(bytes, 8);
    if version != VERSION {
        return Err(DadpRejectReason::BadVersion(version));
    }
    let stored_header_sum = read_u64(bytes, 130);
    let mut header_copy = [0u8; HEADER_BYTES];
    header_copy.copy_from_slice(&bytes[..HEADER_BYTES]);
    header_copy[130..138].fill(0);
    if checksum(&header_copy) != stored_header_sum {
        return Err(DadpRejectReason::HeaderChecksum);
    }

    let header = DadpHeader {
        version,
        ssd_fingerprint: SsdFingerprint {
            model: read_u64(bytes, 12),
            geometry: read_u64(bytes, 20),
            quant: read_u64(bytes, 28),
        },
        target_adapter_fp: bytes[36..52]
            .try_into()
            .map_err(|_| DadpRejectReason::Truncated)?,
        drafter_fp: bytes[52..84]
            .try_into()
            .map_err(|_| DadpRejectReason::Truncated)?,
        rank: read_u16(bytes, 84),
        hidden_size: read_u32(bytes, 86),
        step_count: read_u64(bytes, 90),
        last_pos: read_u64(bytes, 98),
        gate_stats: DadpGateStats {
            ema_base_err: read_f32(bytes, 106),
            ema_adapt_err: read_f32(bytes, 110),
            gate_scale: read_f32(bytes, 114),
            gate_resets: read_u64(bytes, 118),
        },
        flags: read_u32(bytes, 126),
        header_checksum: stored_header_sum,
        payload_len: read_u64(bytes, 138),
        payload_checksum: read_u64(bytes, 146),
    };

    let expected_total = (HEADER_BYTES as u64)
        .checked_add(header.payload_len)
        .ok_or(DadpRejectReason::PayloadLength)?;
    let file_len = bytes.len() as u64;
    if file_len < expected_total {
        return Err(DadpRejectReason::Truncated);
    }
    if file_len != expected_total {
        return Err(DadpRejectReason::PayloadLength);
    }
    let payload = &bytes[HEADER_BYTES..];
    if checksum(payload) != header.payload_checksum {
        return Err(DadpRejectReason::PayloadChecksum);
    }

    if header.ssd_fingerprint != expected.ssd_fingerprint {
        return Err(DadpRejectReason::SsdFingerprintMismatch);
    }
    if header.target_adapter_fp != expected.target_adapter_fp {
        return Err(DadpRejectReason::TargetAdapterMismatch);
    }
    if header.drafter_fp != expected.drafter_fp {
        return Err(DadpRejectReason::DrafterMismatch);
    }
    if header.rank != expected.rank {
        return Err(DadpRejectReason::RankMismatch {
            expected: expected.rank,
            found: header.rank,
        });
    }
    if header.hidden_size != expected.hidden_size {
        return Err(DadpRejectReason::HiddenSizeMismatch {
            expected: expected.hidden_size,
            found: header.hidden_size,
        });
    }

    let (lora, adam, calib) =
        decode_payload(payload, header.flags, header.rank, header.hidden_size)?;
    Ok(DadpFile {
        header,
        lora,
        adam,
        calib,
    })
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    PathBuf::from(tmp)
}

/// Writes a `.dadp` sidecar atomically: encode to a `.tmp` sibling, `sync_all`, and
/// rename it over the final path.
pub fn write_dadp_atomic(path: &Path, file: &DadpFile) -> Result<(), String> {
    let bytes = encode_file(file)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create .dadp dir {}: {e}", parent.display()))?;
        }
    }
    let tmp = temp_path_for(path);
    let write_result = (|| -> Result<(), String> {
        let mut handle =
            File::create(&tmp).map_err(|e| format!("create .dadp temp {}: {e}", tmp.display()))?;
        handle
            .write_all(&bytes)
            .map_err(|e| format!("write .dadp temp {}: {e}", tmp.display()))?;
        handle
            .sync_all()
            .map_err(|e| format!("sync .dadp temp {}: {e}", tmp.display()))?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename .dadp {} -> {}: {e}", tmp.display(), path.display())
    })
}

fn is_dadp_sidecar_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext == "dadp")
}

/// Loads and verifies a `.dadp` sidecar against `expected`.
///
/// Content mismatches are `Ok(Err(reason))`; filesystem errors are the outer `Err`.
/// When `remove_on_mismatch` is true, only the invalid `.dadp` sidecar (extension
/// `dadp`) is deleted. A sibling `.bssd` is never modified or removed.
pub fn load_dadp_verified(
    path: &Path,
    expected: &DadpIdentity,
    remove_on_mismatch: bool,
) -> Result<Result<DadpFile, DadpRejectReason>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read .dadp {}: {e}", path.display()))?;
    let decoded = decode_file(&bytes, expected);
    if decoded.is_err() && remove_on_mismatch && is_dadp_sidecar_path(path) {
        let _ = fs::remove_file(path);
    }
    Ok(decoded)
}
