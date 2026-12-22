//! Mechanism B: zero-backprop Grace-CPU session calibration.
//!
//! Safe Rust port of Stage 0 `session_calib.cpp`. Per session, three fixed-capacity
//! open-addressing tables hold top-4 successor lists (32-byte entries, at most 8 linear
//! probes):
//! - bigram `prev -> next`: 65,536 slots (2 MiB)
//! - trigram `(prev2, prev) -> next`: 131,072 slots (4 MiB)
//! - rejection correction `(prev, drafted) -> target`: 16,384 slots (0.5 MiB)
//!
//! The total fixed footprint is 6.5 MiB per session and every table is a boxed slice
//! allocated once at construction; [`SessionCalibrator::observe_round`] and
//! [`SessionCalibrator::lookup_node`] perform zero heap allocations after construction.

use std::mem::size_of;

const BIGRAM_CAPACITY: usize = 65_536;
const TRIGRAM_CAPACITY: usize = 131_072;
const CORRECTION_CAPACITY: usize = 16_384;
const BIGRAM_MASK: u64 = (BIGRAM_CAPACITY as u64) - 1;
const TRIGRAM_MASK: u64 = (TRIGRAM_CAPACITY as u64) - 1;
const CORRECTION_MASK: u64 = (CORRECTION_CAPACITY as u64) - 1;

const TRI_KEY_CONST: u64 = 0x9E37_79B9_7F4A_7C15;
const CORR_KEY_CONST: u64 = 0x5851_F42D_4C95_7F2D;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CalibEntry {
    /// Mixed key (`0` marks an empty slot).
    key: u64,
    next: [u32; 4],
    cnt: [u16; 4],
}

const _: () = assert!(size_of::<CalibEntry>() == 32);

#[derive(Debug)]
struct CalibTable {
    entries: Box<[CalibEntry]>,
    mask: u64,
}

impl CalibTable {
    fn new(capacity: usize, mask: u64) -> Self {
        Self {
            entries: vec![CalibEntry::default(); capacity].into_boxed_slice(),
            mask,
        }
    }

    #[inline]
    fn mix(mut k: u64) -> u64 {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
        k ^= k >> 33;
        k | 1
    }

    /// Linear probing with at most 8 probes. On a full probe window, insertion evicts
    /// the slot with the lowest total successor count (session tables are caches).
    fn find_slot(&mut self, key: u64, insert: bool) -> Option<usize> {
        let h = Self::mix(key);
        let mask = self.mask;
        let mut i = h & mask;
        let mut victim = 0usize;
        let mut best = u32::MAX;
        for _ in 0..8 {
            let idx = i as usize;
            let entry = &mut self.entries[idx];
            if entry.key == h {
                return Some(idx);
            }
            if entry.key == 0 {
                if !insert {
                    return None;
                }
                entry.key = h;
                return Some(idx);
            }
            let total = entry.cnt.iter().fold(0u32, |acc, &c| acc + u32::from(c));
            if total < best {
                best = total;
                victim = idx;
            }
            i = (i + 1) & mask;
        }
        if !insert {
            return None;
        }
        self.entries[victim] = CalibEntry {
            key: h,
            ..CalibEntry::default()
        };
        Some(victim)
    }

    #[inline]
    fn get(&self, key: u64) -> Option<&CalibEntry> {
        let h = Self::mix(key);
        let mut i = h & self.mask;
        for _ in 0..8 {
            let entry = &self.entries[i as usize];
            if entry.key == h {
                return Some(entry);
            }
            if entry.key == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
        None
    }

    fn add(&mut self, key: u64, token: u32, weight: u16) {
        let Some(idx) = self.find_slot(key, true) else {
            return;
        };
        let entry = &mut self.entries[idx];
        let mut j = 4usize;
        for k in 0..4 {
            if entry.cnt[k] != 0 && entry.next[k] == token {
                j = k;
                break;
            }
        }
        if j == 4 {
            // Replace the weakest successor (space-saving style).
            j = 0;
            for k in 1..4 {
                if entry.cnt[k] < entry.cnt[j] {
                    j = k;
                }
            }
            entry.next[j] = token;
            entry.cnt[j] = 0;
        }
        if entry.cnt[j] > 60_000 {
            for c in &mut entry.cnt {
                *c >>= 1;
            }
        }
        entry.cnt[j] = entry.cnt[j].saturating_add(weight);
        // Keep successors sorted by descending count.
        while j > 0 && entry.cnt[j] > entry.cnt[j - 1] {
            entry.cnt.swap(j, j - 1);
            entry.next.swap(j, j - 1);
            j -= 1;
        }
    }

    fn occupied(&self) -> usize {
        self.entries.iter().filter(|entry| entry.key != 0).count()
    }
}

/// One successor candidate from a Mechanism B lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibCandidate {
    pub token: u32,
    /// Saturating successor count (rejection corrections carry weight 2).
    pub count: u16,
    /// `0` = rejection correction, `1` = trigram successor, `2` = bigram successor.
    pub rank: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotSlot {
    slot: u32,
    key: u64,
    next: [u32; 4],
    cnt: [u16; 4],
}

/// Compact sparse representation of a [`SessionCalibrator`]'s occupied slots.
///
/// The fixed tables are 6.5 MiB, but a typical session touches only a small fraction
/// of the slots. Encoding stores each occupied slot with its index so restoring it
/// reproduces the open-addressing layout bit-for-bit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CalibSnapshot {
    prev2: u32,
    prev1: u32,
    bigram: Vec<SnapshotSlot>,
    trigram: Vec<SnapshotSlot>,
    correction: Vec<SnapshotSlot>,
}

impl CalibSnapshot {
    /// Number of occupied slots per table: `(bigram, trigram, correction)`.
    pub fn entry_counts(&self) -> (usize, usize, usize) {
        (self.bigram.len(), self.trigram.len(), self.correction.len())
    }

    /// Total occupied slots across all tables.
    pub fn occupied_entries(&self) -> usize {
        self.bigram.len() + self.trigram.len() + self.correction.len()
    }

    /// Size in bytes of the compact wire encoding.
    pub fn encoded_len(&self) -> usize {
        // tail (8 B) + three table counts (12 B) + 36 B per occupied slot.
        20 + self.occupied_entries() * 36
    }

    /// Appends the deterministic little-endian sparse encoding to `out`.
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.prev2.to_le_bytes());
        out.extend_from_slice(&self.prev1.to_le_bytes());
        for table in [&self.bigram, &self.trigram, &self.correction] {
            out.extend_from_slice(&(table.len() as u32).to_le_bytes());
            for slot in table {
                out.extend_from_slice(&slot.slot.to_le_bytes());
                out.extend_from_slice(&slot.key.to_le_bytes());
                for &tok in &slot.next {
                    out.extend_from_slice(&tok.to_le_bytes());
                }
                for &cnt in &slot.cnt {
                    out.extend_from_slice(&cnt.to_le_bytes());
                }
            }
        }
    }

    /// Parses one sparse snapshot from the front of `bytes`, returning the snapshot
    /// and the number of bytes consumed.
    pub(crate) fn decode(bytes: &[u8]) -> Result<(Self, usize), String> {
        let mut cursor = ByteCursor::new(bytes);
        let prev2 = cursor.u32()?;
        let prev1 = cursor.u32()?;
        let bigram = decode_table(&mut cursor, BIGRAM_CAPACITY, "bigram")?;
        let trigram = decode_table(&mut cursor, TRIGRAM_CAPACITY, "trigram")?;
        let correction = decode_table(&mut cursor, CORRECTION_CAPACITY, "correction")?;
        Ok((
            Self {
                prev2,
                prev1,
                bigram,
                trigram,
                correction,
            },
            cursor.offset,
        ))
    }
}

fn decode_table(
    cursor: &mut ByteCursor<'_>,
    capacity: usize,
    name: &str,
) -> Result<Vec<SnapshotSlot>, String> {
    let count = cursor.u32()? as usize;
    let max_slots = cursor.remaining() / 36;
    if count > max_slots {
        return Err(format!(
            "calib snapshot {name}: truncated table ({count} slots)"
        ));
    }
    let mut slots = Vec::with_capacity(count);
    for _ in 0..count {
        let slot = cursor.u32()?;
        if slot as usize >= capacity {
            return Err(format!("calib snapshot {name}: slot {slot} out of range"));
        }
        let key = cursor.u64()?;
        if key == 0 {
            return Err(format!("calib snapshot {name}: empty key in occupied slot"));
        }
        let mut next = [0u32; 4];
        for value in &mut next {
            *value = cursor.u32()?;
        }
        let mut cnt = [0u16; 4];
        for value in &mut cnt {
            *value = cursor.u16()?;
        }
        slots.push(SnapshotSlot {
            slot,
            key,
            next,
            cnt,
        });
    }
    Ok(slots)
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        if self.remaining() < N {
            return Err(format!(
                "calib snapshot: truncated at byte {} (need {N})",
                self.offset
            ));
        }
        let array = self.bytes[self.offset..self.offset + N]
            .try_into()
            .map_err(|_| String::from("calib snapshot: truncated field"))?;
        self.offset += N;
        Ok(array)
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }
}

/// Per-session Mechanism B calibrator with fixed 6.5 MiB host tables.
#[derive(Debug)]
pub struct SessionCalibrator {
    bigram: CalibTable,
    trigram: CalibTable,
    correction: CalibTable,
    prev2: u32,
    prev1: u32,
}

impl Default for SessionCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionCalibrator {
    pub const BIGRAM_SLOTS: usize = BIGRAM_CAPACITY;
    pub const TRIGRAM_SLOTS: usize = TRIGRAM_CAPACITY;
    pub const CORRECTION_SLOTS: usize = CORRECTION_CAPACITY;
    /// Fixed host footprint of one session calibrator (6.5 MiB).
    pub const MEMORY_BYTES: usize =
        (BIGRAM_CAPACITY + TRIGRAM_CAPACITY + CORRECTION_CAPACITY) * size_of::<CalibEntry>();

    pub fn new() -> Self {
        Self {
            bigram: CalibTable::new(BIGRAM_CAPACITY, BIGRAM_MASK),
            trigram: CalibTable::new(TRIGRAM_CAPACITY, TRIGRAM_MASK),
            correction: CalibTable::new(CORRECTION_CAPACITY, CORRECTION_MASK),
            prev2: 0,
            prev1: 0,
        }
    }

    #[inline]
    fn pair_key(a: u32, b: u32) -> u64 {
        (u64::from(a) << 32) | u64::from(b)
    }

    #[inline]
    fn bigram_key(prev: u32) -> u64 {
        u64::from(prev).wrapping_add(1)
    }

    /// Observes one verification round: the accepted path plus bonus token, and the
    /// single rejected `(prev, drafted, target)` triple when a draft was rejected.
    /// The last two observed context tokens are carried across rounds.
    pub fn observe_round(&mut self, accepted_and_bonus: &[u32], rejected: Option<(u32, u32, u32)>) {
        let mut p2 = self.prev2;
        let mut p1 = self.prev1;
        for &token in accepted_and_bonus {
            self.bigram.add(Self::bigram_key(p1), token, 1);
            self.trigram
                .add(Self::pair_key(p2, p1) ^ TRI_KEY_CONST, token, 1);
            p2 = p1;
            p1 = token;
        }
        self.prev2 = p2;
        self.prev1 = p1;
        if let Some((prev, drafted, target)) = rejected {
            self.correction
                .add(Self::pair_key(prev, drafted) ^ CORR_KEY_CONST, target, 2);
        }
    }

    /// Produces up to 9 scored successors for the node after `(prev2, prev1)` whose
    /// DFlash-2 draft was `drafted`: correction first, then trigram, then bigram.
    pub fn lookup_node(&self, prev2: u32, prev1: u32, drafted: u32, out: &mut Vec<CalibCandidate>) {
        out.clear();
        let corr_key = Self::pair_key(prev1, drafted) ^ CORR_KEY_CONST;
        if let Some(entry) = self.correction.get(corr_key) {
            if entry.cnt[0] != 0 {
                out.push(CalibCandidate {
                    token: entry.next[0],
                    count: entry.cnt[0],
                    rank: 0,
                });
            }
        }
        let tri_key = Self::pair_key(prev2, prev1) ^ TRI_KEY_CONST;
        if let Some(entry) = self.trigram.get(tri_key) {
            for j in 0..4 {
                if entry.cnt[j] == 0 {
                    break;
                }
                out.push(CalibCandidate {
                    token: entry.next[j],
                    count: entry.cnt[j],
                    rank: 1,
                });
            }
        }
        let bi_key = Self::bigram_key(prev1);
        if let Some(entry) = self.bigram.get(bi_key) {
            for j in 0..4 {
                if entry.cnt[j] == 0 {
                    break;
                }
                out.push(CalibCandidate {
                    token: entry.next[j],
                    count: entry.cnt[j],
                    rank: 2,
                });
            }
        }
    }

    /// Occupied slot counts per table: `(bigram, trigram, correction)`.
    pub fn occupied_counts(&self) -> (usize, usize, usize) {
        (
            self.bigram.occupied(),
            self.trigram.occupied(),
            self.correction.occupied(),
        )
    }

    /// Compact sparse snapshot containing only occupied slots.
    pub fn to_snapshot(&self) -> CalibSnapshot {
        fn collect(table: &CalibTable) -> Vec<SnapshotSlot> {
            table
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.key != 0)
                .map(|(slot, entry)| SnapshotSlot {
                    slot: slot as u32,
                    key: entry.key,
                    next: entry.next,
                    cnt: entry.cnt,
                })
                .collect()
        }
        CalibSnapshot {
            prev2: self.prev2,
            prev1: self.prev1,
            bigram: collect(&self.bigram),
            trigram: collect(&self.trigram),
            correction: collect(&self.correction),
        }
    }

    /// Restores a calibrator from a sparse snapshot, recreating the exact table layout.
    pub fn from_snapshot(snapshot: &CalibSnapshot) -> Result<Self, String> {
        let mut calibrator = Self::new();
        restore_table(&mut calibrator.bigram, &snapshot.bigram, "bigram")?;
        restore_table(&mut calibrator.trigram, &snapshot.trigram, "trigram")?;
        restore_table(
            &mut calibrator.correction,
            &snapshot.correction,
            "correction",
        )?;
        calibrator.prev2 = snapshot.prev2;
        calibrator.prev1 = snapshot.prev1;
        Ok(calibrator)
    }
}

fn restore_table(table: &mut CalibTable, slots: &[SnapshotSlot], name: &str) -> Result<(), String> {
    for slot in slots {
        let idx = slot.slot as usize;
        if idx >= table.entries.len() {
            return Err(format!(
                "calib snapshot {name}: slot {} out of range",
                slot.slot
            ));
        }
        if slot.key == 0 {
            return Err(format!("calib snapshot {name}: empty key in occupied slot"));
        }
        table.entries[idx] = CalibEntry {
            key: slot.key,
            next: slot.next,
            cnt: slot.cnt,
        };
    }
    Ok(())
}
