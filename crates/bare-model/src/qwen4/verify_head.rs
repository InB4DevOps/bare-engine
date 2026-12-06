use super::{read_bf16, Ops, MAX_VERIFY_ROWS, ROUTED_QUANT_BYTES};
use bare_cuda::copy_from_device_sync;

const VOCAB: usize = 248320;
const GROUP: usize = 4;
// Reuse routed-MoE quantization scratch once all layers have completed.
const _: () = assert!(GROUP * VOCAB * 2 <= ROUTED_QUANT_BYTES);

impl Ops {
    /// The final residual tile remains resident after the forward pass. Compute
    /// its mixer once, then inspect greedy IDs in small groups to avoid reading
    /// the head weights again for rows beyond an early rejection.
    pub(in crate::qwen4) fn verify_head(
        &self,
        block: &[u32],
    ) -> Result<(usize, u32, Vec<f32>), String> {
        if !(2..=MAX_VERIFY_ROWS).contains(&block.len()) {
            return Err("invalid Qwen4 verification head tile".into());
        }
        self.mix_residuals(
            "model.language_model.hyper_connection_mixer",
            block.len(),
            false,
        )?;
        let packed = self.batch.quantized.as_device_ptr();
        let ids = self.input.as_device_ptr();
        for start in (0..block.len()).step_by(GROUP) {
            let count = GROUP.min(block.len() - start);
            self.kernels
                .verify_head(
                    &self.stream,
                    count as u32,
                    self.hyper.attention.as_device_ptr() + (start * 2048 * 4) as u64,
                    self.weight_ptr("lm_head.weight"),
                    packed,
                    ids,
                )
                .map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            let mut raw = [0; GROUP * 4];
            copy_from_device_sync(&mut raw[..count * 4], ids).map_err(|e| e.to_string())?;
            for (offset, &word) in raw.as_chunks::<4>().0[..count].iter().enumerate() {
                let accepted = start + offset;
                let id = u32::from_ne_bytes(word);
                if id == u32::MAX {
                    return Err("non-finite Qwen4 logits".into());
                }
                if block.get(accepted + 1) != Some(&id) {
                    let mut row = vec![0; VOCAB * 2];
                    copy_from_device_sync(&mut row, packed + (offset * VOCAB * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    return Ok((accepted, id, read_bf16(&row)));
                }
            }
        }
        unreachable!("the final row always produces a pending token")
    }
}
