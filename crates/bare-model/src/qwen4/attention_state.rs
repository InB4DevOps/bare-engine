use super::{Gdn, Ops, Qsa};
use bare_cuda::copy_device_async;

impl Gdn {
    pub(in crate::qwen4) fn copy_state_from(
        &mut self,
        src: &Self,
        ops: &Ops,
    ) -> Result<(), String> {
        self.conv.clone_from(&src.conv);
        copy_device_async(
            self.matrix.as_device_ptr(),
            src.matrix.as_device_ptr(),
            src.matrix.len_bytes(),
            &ops.stream,
        )
        .map_err(|e| e.to_string())
    }
}

pub(in crate::qwen4) struct QsaCheckpoint {
    group_sum: Vec<f32>,
}

impl Qsa {
    pub(in crate::qwen4) fn checkpoint(&self) -> QsaCheckpoint {
        QsaCheckpoint {
            group_sum: self.group_sum.clone(),
        }
    }

    pub(in crate::qwen4) fn restore(&mut self, saved: &QsaCheckpoint) {
        self.group_sum.copy_from_slice(&saved.group_sum);
        // KV rows and compressed keys are append-only, addressed by pos and
        // pos / 4. Truncating history hides the suffix until it is overwritten.
    }
}

#[cfg(test)]
fn append_device_bytes(out: &mut Vec<u8>, buffer: &bare_cuda::DeviceBuffer, len: usize) {
    let start = out.len();
    out.resize(start + len, 0);
    bare_cuda::copy_from_device_sync(&mut out[start..], buffer.as_device_ptr()).unwrap();
}

#[cfg(test)]
impl Gdn {
    pub(in crate::qwen4) fn append_state_bits(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(super::bytes(&self.conv));
        append_device_bytes(out, &self.matrix, self.matrix.len_bytes());
    }
}

#[cfg(test)]
impl Qsa {
    pub(in crate::qwen4) fn append_state_bits(&self, out: &mut Vec<u8>, pos: usize) {
        out.extend_from_slice(super::bytes(&self.group_sum));
        append_device_bytes(out, &self.keys, pos * 1024);
        append_device_bytes(out, &self.values, pos * 1024);
        append_device_bytes(out, &self.compressed, pos / 4 * 256);
    }
}
