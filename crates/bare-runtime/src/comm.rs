use bare_cuda::CudaStream;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardConfig {
    pub rank: usize,
    pub world_size: usize,
}

impl Default for ShardConfig {
    fn default() -> Self {
        Self {
            rank: 0,
            world_size: 1,
        }
    }
}

impl ShardConfig {
    pub fn new(rank: usize, world_size: usize) -> Result<Self, String> {
        if world_size == 0 {
            return Err(String::from("world_size must be >= 1"));
        }
        if rank >= world_size {
            return Err(format!(
                "rank ({rank}) must be < world_size ({world_size})"
            ));
        }
        Ok(Self { rank, world_size })
    }
}

/// Tensor-parallel collective communication hook.
/// Compiles to a zero-cost no-op on 1 Spark; swaps in ConnectX-7 RDMA in Phase 2.
pub trait Communicator: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn all_reduce_bf16(
        &self,
        device_ptr: u64,
        count: usize,
        stream: &CudaStream,
    ) -> Result<(), String>;
    fn all_reduce_f32(
        &self,
        device_ptr: u64,
        count: usize,
        stream: &CudaStream,
    ) -> Result<(), String>;
    fn barrier(&self) -> Result<(), String>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoopCommunicator;

impl Communicator for NoopCommunicator {
    #[inline(always)]
    fn rank(&self) -> usize {
        0
    }

    #[inline(always)]
    fn world_size(&self) -> usize {
        1
    }

    #[inline(always)]
    fn all_reduce_bf16(
        &self,
        _device_ptr: u64,
        _count: usize,
        _stream: &CudaStream,
    ) -> Result<(), String> {
        Ok(())
    }

    #[inline(always)]
    fn all_reduce_f32(
        &self,
        _device_ptr: u64,
        _count: usize,
        _stream: &CudaStream,
    ) -> Result<(), String> {
        Ok(())
    }

    #[inline(always)]
    fn barrier(&self) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_config_and_noop_comm() {
        assert_eq!(ShardConfig::default(), ShardConfig { rank: 0, world_size: 1 });
        assert!(ShardConfig::new(2, 2).is_err());
        assert!(ShardConfig::new(0, 0).is_err());

        let comm = NoopCommunicator;
        assert_eq!(comm.rank(), 0);
        assert_eq!(comm.world_size(), 1);
        assert!(comm.barrier().is_ok());
    }
}
