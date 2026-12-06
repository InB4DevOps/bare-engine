use bare_runtime::mem_guard::MIB;

pub struct Qwen4MemoryPlan {
    pub context: usize,
    pub fixed_bytes: u64,
    pub context_bytes: u64,
}

impl Qwen4MemoryPlan {
    pub fn new(limit: usize, available: u64, explicit: Option<usize>) -> Result<Self, String> {
        let for_len = |context: usize| -> Result<Self, String> {
            if context == 0 || context > limit.min(1_048_576) {
                return Err(format!("invalid Qwen4 context {context} (architectural limit {limit})"));
            }
            let n = context as u64;
            let recurrent = 30 * 4 * (32 * 128 * 128 + 4 * 8192);
            let ple_history = 10 * 8192 * 4;
            // Metadata, staging, allocation padding, kernel modules, logits and fixed workspaces.
            let fixed_bytes = recurrent + ple_history + 512 * MIB;
            let groups = n.div_ceil(4);
            let kv = 10 * n * 2 * 512 * 2;
            let index = 10 * groups * 128 * 2;
            let scratch = super::attention::Qsa::scratch_sizes(context).into_iter().sum::<usize>();
            let plan = Self { context, fixed_bytes, context_bytes: kv + index + 10 * scratch as u64 };
            if plan.runtime_bytes() > available {
                return Err(format!("Qwen4 context {context} requires {} bytes above weights, {available} available", plan.runtime_bytes()));
            }
            Ok(plan)
        };
        if let Some(n) = explicit { return for_len(n); }
        [32768,16384,8192,4096,2048,1024].into_iter()
            .find_map(|n| for_len(n.min(limit)).ok()).ok_or_else(|| "no Qwen4 context fits memory budget".into())
    }

    pub fn runtime_bytes(&self) -> u64 { self.fixed_bytes + self.context_bytes }
}
