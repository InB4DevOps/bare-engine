//! The CUDA convolution uses the finite `expf` polynomial audited on GB10.
//! Other host libms can round differently. Use host preparation unless the
//! loaded implementation is the one compared exhaustively with that kernel.

#[cfg(all(target_os = "linux", target_arch = "aarch64", target_env = "gnu"))]
pub(super) fn matches_host() -> bool {
    use std::sync::OnceLock;

    #[link(name = "m")]
    unsafe extern "C" {
        fn expf(x: f32) -> f32;
    }

    // ELF symbol and GNU build-ID note of the validated AArch64 libm. Check
    // the loaded object, not a file which may since have been upgraded.
    const EXPF_OFFSET: usize = 0x40510;
    const NOTE_OFFSET: usize = 0x1c8;
    const NOTE: &[u8] = b"\x04\0\0\0\x14\0\0\0\x03\0\0\0GNU\0\
        \x91\x1e\xe6\xd4\x09\x60\xc8\x17\xe0\x1e\x43\x95\x5e\xc8\xae\xdc\x8b\xaa\x0d\xb0";

    unsafe extern "C" fn check(
        info: *mut libc::dl_phdr_info,
        _: usize,
        _: *mut libc::c_void,
    ) -> libc::c_int {
        // The dynamic loader supplies the object and its program headers.
        let info = unsafe { &*info };
        let base = info.dlpi_addr as usize;
        if (expf as *const () as usize).checked_sub(base) != Some(EXPF_OFFSET) {
            return 0;
        }
        let headers = unsafe { std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum.into()) };
        let readable = headers.iter().any(|h| {
            h.p_type == libc::PT_LOAD
                && h.p_flags & libc::PF_R != 0
                && h.p_vaddr == 0
                && h.p_filesz >= (NOTE_OFFSET + NOTE.len()) as u64
        });
        if !readable {
            return 0;
        }
        // The checked note lies entirely in the object's readable segment.
        let note =
            unsafe { std::slice::from_raw_parts((base + NOTE_OFFSET) as *const u8, NOTE.len()) };
        i32::from(note == NOTE)
    }

    static MATCH: OnceLock<bool> = OnceLock::new();
    *MATCH.get_or_init(|| unsafe { libc::dl_iterate_phdr(Some(check), std::ptr::null_mut()) == 1 })
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64", target_env = "gnu")))]
pub(super) fn matches_host() -> bool {
    false
}
