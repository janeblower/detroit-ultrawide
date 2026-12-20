//! Import address table hooks on the game executable.

use std::ffi::CStr;

/// Replaces the game's import of `dll!function` with `hook`, returning the original pointer.
///
/// # Safety
/// `base` must be the mapped game image.
pub unsafe fn hook(base: *mut u8, dll: &str, function: &str, hook: usize) -> Result<usize, String> {
    // SAFETY: offsets follow the PE format of the mapped image.
    unsafe {
        let slot = find_slot(base, dll, function)
            .ok_or_else(|| format!("{dll}!{function} not imported"))?;
        let original = slot.read();
        crate::sys::write_code(slot.cast(), &hook.to_ne_bytes())?;
        Ok(original)
    }
}

unsafe fn find_slot(base: *mut u8, dll: &str, function: &str) -> Option<*mut usize> {
    // SAFETY: see `hook`; every RVA comes from the image's own headers.
    unsafe {
        let u32_at = |rva: usize| base.add(rva).cast::<u32>().read_unaligned() as usize;
        let nt = u32_at(0x3c);
        // Optional header starts at nt + 24; the import directory is data directory 1 (PE32+).
        let imports = u32_at(nt + 24 + 112 + 8);
        let mut descriptor = imports;
        loop {
            let names = u32_at(descriptor);
            let name = u32_at(descriptor + 12);
            let thunks = u32_at(descriptor + 16);
            if name == 0 {
                return None;
            }
            let dll_name = CStr::from_ptr(base.add(name).cast()).to_string_lossy();
            if dll_name.eq_ignore_ascii_case(dll) {
                let lookup = if names != 0 { names } else { thunks };
                for index in 0.. {
                    let entry = base.add(lookup + index * 8).cast::<u64>().read_unaligned();
                    if entry == 0 {
                        break;
                    }
                    if entry & (1 << 63) != 0 {
                        continue;
                    }
                    let import_name = CStr::from_ptr(base.add(entry as usize + 2).cast());
                    if import_name.to_bytes() == function.as_bytes() {
                        return Some(base.add(thunks + index * 8).cast());
                    }
                }
            }
            descriptor += 20;
        }
    }
}
