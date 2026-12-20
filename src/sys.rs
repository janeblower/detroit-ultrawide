use std::ffi::c_void;

const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    pub fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
    fn VirtualProtect(address: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: *mut c_void, address: *const c_void, size: usize) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn RtlCaptureStackBackTrace(
        skip: u32,
        count: u32,
        trace: *mut *mut c_void,
        hash: *mut u32,
    ) -> u16;
}

/// Return addresses of the caller of this function's caller and of the one above it
/// (0 where unknown).
#[inline(never)]
pub fn callers() -> [usize; 2] {
    let mut frames = [std::ptr::null_mut(); 2];
    // Skips this function and its (non-inlined) caller, landing in the game code.
    // SAFETY: room for exactly two frames is passed; unfilled ones stay null.
    unsafe { RtlCaptureStackBackTrace(2, 2, frames.as_mut_ptr(), std::ptr::null_mut()) };
    frames.map(|f| f as usize)
}

/// Writes `bytes` over read-only or executable memory and restores its protection.
///
/// # Safety
/// `address..address + bytes.len()` must be mapped and not concurrently executed.
pub unsafe fn write_code(address: *mut u8, bytes: &[u8]) -> Result<(), String> {
    let mut old = 0;
    // SAFETY: the caller guarantees the range is mapped; protection is restored afterwards.
    unsafe {
        if VirtualProtect(
            address.cast(),
            bytes.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            return Err(format!("VirtualProtect failed at {address:p}"));
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), address, bytes.len());
        VirtualProtect(address.cast(), bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), address.cast(), bytes.len());
    }
    Ok(())
}

/// # Safety
/// The range must be mapped.
pub unsafe fn make_writable(address: *mut u8, len: usize) -> Result<(), String> {
    let mut old = 0;
    // SAFETY: the caller guarantees the range is mapped.
    if unsafe { VirtualProtect(address.cast(), len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return Err(format!("VirtualProtect failed at {address:p}"));
    }
    Ok(())
}

/// NUL-terminated UTF-16 copy of `s`.
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// Loads the real dinput8.dll from the system directory; 0 on failure.
pub fn load_system_dinput8() -> usize {
    let mut path = [0u16; 260];
    // SAFETY: the buffer length is passed and the result is bounds-checked below.
    let len = unsafe { GetSystemDirectoryW(path.as_mut_ptr(), path.len() as u32) } as usize;
    let suffix: Vec<u16> = "\\dinput8.dll\0".encode_utf16().collect();
    if len == 0 || len + suffix.len() > path.len() {
        return 0;
    }
    path[len..len + suffix.len()].copy_from_slice(&suffix);
    // SAFETY: `path` is a NUL-terminated wide string.
    unsafe { LoadLibraryW(path.as_ptr()) as usize }
}
