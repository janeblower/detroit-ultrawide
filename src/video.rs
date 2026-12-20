//! Tracks full-screen pre-rendered Bink videos and keeps them at 16:9 while they play.
//!
//! With the ultrawide patch the render viewport spans the whole screen, so the game stretches
//! 1920x1080 videos across it. While one is playing we restore the vanilla 16:9 viewport (the game
//! then pillarboxes it itself) and the present hook fills the bars.
//!
//! Playback state changes only on Bink events. The viewport is switched from the game's own
//! per-frame display update, right before it reads its dirty flags, so nothing races with it.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::hud::VANILLA_ASPECT;

/// Second byte of the `je` at 0x14015c4c6: 0x13 takes the display-aspect branch, 0x44 is vanilla.
const VIEWPORT_JUMP_RVA: usize = 0x15c4c7;
const VIEWPORT_JUMP_WIDE: u8 = 0x13;
const VIEWPORT_JUMP_VANILLA: u8 = 0x44;
/// Display flags read by the viewport recompute; 0x10 makes it run.
const DISPLAY_FLAGS: usize = 0x1a;
const DISPLAY_FLAG_VIEWPORT_DIRTY: u16 = 0x10;
/// `call 0x140150eb0` (viewport recompute) in the per-frame display update 0x140191e10.
const UPDATE_CALL_RVA: usize = 0x191eac;
const UPDATE_CALL_ORIGINAL: [u8; 5] = [0xe8, 0xff, 0xef, 0xfb, 0xff];
const UPDATE_CALL_TO_THUNK: [u8; 5] = [0xe8, 0x60, 0x26, 0x94, 0x00];
const RECOMPUTE_RVA: usize = 0x150eb0;
/// int3 padding that becomes `jmp [rip+0]; dq hook` so the call reaches this DLL.
const THUNK_RVA: usize = 0xad4511;
const THUNK_LEN: usize = 15;

/// Set on the long-lived in-game 1080p video (opened from a file handle), never on cinematics.
const BINK_FILE_HANDLE: u32 = 0x0080_0000;

type BinkOpenFn = unsafe extern "system" fn(*const i8, u32) -> *mut c_void;
type BinkHandleFn = unsafe extern "system" fn(*mut c_void);
type RecomputeFn = unsafe extern "system" fn(*mut u8) -> usize;

static REAL_OPEN: AtomicUsize = AtomicUsize::new(0);
static REAL_CLOSE: AtomicUsize = AtomicUsize::new(0);
static REAL_NEXT_FRAME: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static CINEMATICS: Mutex<Cinematics> = Mutex::new(Cinematics(Vec::new()));
static PLAYING: AtomicBool = AtomicBool::new(false);
/// Only touched on the game's display update thread.
static VANILLA_APPLIED: AtomicBool = AtomicBool::new(false);

/// Open cinematics and whether each has started playing.
struct Cinematics(Vec<(usize, bool)>);

impl Cinematics {
    fn open(&mut self, handle: usize) {
        self.0.push((handle, false));
    }

    /// Returns true on the first frame of a tracked cinematic.
    fn advance(&mut self, handle: usize) -> bool {
        match self.0.iter_mut().find(|(h, _)| *h == handle) {
            Some((_, started)) if !*started => {
                *started = true;
                true
            }
            _ => false,
        }
    }

    /// Returns whether any cinematic is still playing.
    fn close(&mut self, handle: usize) -> bool {
        self.0.retain(|&(h, _)| h != handle);
        self.0.iter().any(|&(_, started)| started)
    }
}

fn cinematics() -> std::sync::MutexGuard<'static, Cinematics> {
    CINEMATICS.lock().unwrap_or_else(|e| e.into_inner())
}

/// True while a full-screen pre-rendered video is playing.
pub fn active() -> bool {
    PLAYING.load(Ordering::Acquire)
}

/// Full-screen cinematics are 1920x1080; in-world screens use smaller, non-16:9 videos.
pub fn is_fullscreen_video(width: u32, height: u32) -> bool {
    height != 0 && width >= 1280 && (width as f32 / height as f32 - VANILLA_ASPECT).abs() < 0.01
}

pub fn is_cinematic(width: u32, height: u32, flags: u32) -> bool {
    is_fullscreen_video(width, height) && flags & BINK_FILE_HANDLE == 0
}

/// # Safety
/// `base` must be the mapped game image.
pub unsafe fn install(base: *mut u8) -> Result<(), String> {
    // SAFETY: the caller guarantees `base` is the mapped image; bytes are checked before writing.
    unsafe {
        let read = |rva: usize, len: usize| std::slice::from_raw_parts(base.add(rva), len);
        if read(UPDATE_CALL_RVA, 5) != UPDATE_CALL_ORIGINAL
            || read(THUNK_RVA, THUNK_LEN) != [0xcc; THUNK_LEN]
        {
            return Err("display update call differs: unsupported game build".into());
        }
        BASE.store(base as usize, Ordering::Release);
        let hooks: [(&str, usize, &AtomicUsize); 3] = [
            ("BinkOpen", bink_open as *const () as usize, &REAL_OPEN),
            ("BinkClose", bink_close as *const () as usize, &REAL_CLOSE),
            (
                "BinkNextFrame",
                bink_next_frame as *const () as usize,
                &REAL_NEXT_FRAME,
            ),
        ];
        for (name, hook, real) in hooks {
            real.store(
                crate::iat::hook(base, "bink2w64.dll", name, hook)?,
                Ordering::Release,
            );
        }
        let mut thunk = vec![0xff, 0x25, 0, 0, 0, 0];
        thunk.extend_from_slice(&(display_update as *const () as usize).to_ne_bytes());
        crate::sys::write_code(base.add(THUNK_RVA), &thunk)?;
        crate::sys::write_code(base.add(UPDATE_CALL_RVA), &UPDATE_CALL_TO_THUNK)?;
    }
    Ok(())
}

#[inline(never)]
unsafe extern "system" fn bink_open(name: *const i8, flags: u32) -> *mut c_void {
    let caller = crate::sys::caller_address().wrapping_sub(BASE.load(Ordering::Acquire));
    // SAFETY: REAL_OPEN is the game's own BinkOpen import; HBINK starts with Width, Height.
    unsafe {
        let real: BinkOpenFn = std::mem::transmute(REAL_OPEN.load(Ordering::Acquire));
        let handle = real(name, flags);
        if handle.is_null() {
            return handle;
        }
        let width = handle.cast::<u32>().read();
        let height = handle.cast::<u32>().add(1).read();
        let cinematic = is_cinematic(width, height, flags);
        crate::log(&format!(
            "BinkOpen {width}x{height} flags {flags:#x} caller RVA {caller:#x} cinematic {cinematic}"
        ));
        if cinematic {
            cinematics().open(handle as usize);
        }
        handle
    }
}

unsafe extern "system" fn bink_next_frame(handle: *mut c_void) {
    if cinematics().advance(handle as usize) {
        PLAYING.store(true, Ordering::Release);
    }
    // SAFETY: REAL_NEXT_FRAME is the game's own BinkNextFrame import.
    unsafe {
        let real: BinkHandleFn = std::mem::transmute(REAL_NEXT_FRAME.load(Ordering::Acquire));
        real(handle);
    }
}

unsafe extern "system" fn bink_close(handle: *mut c_void) {
    let playing = cinematics().close(handle as usize);
    PLAYING.store(playing, Ordering::Release);
    // SAFETY: REAL_CLOSE is the game's own BinkClose import.
    unsafe {
        let real: BinkHandleFn = std::mem::transmute(REAL_CLOSE.load(Ordering::Acquire));
        real(handle);
    }
}

/// Stands in for the viewport recompute call in the game's display update.
unsafe extern "system" fn display_update(display: *mut u8) -> usize {
    let base = BASE.load(Ordering::Acquire) as *mut u8;
    let want_vanilla = active();
    if VANILLA_APPLIED.load(Ordering::Relaxed) != want_vanilla && !display.is_null() {
        let byte = if want_vanilla {
            VIEWPORT_JUMP_VANILLA
        } else {
            VIEWPORT_JUMP_WIDE
        };
        // SAFETY: the RVA was checked at install time.
        match unsafe { crate::sys::write_code(base.add(VIEWPORT_JUMP_RVA), &[byte]) } {
            Ok(()) => {
                // SAFETY: `display` is the object the game passes to its own recompute, and this
                // is the game thread that reads and clears these flags.
                unsafe {
                    let flags = display.add(DISPLAY_FLAGS).cast::<u16>();
                    flags.write_unaligned(flags.read_unaligned() | DISPLAY_FLAG_VIEWPORT_DIRTY);
                }
                VANILLA_APPLIED.store(want_vanilla, Ordering::Relaxed);
                crate::log(if want_vanilla {
                    "video: 16:9 viewport"
                } else {
                    "video: ultrawide viewport"
                });
            }
            Err(e) => crate::log(&format!("viewport switch failed: {e}")),
        }
    }
    // SAFETY: the original recompute with the game's own argument.
    unsafe {
        let recompute: RecomputeFn = std::mem::transmute(base.add(RECOMPUTE_RVA));
        recompute(display)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_cinematics_only() {
        assert!(is_fullscreen_video(1920, 1080));
        assert!(is_fullscreen_video(1280, 720));
        assert!(!is_fullscreen_video(1024, 512));
        assert!(!is_fullscreen_video(2048, 1024));
        assert!(!is_fullscreen_video(1920, 0));
    }

    #[test]
    fn ignores_file_handle_videos() {
        assert!(is_cinematic(1920, 1080, 0x0410_4440));
        assert!(!is_cinematic(1920, 1080, 0x0090_4440));
        assert!(!is_cinematic(1024, 512, 0x0410_4440));
    }

    #[test]
    fn playback_follows_bink_events() {
        let mut list = Cinematics(Vec::new());
        list.open(1);
        list.open(2);
        list.open(3);
        assert!(list.advance(1));
        assert!(!list.advance(1), "only the first frame starts playback");
        assert!(!list.advance(9), "untracked handles are ignored");
        assert!(list.advance(2));
        assert!(list.close(1), "video 2 is still playing");
        assert!(!list.close(2), "video 3 was opened but never played");
        assert!(!list.close(3));
        assert!(list.0.is_empty());
    }
}
