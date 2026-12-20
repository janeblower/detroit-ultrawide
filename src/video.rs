//! Tracks full-screen pre-rendered Bink videos and keeps them at 16:9 while they play.
//!
//! Videos fill the game's render viewport. Usually that spans the whole screen and the video is
//! stretched; while one is playing the present hook squeezes the frame back to 16:9 and fills the
//! bars. When the viewport is still 16:9 (the boot videos) the game pillarboxes it itself and the
//! hook only fills the bars. The game's viewport is never touched at runtime: resizing it after a
//! level loaded under a video ended in VK_ERROR_DEVICE_LOST.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::hud::VANILLA_ASPECT;

/// Pointer to the game's display object (read at 0x14014fcca and many other places).
const DISPLAY_RVA: usize = 0x2a10158;
/// Render viewport size after aspect fitting, written by 0x140150eb0.
const DISPLAY_VIEWPORT: usize = 0x11cc;

/// Set on the long-lived in-game 1080p video (opened from a file handle), never on cinematics.
const BINK_FILE_HANDLE: u32 = 0x0080_0000;

type BinkOpenFn = unsafe extern "system" fn(*const i8, u32) -> *mut c_void;
type BinkHandleFn = unsafe extern "system" fn(*mut c_void);

static REAL_OPEN: AtomicUsize = AtomicUsize::new(0);
static REAL_CLOSE: AtomicUsize = AtomicUsize::new(0);
static REAL_NEXT_FRAME: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static CINEMATICS: Mutex<Cinematics> = Mutex::new(Cinematics(Vec::new()));
static PLAYING: AtomicBool = AtomicBool::new(false);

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
fn viewport() -> Option<(u32, u32)> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    // SAFETY: the global is inside the checked game image; the display object it points to
    // lives for the whole session once created.
    unsafe {
        let display = ((base + DISPLAY_RVA) as *const *const u8).read();
        if display.is_null() {
            return None;
        }
        let size = display
            .add(DISPLAY_VIEWPORT)
            .cast::<[u32; 2]>()
            .read_unaligned();
        (size[1] != 0).then_some((size[0], size[1]))
    }
}

/// True when the game draws the video across a wider-than-16:9 viewport.
pub fn stretched() -> bool {
    viewport().is_none_or(|(w, h)| is_wider_than_video(w, h))
}

fn is_wider_than_video(width: u32, height: u32) -> bool {
    width as f32 / height as f32 > VANILLA_ASPECT + 0.01
}

pub fn is_fullscreen_video(width: u32, height: u32) -> bool {
    height != 0 && width >= 1280 && (width as f32 / height as f32 - VANILLA_ASPECT).abs() < 0.01
}

pub fn is_cinematic(width: u32, height: u32, flags: u32) -> bool {
    is_fullscreen_video(width, height) && flags & BINK_FILE_HANDLE == 0
}

/// # Safety
/// `base` must be the mapped game image.
pub unsafe fn install(base: *mut u8) -> Result<(), String> {
    // SAFETY: the caller guarantees `base` is the mapped image.
    unsafe {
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
    if cinematics().advance(handle as usize) && !PLAYING.swap(true, Ordering::AcqRel) {
        crate::log(&format!(
            "video: 16:9 with blur fill, game viewport {:?}",
            viewport()
        ));
    }
    // SAFETY: REAL_NEXT_FRAME is the game's own BinkNextFrame import.
    unsafe {
        let real: BinkHandleFn = std::mem::transmute(REAL_NEXT_FRAME.load(Ordering::Acquire));
        real(handle);
    }
}

unsafe extern "system" fn bink_close(handle: *mut c_void) {
    let playing = cinematics().close(handle as usize);
    if PLAYING.swap(playing, Ordering::AcqRel) && !playing {
        crate::log("video: ultrawide");
    }
    // SAFETY: REAL_CLOSE is the game's own BinkClose import.
    unsafe {
        let real: BinkHandleFn = std::mem::transmute(REAL_CLOSE.load(Ordering::Acquire));
        real(handle);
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
    fn squeezes_only_wide_viewports() {
        assert!(is_wider_than_video(3440, 1440));
        assert!(!is_wider_than_video(2560, 1440));
        assert!(!is_wider_than_video(1919, 1080));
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
