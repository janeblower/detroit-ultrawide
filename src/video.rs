//! Tracks full-screen pre-rendered Bink videos and keeps them at 16:9 while they play.
//!
//! The engine draws videos across the whole render viewport, which the ultrawide patch makes as
//! wide as the screen, so they come out stretched; while one is playing the present hook squeezes
//! the frame back to 16:9 and fills the bars. Videos opened by the Scaleform UI (the boot videos)
//! are placed at 16:9 by the UI itself (0x140bc4748), so the hook only fills the bars. The game's viewport is never touched at runtime: resizing it after a
//! level loaded under a video ended in VK_ERROR_DEVICE_LOST.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::hud::VANILLA_ASPECT;

/// Return address of the UI's call to the BinkOpen wrapper 0x140bd77a0.
const UI_OPENER_RVA: usize = 0xbca0c6;

/// Set on the long-lived in-game 1080p video (opened from a file handle), never on cinematics.
const BINK_FILE_HANDLE: u32 = 0x0080_0000;

type BinkOpenFn = unsafe extern "system" fn(*const i8, u32) -> *mut c_void;
type BinkHandleFn = unsafe extern "system" fn(*mut c_void);
type BinkDoFrameFn = unsafe extern "system" fn(*mut c_void, *mut u32, i32) -> i32;

static REAL_OPEN: AtomicUsize = AtomicUsize::new(0);
static REAL_CLOSE: AtomicUsize = AtomicUsize::new(0);
static REAL_DO_FRAME: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static CINEMATICS: Mutex<Cinematics> = Mutex::new(Cinematics(Vec::new()));
static PLAYING: AtomicBool = AtomicBool::new(false);
/// A paused video stops decoding; once its last frame is this old the pause menu is on screen.
const FRAME_TIMEOUT: Duration = Duration::from_millis(300);

struct Cinematic {
    handle: usize,
    stretched: bool,
    last_frame: Option<Instant>,
}

/// Open cinematics.
struct Cinematics(Vec<Cinematic>);

impl Cinematics {
    fn open(&mut self, handle: usize, stretched: bool) {
        self.0.push(Cinematic {
            handle,
            stretched,
            last_frame: None,
        });
    }

    /// Records a decoded frame; returns true on the first frame of a tracked cinematic.
    fn advance(&mut self, handle: usize, now: Instant) -> bool {
        self.0
            .iter_mut()
            .find(|c| c.handle == handle)
            .is_some_and(|c| c.last_frame.replace(now).is_none())
    }

    /// Returns whether any cinematic is still playing.
    fn close(&mut self, handle: usize) -> bool {
        self.0.retain(|c| c.handle != handle);
        self.0.iter().any(|c| c.last_frame.is_some())
    }

    /// `Some(stretched)` while a cinematic is still decoding frames.
    fn showing(&self, now: Instant) -> Option<bool> {
        self.0
            .iter()
            .filter(|c| c.last_frame.is_some_and(|t| now - t < FRAME_TIMEOUT))
            .fold(None, |any, c| Some(any.unwrap_or(false) || c.stretched))
    }
}

fn cinematics() -> std::sync::MutexGuard<'static, Cinematics> {
    CINEMATICS.lock().unwrap_or_else(|e| e.into_inner())
}

/// `Some` while a full-screen pre-rendered video is on screen; `true` when the engine drew it
/// stretched across the whole screen, `false` when the UI already placed it at 16:9.
pub fn showing() -> Option<bool> {
    cinematics().showing(Instant::now())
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
    // SAFETY: the caller guarantees `base` is the mapped image.
    unsafe {
        BASE.store(base as usize, Ordering::Release);
        let hooks: [(&str, usize, &AtomicUsize); 3] = [
            ("BinkOpen", bink_open as *const () as usize, &REAL_OPEN),
            ("BinkClose", bink_close as *const () as usize, &REAL_CLOSE),
            (
                "BinkDoFrameAsyncMulti",
                bink_do_frame as *const () as usize,
                &REAL_DO_FRAME,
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
    let base = BASE.load(Ordering::Acquire);
    let [caller, opener] = crate::sys::callers().map(|a| a.wrapping_sub(base));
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
            "BinkOpen {width}x{height} flags {flags:#x} caller RVA {caller:#x} \
             opener RVA {opener:#x} cinematic {cinematic}"
        ));
        if cinematic {
            cinematics().open(handle as usize, opener != UI_OPENER_RVA);
        }
        handle
    }
}

/// Every shown frame is decoded here; flashbacks synced to a scene never reach BinkNextFrame.
unsafe extern "system" fn bink_do_frame(handle: *mut c_void, threads: *mut u32, count: i32) -> i32 {
    if cinematics().advance(handle as usize, Instant::now())
        && !PLAYING.swap(true, Ordering::AcqRel)
    {
        crate::log("video: 16:9 with blur fill");
    }
    // SAFETY: REAL_DO_FRAME is the game's own BinkDoFrameAsyncMulti import.
    unsafe {
        let real: BinkDoFrameFn = std::mem::transmute(REAL_DO_FRAME.load(Ordering::Acquire));
        real(handle, threads, count)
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
    fn ignores_file_handle_videos() {
        assert!(is_cinematic(1920, 1080, 0x0410_4440));
        assert!(!is_cinematic(1920, 1080, 0x0090_4440));
        assert!(!is_cinematic(1024, 512, 0x0410_4440));
    }

    #[test]
    fn playback_follows_bink_events() {
        let t = Instant::now();
        let mut list = Cinematics(Vec::new());
        list.open(1, false);
        list.open(2, true);
        list.open(3, true);
        assert_eq!(list.showing(t), None, "nothing has started yet");
        assert!(list.advance(1, t));
        assert!(!list.advance(1, t), "only the first frame starts playback");
        assert!(!list.advance(9, t), "untracked handles are ignored");
        assert_eq!(list.showing(t), Some(false), "the UI video is already 16:9");
        assert!(list.advance(2, t));
        assert_eq!(list.showing(t), Some(true));
        assert_eq!(
            list.showing(t + FRAME_TIMEOUT),
            None,
            "paused videos stop decoding"
        );
        assert!(!list.advance(2, t + FRAME_TIMEOUT));
        assert_eq!(list.showing(t + FRAME_TIMEOUT), Some(true), "resumed");
        assert!(list.close(1), "video 2 is still playing");
        assert!(!list.close(2), "video 3 was opened but never played");
        assert!(!list.close(3));
        assert!(list.0.is_empty());
    }
}
