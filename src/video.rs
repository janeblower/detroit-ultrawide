//! Tracks full-screen pre-rendered Bink videos.
//!
//! Videos opened by the Scaleform UI (the boot videos) are placed at 16:9 by the UI itself
//! (0x140bc4748). The rest the engine draws across the whole render viewport, which the
//! ultrawide patch makes as wide as the screen; `movie` narrows that one draw back to 16:9.
//! While either kind plays, the present hook fills the bars.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
static ENGINE_PLAYING: AtomicBool = AtomicBool::new(false);

struct Cinematic {
    handle: usize,
    /// Drawn by the engine across the viewport rather than placed by the UI.
    engine: bool,
    started: bool,
}

/// Open cinematics.
struct Cinematics(Vec<Cinematic>);

impl Cinematics {
    fn open(&mut self, handle: usize, engine: bool) {
        self.0.push(Cinematic {
            handle,
            engine,
            started: false,
        });
    }

    /// Returns true on the first decoded frame of a tracked cinematic.
    fn advance(&mut self, handle: usize) -> bool {
        self.0
            .iter_mut()
            .find(|c| c.handle == handle)
            .is_some_and(|c| !std::mem::replace(&mut c.started, true))
    }

    fn close(&mut self, handle: usize) {
        self.0.retain(|c| c.handle != handle);
    }

    /// Started cinematics that haven't reached their last frame.
    fn playing(&self, unfinished: impl Fn(usize) -> bool) -> impl Iterator<Item = &Cinematic> {
        self.0
            .iter()
            .filter(move |c| c.started && unfinished(c.handle))
    }
}

/// Engines keep some videos open after their last frame (flashbacks, until the scene ends), and
/// pausing only stops decoding, so the frame counter is what tells a finished video apart.
fn unfinished(handle: usize) -> bool {
    // SAFETY: tracked handles are open (removed before BinkClose, under the same lock); HBINK
    // starts with Width, Height, Frames, FrameNum.
    unsafe {
        let fields = handle as *const u32;
        fields.add(3).read() < fields.add(2).read()
    }
}

fn cinematics() -> std::sync::MutexGuard<'static, Cinematics> {
    CINEMATICS.lock().unwrap_or_else(|e| e.into_inner())
}

/// True from the first frame of a full-screen pre-rendered video until its last, paused or not.
/// Called once per present; it also refreshes `engine_playing`.
pub fn active() -> bool {
    let list = cinematics();
    let (playing, engine) = list
        .playing(unfinished)
        .fold((false, false), |(_, engine), c| (true, engine || c.engine));
    drop(list);
    ENGINE_PLAYING.store(engine, Ordering::Release);
    if PLAYING.swap(playing, Ordering::AcqRel) != playing {
        crate::log(if playing {
            "video: 16:9 with blur fill"
        } else {
            "video: ultrawide"
        });
    }
    playing
}

/// True while a video the engine draws across the viewport is playing, as of the last present.
pub fn engine_playing() -> bool {
    ENGINE_PLAYING.load(Ordering::Acquire)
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
        let frames = handle.cast::<u32>().add(2).read();
        let cinematic = is_cinematic(width, height, flags);
        crate::log(&format!(
            "BinkOpen {width}x{height} {frames} frames flags {flags:#x} caller RVA {caller:#x} \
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
    cinematics().advance(handle as usize);
    // SAFETY: REAL_DO_FRAME is the game's own BinkDoFrameAsyncMulti import.
    unsafe {
        let real: BinkDoFrameFn = std::mem::transmute(REAL_DO_FRAME.load(Ordering::Acquire));
        real(handle, threads, count)
    }
}

unsafe extern "system" fn bink_close(handle: *mut c_void) {
    cinematics().close(handle as usize);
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
        let mut list = Cinematics(Vec::new());
        let engine_playing =
            |list: &Cinematics, finished: usize| list.playing(|h| h != finished).any(|c| c.engine);
        list.open(1, false);
        list.open(2, true);
        list.open(3, true);
        assert_eq!(list.playing(|_| true).count(), 0, "nothing has started yet");
        assert!(list.advance(1));
        assert!(!list.advance(1), "only the first frame starts playback");
        assert!(!list.advance(9), "untracked handles are ignored");
        assert!(!engine_playing(&list, 0), "the UI video is already 16:9");
        assert!(list.advance(2));
        assert!(engine_playing(&list, 0));
        assert!(!engine_playing(&list, 2), "video 2 reached its last frame");
        list.close(1);
        list.close(2);
        assert_eq!(list.playing(|_| true).count(), 0, "video 3 never played");
        list.close(3);
        assert!(list.0.is_empty());
    }
}
