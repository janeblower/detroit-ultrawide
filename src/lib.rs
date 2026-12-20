//! Ultrawide fix for Detroit: Become Human (Steam build 12158144), loaded as a dinput8.dll proxy.

mod bars;
mod fill;
mod hud;
mod iat;
mod movie;
mod sys;
mod video;
mod vulkan;

use std::ffi::{CStr, c_void};
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

struct Patch {
    rva: usize,
    old: &'static [u8],
    new: &'static [u8],
}

const PATCHES: &[Patch] = &[
    // Aspect mode 0 (16:9) takes the display-aspect branch, so the viewport fills the screen.
    Patch {
        rva: 0x15c4c6,
        old: &[0x74, 0x44],
        new: &[0x74, 0x13],
    },
    // Same for the windowed-size clamp.
    Patch {
        rva: 0x1512ca,
        old: &[0x74, 0x38],
        new: &[0x74, 0x0f],
    },
    // int3 padding: movss xmm0,[16/9]; jmp hfov_to_vfov.
    Patch {
        rva: 0xad5ac0,
        old: &[0xcc; 13],
        new: &[
            0xf3, 0x0f, 0x10, 0x05, 0xcc, 0x76, 0x3c, 0x01, 0xe9, 0x43, 0x28, 0x71, 0xff,
        ],
    },
    // Gameplay camera converts its FOV at 16:9 instead of the screen aspect (Hor+).
    Patch {
        rva: 0xadae43,
        old: &[0xe8, 0xc8, 0xd4, 0x70, 0xff],
        new: &[0xe8, 0x78, 0xac, 0xff, 0xff],
    },
    // Cutscene cameras take the viewport aspect instead of the authored 16:9 one.
    Patch {
        rva: 0x16ac81,
        old: &[0x74, 0x0b],
        new: &[0xeb, 0x0b],
    },
    // int3 padding: UI half extent float, rewritten by the HUD hook for the current resolution.
    Patch {
        rva: UI_HALF_EXTENT_RVA,
        old: &[0xcc; 4],
        new: &[0x00, 0x00, 0x00, 0x3f],
    },
    // UI layout reads that float instead of the shared 0.5 constant.
    Patch {
        rva: 0xbc1f09,
        old: &[0x3f, 0xb0, 0x2d, 0x01],
        new: &[0xc7, 0x26, 0xf1, 0xff],
    },
];

const UI_HALF_EXTENT_RVA: usize = 0xad45d4;
const HUD_LAYOUT_RVA: usize = 0xbc1c30;
const HUD_LAYOUT_SLOT_RVA: usize = 0x1e8ece8;

// HUD piece fields, from the layout function at 0x140bc1c30.
const PIECE_PIVOT: usize = 0xd0;
const PIECE_OFFSET: usize = 0xd8;
const PIECE_SCALE: usize = 0xe0;
const PIECE_FLAGS: usize = 0xe8;
const PIECE_ANCHOR_MODE: usize = 0xec;
const PIECE_ANCHOR: usize = 0xed;
const PIECE_LAYER: usize = 0x1b0;
const PIECE_SIZE: usize = 0x228;
const LAYER_RECT_VFUNC: usize = 0x98;
const CTX_USE_ALT_SIZE: usize = 0x1208;
const CTX_SCREEN_SIZE: usize = 0x119c;

type LayoutFn = unsafe extern "system" fn(*mut u8, *mut u8, f32);
type RectFn = unsafe extern "system" fn(*mut u8, *mut [f32; 4]) -> *mut c_void;

static ORIGINAL_LAYOUT: AtomicUsize = AtomicUsize::new(0);
static UI_HALF_EXTENT: AtomicPtr<f32> = AtomicPtr::new(std::ptr::null_mut());

pub(crate) fn log(message: &str) {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let path = exe.with_file_name("DetroitUltrawide.log");
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{message}");
    }
}

/// # Safety
/// `base` must be the loaded game image and every range must be mapped.
unsafe fn install(base: *mut u8) -> Result<(), String> {
    // SAFETY: the caller guarantees `base` is the mapped game image; all RVAs are inside
    // .text/.rdata and their bytes are checked before anything is written.
    unsafe {
        let read = |rva: usize, len: usize| std::slice::from_raw_parts(base.add(rva), len);
        if let Some(bad) = PATCHES.iter().find(|p| read(p.rva, p.old.len()) != p.old) {
            return Err(format!(
                "unexpected bytes at RVA {:#x}: unsupported game build",
                bad.rva
            ));
        }
        let slot = base.add(HUD_LAYOUT_SLOT_RVA) as *mut usize;
        let layout = base as usize + HUD_LAYOUT_RVA;
        if slot.read() != layout {
            return Err("HUD layout vtable slot differs: unsupported game build".into());
        }

        for p in PATCHES {
            sys::write_code(base.add(p.rva), p.new)?;
        }
        // The hook rewrites the half extent every layout call, so its page stays writable.
        let half_extent = base.add(UI_HALF_EXTENT_RVA);
        sys::make_writable(half_extent, 4)?;
        UI_HALF_EXTENT.store(half_extent.cast(), Ordering::Release);

        ORIGINAL_LAYOUT.store(layout, Ordering::Release);
        sys::write_code(
            slot.cast(),
            &(hud_layout_hook as *const () as usize).to_ne_bytes(),
        )?;
        Ok(())
    }
}

unsafe fn field<T: Copy>(object: *mut u8, offset: usize) -> T {
    // SAFETY: callers pass live game objects and offsets taken from the game's own code.
    unsafe { object.add(offset).cast::<T>().read_unaligned() }
}

/// Screen size the layout function uses (0x140bc1ea1).
unsafe fn screen_aspect(ctx: *mut u8) -> Option<f32> {
    // SAFETY: `ctx` is the live layout context the game passed to the hook.
    unsafe {
        let extra = if field::<u32>(ctx, CTX_USE_ALT_SIZE) != 0 {
            0x10
        } else {
            0
        };
        let width = field::<u32>(ctx, CTX_SCREEN_SIZE + extra);
        let height = field::<u32>(ctx, CTX_SCREEN_SIZE + extra + 4);
        (width != 0 && height != 0).then(|| width as f32 / height as f32)
    }
}

unsafe fn piece_correction(piece: *mut u8, k: f32, aspect: f32) -> Option<(f32, f32)> {
    // SAFETY: `piece` is a live HUD piece; its layer vtable is the game's own.
    unsafe {
        let fixable = field::<u32>(piece, PIECE_FLAGS) & 8 != 0
            && field::<u8>(piece, PIECE_ANCHOR_MODE) == 3
            && field::<f32>(piece, PIECE_SCALE) > 0.0;
        let layer = field::<*mut u8>(piece, PIECE_LAYER);
        if !fixable || layer.is_null() {
            return None;
        }
        let rect_fn: RectFn = std::mem::transmute(
            field::<*const usize>(layer, 0)
                .byte_add(LAYER_RECT_VFUNC)
                .read(),
        );
        let mut rect = [0f32; 4];
        rect_fn(layer, &mut rect);
        let piece_data = hud::Piece {
            pivot: (field(piece, PIECE_PIVOT), field(piece, PIECE_PIVOT + 4)),
            size: (field(piece, PIECE_SIZE), field(piece, PIECE_SIZE + 4)),
            rect: (rect[0], rect[2], rect[3]),
            anchor: field(piece, PIECE_ANCHOR),
            offset_y: field(piece, PIECE_OFFSET + 4),
        };
        hud::correction(&piece_data, k, aspect)
    }
}

unsafe extern "system" fn hud_layout_hook(piece: *mut u8, ctx: *mut u8, arg: f32) {
    // SAFETY: called by the game in place of the original layout with its own arguments.
    unsafe {
        let original: LayoutFn = std::mem::transmute(ORIGINAL_LAYOUT.load(Ordering::Acquire));
        let Some(aspect) = (!piece.is_null() && !ctx.is_null())
            .then(|| screen_aspect(ctx))
            .flatten()
        else {
            return original(piece, ctx, arg);
        };
        let k = hud::ui_half_extent(aspect);
        UI_HALF_EXTENT.load(Ordering::Acquire).write_volatile(k);

        let delta = if k > hud::VANILLA_HALF_EXTENT {
            piece_correction(piece, k, aspect)
        } else {
            None
        };
        let Some((dx, dy)) = delta else {
            return original(piece, ctx, arg);
        };
        let offset = piece.add(PIECE_OFFSET).cast::<[f32; 2]>();
        let saved = offset.read_unaligned();
        let moved = [saved[0] + dx, saved[1] + dy];
        offset.write_unaligned(moved);
        original(piece, ctx, arg);
        // Put the authored offset back unless the game changed it during layout.
        let after = offset.read_unaligned();
        let restored = [
            if after[0] == moved[0] {
                saved[0]
            } else {
                after[0]
            },
            if after[1] == moved[1] {
                saved[1]
            } else {
                after[1]
            },
        ];
        offset.write_unaligned(restored);
    }
}

#[unsafe(no_mangle)]
extern "system" fn DllMain(_module: *mut c_void, reason: u32, _reserved: *mut c_void) -> i32 {
    const DLL_PROCESS_ATTACH: u32 = 1;
    if reason == DLL_PROCESS_ATTACH {
        // SAFETY: the null module handle is the game executable, mapped before its imports load.
        let base: *mut u8 = unsafe { sys::GetModuleHandleW(std::ptr::null()).cast() };
        // SAFETY: `base` is the mapped game image for all three installers.
        let result = unsafe { install(base) };
        match result {
            Ok(()) => log("ultrawide fix installed"),
            Err(e) => {
                log(&format!("ultrawide fix not installed: {e}"));
                return 1;
            }
        }
        // Video handling only makes sense on top of the ultrawide patches.
        match unsafe { video::install(base) } {
            Ok(()) => log("video pillarbox installed"),
            Err(e) => log(&format!("video pillarbox not installed: {e}")),
        }
        match unsafe { vulkan::install(base) } {
            Ok(()) => log("blur fill hooks installed"),
            Err(e) => log(&format!("blur fill hooks not installed: {e}")),
        }
        match unsafe { movie::install(base) } {
            Ok(()) => log("video draw hooks installed"),
            Err(e) => log(&format!("video draw hooks not installed: {e}")),
        }
    }
    1
}

fn real_proc(name: &CStr) -> usize {
    static REAL: OnceLock<usize> = OnceLock::new();
    let module = *REAL.get_or_init(sys::load_system_dinput8);
    if module == 0 {
        return 0;
    }
    // SAFETY: `module` is a loaded library handle and `name` is NUL-terminated.
    unsafe { sys::GetProcAddress(module as *mut c_void, name.as_ptr()) as usize }
}

const E_FAIL: i32 = 0x8000_4005_u32 as i32;

macro_rules! forward {
    ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty, $fail:expr) => {
        #[unsafe(no_mangle)]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            let proc = real_proc(&std::ffi::CString::new(stringify!($name)).unwrap_or_default());
            if proc == 0 {
                return $fail;
            }
            // SAFETY: `proc` is the real dinput8 export with the same signature.
            unsafe {
                let f: unsafe extern "system" fn($($ty),*) -> $ret = std::mem::transmute(proc);
                f($($arg),*)
            }
        }
    };
}

forward!(DirectInput8Create(h: *mut c_void, v: u32, riid: *const c_void, out: *mut *mut c_void, outer: *mut c_void) -> i32, E_FAIL);
forward!(DllCanUnloadNow() -> i32, E_FAIL);
forward!(DllGetClassObject(clsid: *const c_void, riid: *const c_void, out: *mut *mut c_void) -> i32, E_FAIL);
forward!(DllRegisterServer() -> i32, E_FAIL);
forward!(DllUnregisterServer() -> i32, E_FAIL);
forward!(GetdfDIJoystick() -> *const c_void, std::ptr::null());
