//! Narrows the engine's full-screen video draw to a centred 16:9 rect.
//!
//! The engine draws the current Bink frame with one full-screen triangle into its composition
//! target, before the UI. Its pipeline uses a dynamic viewport inherited from earlier passes, so
//! while an engine cinematic plays that draw gets a 16:9 viewport and the old one is put back.
//! The UI is drawn later at its normal size, so pause menus and subtitles are left alone.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use ash::vk;
use ash::vk::Handle;

/// FNV-1a of the SPIR-V of the video fragment shader (872 bytes, samples the decoded frame).
const VIDEO_SHADER_HASH: u64 = 0x20d6_5ff7_c063_e92a;
const VIDEO_SHADER_SIZE: usize = 872;

static REAL_CREATE_MODULE: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY_MODULE: AtomicUsize = AtomicUsize::new(0);
static REAL_CREATE_PIPELINES: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY_PIPELINE: AtomicUsize = AtomicUsize::new(0);
static REAL_BIND_PIPELINE: AtomicUsize = AtomicUsize::new(0);
static REAL_SET_VIEWPORT: AtomicUsize = AtomicUsize::new(0);
static REAL_DRAW: AtomicUsize = AtomicUsize::new(0);

static VIDEO_MODULES: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Checked on every pipeline bind, so lock-free; 0 marks a free slot.
static VIDEO_PIPELINES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

thread_local! {
    /// Command buffers are recorded on one thread at a time; state is keyed by the buffer so an
    /// interleaved recording just skips the fix.
    static BOUND: Cell<(u64, bool)> = const { Cell::new((0, false)) };
    static VIEWPORT: Cell<(u64, vk::Viewport)> = Cell::new((0, vk::Viewport::default()));
}

macro_rules! real {
    ($slot:ident, $ty:ty) => {
        // SAFETY: the slot holds the game's original import of this exact function.
        unsafe { std::mem::transmute::<usize, $ty>($slot.load(Ordering::Acquire)) }
    };
}

/// # Safety
/// `base` must be the mapped game image.
pub unsafe fn install(base: *mut u8) -> Result<(), String> {
    let hooks: [(&str, usize, &AtomicUsize); 7] = [
        (
            "vkCreateShaderModule",
            create_module as *const () as usize,
            &REAL_CREATE_MODULE,
        ),
        (
            "vkDestroyShaderModule",
            destroy_module as *const () as usize,
            &REAL_DESTROY_MODULE,
        ),
        (
            "vkCreateGraphicsPipelines",
            create_pipelines as *const () as usize,
            &REAL_CREATE_PIPELINES,
        ),
        (
            "vkDestroyPipeline",
            destroy_pipeline as *const () as usize,
            &REAL_DESTROY_PIPELINE,
        ),
        (
            "vkCmdBindPipeline",
            bind_pipeline as *const () as usize,
            &REAL_BIND_PIPELINE,
        ),
        (
            "vkCmdSetViewport",
            set_viewport as *const () as usize,
            &REAL_SET_VIEWPORT,
        ),
        ("vkCmdDraw", draw as *const () as usize, &REAL_DRAW),
    ];
    for (name, hook, real) in hooks {
        // SAFETY: forwarded from the caller.
        real.store(
            unsafe { crate::iat::hook(base, "vulkan-1.dll", name, hook)? },
            Ordering::Release,
        );
    }
    Ok(())
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn video_modules() -> std::sync::MutexGuard<'static, Vec<u64>> {
    VIDEO_MODULES.lock().unwrap_or_else(|e| e.into_inner())
}

fn is_video_pipeline(pipeline: u64) -> bool {
    pipeline != 0
        && VIDEO_PIPELINES
            .iter()
            .any(|p| p.load(Ordering::Acquire) == pipeline)
}

/// The 16:9 part of `viewport`, placed like the game's own pillarbox; None if it isn't wider.
pub fn pillarbox(viewport: &vk::Viewport) -> Option<vk::Viewport> {
    let bars = crate::fill::bars(viewport.width as u32, viewport.height as u32)?;
    Some(vk::Viewport {
        x: viewport.x + bars.bar as f32,
        width: bars.content as f32,
        ..*viewport
    })
}

unsafe extern "system" fn create_module(
    device: vk::Device,
    info: *const vk::ShaderModuleCreateInfo,
    allocator: *const vk::AllocationCallbacks,
    out: *mut vk::ShaderModule,
) -> vk::Result {
    let real = real!(REAL_CREATE_MODULE, vk::PFN_vkCreateShaderModule);
    // SAFETY: arguments come straight from the game.
    let result = unsafe { real(device, info, allocator, out) };
    // SAFETY: a valid create info whose code holds `code_size` bytes.
    let info = unsafe { &*info };
    if result == vk::Result::SUCCESS && info.code_size == VIDEO_SHADER_SIZE {
        // SAFETY: as above.
        let code = unsafe { std::slice::from_raw_parts(info.p_code.cast::<u8>(), info.code_size) };
        if fnv1a(code) == VIDEO_SHADER_HASH {
            // SAFETY: written by the successful call.
            video_modules().push(unsafe { *out }.as_raw());
        }
    }
    result
}

unsafe extern "system" fn destroy_module(
    device: vk::Device,
    module: vk::ShaderModule,
    allocator: *const vk::AllocationCallbacks,
) {
    video_modules().retain(|&m| m != module.as_raw());
    let real = real!(REAL_DESTROY_MODULE, vk::PFN_vkDestroyShaderModule);
    // SAFETY: arguments come straight from the game.
    unsafe { real(device, module, allocator) }
}

unsafe extern "system" fn create_pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo,
    allocator: *const vk::AllocationCallbacks,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let real = real!(REAL_CREATE_PIPELINES, vk::PFN_vkCreateGraphicsPipelines);
    // SAFETY: arguments come straight from the game.
    let result = unsafe { real(device, cache, count, infos, allocator, out) };
    let modules = video_modules();
    if modules.is_empty() {
        return result;
    }
    // SAFETY: `count` create infos in, `count` pipelines out (null where creation failed).
    let (infos, pipelines) = unsafe {
        (
            std::slice::from_raw_parts(infos, count as usize),
            std::slice::from_raw_parts(out, count as usize),
        )
    };
    for (info, pipeline) in infos.iter().zip(pipelines) {
        // SAFETY: each create info lists `stage_count` stages.
        let stages =
            unsafe { std::slice::from_raw_parts(info.p_stages, info.stage_count as usize) };
        let video = stages.iter().any(|s| modules.contains(&s.module.as_raw()));
        if video && *pipeline != vk::Pipeline::null() {
            let free = VIDEO_PIPELINES.iter().find(|p| {
                p.compare_exchange(0, pipeline.as_raw(), Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            });
            if free.is_none() {
                crate::log("video pipeline table full");
            }
        }
    }
    result
}

unsafe extern "system" fn destroy_pipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    allocator: *const vk::AllocationCallbacks,
) {
    if pipeline != vk::Pipeline::null() {
        for slot in &VIDEO_PIPELINES {
            let _ =
                slot.compare_exchange(pipeline.as_raw(), 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }
    let real = real!(REAL_DESTROY_PIPELINE, vk::PFN_vkDestroyPipeline);
    // SAFETY: arguments come straight from the game.
    unsafe { real(device, pipeline, allocator) }
}

unsafe extern "system" fn bind_pipeline(
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    if bind_point == vk::PipelineBindPoint::GRAPHICS {
        BOUND.set((cb.as_raw(), is_video_pipeline(pipeline.as_raw())));
    }
    let real = real!(REAL_BIND_PIPELINE, vk::PFN_vkCmdBindPipeline);
    // SAFETY: arguments come straight from the game.
    unsafe { real(cb, bind_point, pipeline) }
}

unsafe extern "system" fn set_viewport(
    cb: vk::CommandBuffer,
    first: u32,
    count: u32,
    viewports: *const vk::Viewport,
) {
    if first == 0 && count > 0 {
        // SAFETY: the game passes `count` viewports.
        VIEWPORT.set((cb.as_raw(), unsafe { *viewports }));
    }
    let real = real!(REAL_SET_VIEWPORT, vk::PFN_vkCmdSetViewport);
    // SAFETY: arguments come straight from the game.
    unsafe { real(cb, first, count, viewports) }
}

unsafe extern "system" fn draw(
    cb: vk::CommandBuffer,
    vertices: u32,
    instances: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let real = real!(REAL_DRAW, vk::PFN_vkCmdDraw);
    let (bound_cb, video) = BOUND.get();
    let (viewport_cb, viewport) = VIEWPORT.get();
    let narrowed = (video
        && bound_cb == cb.as_raw()
        && viewport_cb == cb.as_raw()
        && crate::video::engine_playing())
    .then(|| pillarbox(&viewport))
    .flatten();
    let Some(narrowed) = narrowed else {
        // SAFETY: arguments come straight from the game.
        return unsafe { real(cb, vertices, instances, first_vertex, first_instance) };
    };
    let set = real!(REAL_SET_VIEWPORT, vk::PFN_vkCmdSetViewport);
    // SAFETY: the bound pipeline takes a dynamic viewport; the game's one is restored after, as
    // later passes rely on it without setting their own.
    unsafe {
        set(cb, 0, 1, &narrowed);
        real(cb, vertices, instances, first_vertex, first_instance);
        set(cb, 0, 1, &viewport);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_like_the_capture() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn narrows_to_the_game_pillarbox() {
        let full = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 3440.0,
            height: 1440.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let narrowed = pillarbox(&full).expect("ultrawide");
        assert_eq!((narrowed.x, narrowed.width), (440.0, 2560.0));
        assert_eq!((narrowed.y, narrowed.height), (0.0, 1440.0));
        let wide16x9 = vk::Viewport {
            width: 2560.0,
            ..full
        };
        assert!(pillarbox(&wide16x9).is_none());
    }
}
