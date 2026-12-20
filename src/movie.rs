//! Draws the engine's full-screen video at 16:9 with blurred bars, inside the engine's own pass.
//!
//! The engine draws the current Bink frame with one full-screen triangle into its composition
//! target, before the UI. Its pipeline uses a dynamic viewport inherited from earlier passes, so
//! while an engine video is open that draw gets a 16:9 viewport, `bars` paints the sides, and the
//! engine's state is put back. Flashbacks stay open after their last frame but are no longer
//! drawn, so the draw itself is what says the video is on screen, paused or not.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use ash::vk;
use ash::vk::Handle;

use crate::bars::{EngineBars, EngineDraw};

/// FNV-1a of the SPIR-V of the video fragment shader: `out_Color = texture(diffuseMap, uv)`.
const VIDEO_SHADER_HASH: u64 = 0x20d6_5ff7_c063_e92a;
const VIDEO_SHADER_SIZE: usize = 872;
const MAX_SETS: usize = 4;
const MAX_DYNAMIC_OFFSETS: usize = 8;

static REAL_CREATE_MODULE: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY_MODULE: AtomicUsize = AtomicUsize::new(0);
static REAL_CREATE_RENDER_PASS: AtomicUsize = AtomicUsize::new(0);
static REAL_CREATE_PIPELINES: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY_PIPELINE: AtomicUsize = AtomicUsize::new(0);
static REAL_BIND_PIPELINE: AtomicUsize = AtomicUsize::new(0);
static REAL_BIND_SETS: AtomicUsize = AtomicUsize::new(0);
static REAL_SET_VIEWPORT: AtomicUsize = AtomicUsize::new(0);
static REAL_SET_SCISSOR: AtomicUsize = AtomicUsize::new(0);
static REAL_DRAW: AtomicUsize = AtomicUsize::new(0);
static REAL_END_RENDER_PASS: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct Shaders {
    /// Modules created from the video shader, and its code.
    modules: Vec<u64>,
    code: Vec<u32>,
    /// First attachment format of every render pass.
    pass_formats: HashMap<u64, vk::Format>,
    /// Video pipelines: layout and target format.
    pipelines: HashMap<u64, (vk::PipelineLayout, vk::Format)>,
}

static SHADERS: Mutex<Option<Shaders>> = Mutex::new(None);
/// Checked on every pipeline bind, so lock-free; 0 marks a free slot.
static VIDEO_PIPELINES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// `Err` once creation failed, so it isn't retried every frame.
static BARS: Mutex<Option<Result<EngineBars, ()>>> = Mutex::new(None);
static DRAWN: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
struct BoundSets {
    layout: vk::PipelineLayout,
    first: u32,
    sets: [vk::DescriptorSet; MAX_SETS],
    count: usize,
    offsets: [u32; MAX_DYNAMIC_OFFSETS],
    offset_count: usize,
}

const NO_SETS: BoundSets = BoundSets {
    layout: vk::PipelineLayout::null(),
    first: 0,
    sets: [vk::DescriptorSet::null(); MAX_SETS],
    count: 0,
    offsets: [0; MAX_DYNAMIC_OFFSETS],
    offset_count: 0,
};

thread_local! {
    // Command buffers are recorded on one thread at a time; state is keyed by the buffer so an
    // interleaved recording just skips the fix.
    static PIPELINE: Cell<(u64, vk::Pipeline, bool)> = const { Cell::new((0, vk::Pipeline::null(), false)) };
    static SETS: Cell<(u64, BoundSets)> = const { Cell::new((0, NO_SETS)) };
    static VIEWPORT: Cell<(u64, vk::Viewport)> = Cell::new((0, vk::Viewport::default()));
    static SCISSOR: Cell<(u64, vk::Rect2D)> = Cell::new((0, vk::Rect2D::default()));
    /// The buffer whose current pass drew the video; the blur is refreshed when it ends.
    static ARMED: Cell<u64> = const { Cell::new(0) };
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
    let hooks: [(&str, usize, &AtomicUsize); 11] = [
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
            "vkCreateRenderPass",
            create_render_pass as *const () as usize,
            &REAL_CREATE_RENDER_PASS,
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
            "vkCmdBindDescriptorSets",
            bind_sets as *const () as usize,
            &REAL_BIND_SETS,
        ),
        (
            "vkCmdSetViewport",
            set_viewport as *const () as usize,
            &REAL_SET_VIEWPORT,
        ),
        (
            "vkCmdSetScissor",
            set_scissor as *const () as usize,
            &REAL_SET_SCISSOR,
        ),
        ("vkCmdDraw", draw as *const () as usize, &REAL_DRAW),
        (
            "vkCmdEndRenderPass",
            end_render_pass as *const () as usize,
            &REAL_END_RENDER_PASS,
        ),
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

/// Called once per present.
pub fn on_present() {
    if !DRAWN.swap(false, Ordering::AcqRel)
        && let Some(Ok(bars)) = bars().as_mut()
    {
        bars.video_gone();
    }
}

/// # Safety
/// The device is being destroyed, so none of our commands are pending.
pub unsafe fn destroy(device: &ash::Device) {
    if let Some(Ok(mut bars)) = bars().take() {
        // SAFETY: forwarded from the caller.
        unsafe { bars.destroy(device) };
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn shaders<R>(f: impl FnOnce(&mut Shaders) -> R) -> R {
    let mut guard = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(Shaders::default))
}

fn bars() -> std::sync::MutexGuard<'static, Option<Result<EngineBars, ()>>> {
    BARS.lock().unwrap_or_else(|e| e.into_inner())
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
        // SAFETY: as above; SPIR-V is u32-aligned.
        let code = unsafe { std::slice::from_raw_parts(info.p_code, info.code_size / 4) };
        let bytes = unsafe { std::slice::from_raw_parts(info.p_code.cast::<u8>(), info.code_size) };
        if fnv1a(bytes) == VIDEO_SHADER_HASH {
            // SAFETY: written by the successful call.
            let module = unsafe { *out }.as_raw();
            shaders(|s| {
                s.modules.push(module);
                s.code = code.to_vec();
            });
        }
    }
    result
}

unsafe extern "system" fn destroy_module(
    device: vk::Device,
    module: vk::ShaderModule,
    allocator: *const vk::AllocationCallbacks,
) {
    shaders(|s| s.modules.retain(|&m| m != module.as_raw()));
    let real = real!(REAL_DESTROY_MODULE, vk::PFN_vkDestroyShaderModule);
    // SAFETY: arguments come straight from the game.
    unsafe { real(device, module, allocator) }
}

unsafe extern "system" fn create_render_pass(
    device: vk::Device,
    info: *const vk::RenderPassCreateInfo,
    allocator: *const vk::AllocationCallbacks,
    out: *mut vk::RenderPass,
) -> vk::Result {
    let real = real!(REAL_CREATE_RENDER_PASS, vk::PFN_vkCreateRenderPass);
    // SAFETY: arguments come straight from the game.
    let result = unsafe { real(device, info, allocator, out) };
    // SAFETY: a valid create info listing `attachment_count` attachments.
    let info = unsafe { &*info };
    if result == vk::Result::SUCCESS && info.attachment_count > 0 {
        // SAFETY: as above, and `out` was written.
        let (format, pass) = unsafe { ((*info.p_attachments).format, (*out).as_raw()) };
        shaders(|s| s.pass_formats.insert(pass, format));
    }
    result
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
    // SAFETY: `count` create infos in, `count` pipelines out (null where creation failed).
    let (infos, pipelines) = unsafe {
        (
            std::slice::from_raw_parts(infos, count as usize),
            std::slice::from_raw_parts(out, count as usize),
        )
    };
    shaders(|s| {
        if s.modules.is_empty() {
            return;
        }
        for (info, pipeline) in infos.iter().zip(pipelines) {
            // SAFETY: each create info lists `stage_count` stages.
            let stages =
                unsafe { std::slice::from_raw_parts(info.p_stages, info.stage_count as usize) };
            let video = stages
                .iter()
                .any(|st| s.modules.contains(&st.module.as_raw()));
            if !video || *pipeline == vk::Pipeline::null() {
                continue;
            }
            let format = s
                .pass_formats
                .get(&info.render_pass.as_raw())
                .copied()
                .unwrap_or(vk::Format::UNDEFINED);
            s.pipelines.insert(pipeline.as_raw(), (info.layout, format));
            let free = VIDEO_PIPELINES.iter().any(|p| {
                p.compare_exchange(0, pipeline.as_raw(), Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            });
            if !free {
                crate::log("video pipeline table full");
            }
        }
    });
    result
}

unsafe extern "system" fn destroy_pipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    allocator: *const vk::AllocationCallbacks,
) {
    if is_video_pipeline(pipeline.as_raw()) {
        for slot in &VIDEO_PIPELINES {
            let _ =
                slot.compare_exchange(pipeline.as_raw(), 0, Ordering::AcqRel, Ordering::Acquire);
        }
        shaders(|s| s.pipelines.remove(&pipeline.as_raw()));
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
        PIPELINE.set((cb.as_raw(), pipeline, is_video_pipeline(pipeline.as_raw())));
    }
    let real = real!(REAL_BIND_PIPELINE, vk::PFN_vkCmdBindPipeline);
    // SAFETY: arguments come straight from the game.
    unsafe { real(cb, bind_point, pipeline) }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn bind_sets(
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first: u32,
    count: u32,
    sets: *const vk::DescriptorSet,
    offset_count: u32,
    offsets: *const u32,
) {
    if bind_point == vk::PipelineBindPoint::GRAPHICS {
        let (count, offset_count) = (count as usize, offset_count as usize);
        let mut bound = BoundSets {
            layout,
            first,
            count: if count <= MAX_SETS { count } else { 0 },
            offset_count: if offset_count <= MAX_DYNAMIC_OFFSETS {
                offset_count
            } else {
                0
            },
            ..NO_SETS
        };
        // SAFETY: the game passes `count` sets and `offset_count` offsets.
        unsafe {
            if bound.count == count {
                bound.sets[..count].copy_from_slice(std::slice::from_raw_parts(sets, count));
            }
            if bound.offset_count == offset_count && offset_count > 0 {
                bound.offsets[..offset_count]
                    .copy_from_slice(std::slice::from_raw_parts(offsets, offset_count));
            }
        }
        // Too many to replay: forget them, so the video draw is left alone.
        let fits = bound.count == count && bound.offset_count == offset_count;
        SETS.set((if fits { cb.as_raw() } else { 0 }, bound));
    }
    let real = real!(REAL_BIND_SETS, vk::PFN_vkCmdBindDescriptorSets);
    // SAFETY: arguments come straight from the game.
    unsafe {
        real(
            cb,
            bind_point,
            layout,
            first,
            count,
            sets,
            offset_count,
            offsets,
        )
    }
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

unsafe extern "system" fn set_scissor(
    cb: vk::CommandBuffer,
    first: u32,
    count: u32,
    scissors: *const vk::Rect2D,
) {
    if first == 0 && count > 0 {
        // SAFETY: the game passes `count` rects.
        SCISSOR.set((cb.as_raw(), unsafe { *scissors }));
    }
    let real = real!(REAL_SET_SCISSOR, vk::PFN_vkCmdSetScissor);
    // SAFETY: arguments come straight from the game.
    unsafe { real(cb, first, count, scissors) }
}

/// Everything about the engine's state the fix changes, captured for this command buffer.
struct EngineState {
    pipeline: vk::Pipeline,
    sets: BoundSets,
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
}

fn engine_state(cb: vk::CommandBuffer) -> Option<EngineState> {
    let cb = cb.as_raw();
    let (pipeline_cb, pipeline, video) = PIPELINE.get();
    let (sets_cb, sets) = SETS.get();
    let (viewport_cb, viewport) = VIEWPORT.get();
    let (scissor_cb, scissor) = SCISSOR.get();
    (video && [pipeline_cb, sets_cb, viewport_cb, scissor_cb] == [cb; 4]).then_some(EngineState {
        pipeline,
        sets,
        viewport,
        scissor,
    })
}

/// Puts back what `bars` changed.
fn restore(cb: vk::CommandBuffer, state: &EngineState) {
    let bind_pipeline = real!(REAL_BIND_PIPELINE, vk::PFN_vkCmdBindPipeline);
    let bind_sets = real!(REAL_BIND_SETS, vk::PFN_vkCmdBindDescriptorSets);
    let set_viewport = real!(REAL_SET_VIEWPORT, vk::PFN_vkCmdSetViewport);
    let set_scissor = real!(REAL_SET_SCISSOR, vk::PFN_vkCmdSetScissor);
    let sets = &state.sets;
    // SAFETY: replays the engine's own calls on the same command buffer.
    unsafe {
        bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, state.pipeline);
        bind_sets(
            cb,
            vk::PipelineBindPoint::GRAPHICS,
            sets.layout,
            sets.first,
            sets.count as u32,
            sets.sets.as_ptr(),
            sets.offset_count as u32,
            sets.offsets.as_ptr(),
        );
        set_viewport(cb, 0, 1, &state.viewport);
        set_scissor(cb, 0, 1, &state.scissor);
    }
}

/// Runs `f` with the bars, creating them on first use.
fn with_bars<R>(
    pipeline: vk::Pipeline,
    f: impl FnOnce(&ash::Device, &mut EngineBars) -> R,
) -> Option<R> {
    let (device, memory) = crate::vulkan::device()?;
    let mut guard = bars();
    let bars = guard.get_or_insert_with(|| {
        let (layout, format, code) = shaders(|s| {
            let (layout, format) = s.pipelines.get(&pipeline.as_raw()).copied()?;
            Some((layout, format, s.code.clone()))
        })
        .ok_or(())?;
        // SAFETY: the layout and shader are the engine's video pipeline's own.
        unsafe { EngineBars::new(&device, &memory, format, layout, &code) }.map_err(|e| {
            crate::log(&format!("video bars unavailable: {e:?}"));
        })
    });
    bars.as_mut().ok().map(|bars| f(&device, bars))
}

unsafe extern "system" fn draw(
    cb: vk::CommandBuffer,
    vertices: u32,
    instances: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let real = real!(REAL_DRAW, vk::PFN_vkCmdDraw);
    let target = engine_state(cb)
        .filter(|_| crate::video::engine_open())
        .and_then(|state| Some((pillarbox(&state.viewport)?, state)));
    let Some((narrowed, state)) = target else {
        // SAFETY: arguments come straight from the game.
        return unsafe { real(cb, vertices, instances, first_vertex, first_instance) };
    };
    let set_viewport = real!(REAL_SET_VIEWPORT, vk::PFN_vkCmdSetViewport);
    // SAFETY: the bound pipeline takes a dynamic viewport; `restore` puts the engine's back, as
    // later passes rely on it without setting their own.
    unsafe {
        set_viewport(cb, 0, 1, &narrowed);
        real(cb, vertices, instances, first_vertex, first_instance);
    }
    // SAFETY: still inside the engine's video pass.
    let drew = with_bars(state.pipeline, |device, bars| unsafe {
        bars.record_bars(device, cb, &state.viewport, &narrowed);
    });
    restore(cb, &state);
    if drew.is_some() {
        ARMED.set(cb.as_raw());
    }
    DRAWN.store(true, Ordering::Release);
}

unsafe extern "system" fn end_render_pass(cb: vk::CommandBuffer) {
    let real = real!(REAL_END_RENDER_PASS, vk::PFN_vkCmdEndRenderPass);
    // SAFETY: arguments come straight from the game.
    unsafe { real(cb) };
    if ARMED.get() != cb.as_raw() {
        return;
    }
    ARMED.set(0);
    let Some(state) = engine_state(cb) else {
        return;
    };
    let sets = &state.sets;
    let draw = EngineDraw {
        layout: sets.layout,
        first_set: sets.first,
        sets: &sets.sets[..sets.count],
        dynamic_offsets: &sets.offsets[..sets.offset_count],
    };
    // SAFETY: between the engine's passes, right after the one that drew the video.
    with_bars(state.pipeline, |device, bars| unsafe {
        bars.record_blur(device, cb, &draw);
    });
    restore(cb, &state);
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
