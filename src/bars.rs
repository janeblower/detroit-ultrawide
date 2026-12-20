//! Blurred bars beside an engine video, recorded into the engine's own command buffer.
//!
//! Right after the narrowed video draw, still in the engine's pass, the bars are painted from a
//! blurred copy of the video. That copy is refreshed once the pass ends, from the video texture the
//! engine just sampled, and is shown from the next frame on. Living in the engine's command buffer
//! keeps it within the lifetime the engine guarantees for the video texture, and the UI is drawn on
//! top later, so pause menus and subtitles stay untouched.
//!
//! The engine writes the video's sRGB-encoded values into its composition target unchanged and
//! converts the whole target for SDR or HDR10 at the end, so the bars use the same encoding.

use ash::vk;

use crate::fill::{BLUR_FORMAT, BLUR_LOD, BLUR_MIPS, DIM, Params};
use crate::fill::{color_range, corner, layers, memory_type, origin, pipeline, spirv, uv_scale};

/// Half of a 1920x1080 video, so the first downsample is an exact 2x2 box.
const BLUR_EXTENT: vk::Extent2D = vk::Extent2D {
    width: 960,
    height: 540,
};
/// `mode` of shaders/fill.wgsl for sRGB-encoded values.
const SRGB_ENCODED: u32 = 1;

/// What the engine had bound for its video draw.
pub struct EngineDraw<'a> {
    pub layout: vk::PipelineLayout,
    pub first_set: u32,
    pub sets: &'a [vk::DescriptorSet],
    pub dynamic_offsets: &'a [u32],
}

pub struct EngineBars {
    blur: vk::Image,
    blur_memory: vk::DeviceMemory,
    blur_view: vk::ImageView,
    blur_target_view: vk::ImageView,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    bars_layout: vk::PipelineLayout,
    bars_pass: vk::RenderPass,
    bars_pipeline: vk::Pipeline,
    down_pass: vk::RenderPass,
    down_framebuffer: vk::Framebuffer,
    down_pipeline: vk::Pipeline,
    /// The blur holds a frame of the video currently on screen.
    ready: bool,
}

fn color_pass(
    format: vk::Format,
    load: vk::AttachmentLoadOp,
    initial: vk::ImageLayout,
    final_layout: vk::ImageLayout,
) -> [vk::AttachmentDescription; 1] {
    [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(load)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(initial)
        .final_layout(final_layout)]
}

unsafe fn create_pass(
    device: &ash::Device,
    attachment: &[vk::AttachmentDescription; 1],
) -> Result<vk::RenderPass, vk::Result> {
    let color_ref = [vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    }];
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)];
    // SAFETY: plain object creation on a live device.
    unsafe {
        device.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(attachment)
                .subpasses(&subpass),
            None,
        )
    }
}

fn barrier(
    image: vk::Image,
    mip: u32,
    count: u32,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .image(image)
        .subresource_range(color_range(mip, count))
        .old_layout(old)
        .new_layout(new)
        .src_access_mask(src)
        .dst_access_mask(dst)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
}

fn viewport(x: f32, width: f32, height: f32) -> vk::Viewport {
    vk::Viewport {
        x,
        y: 0.0,
        width,
        height,
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

fn rect(x: f32, width: f32, height: f32) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x: x as i32, y: 0 },
        extent: vk::Extent2D {
            width: width as u32,
            height: height as u32,
        },
    }
}

/// Left and right bars of `full` around `narrowed`, as rects.
pub fn bar_rects(full: &vk::Viewport, narrowed: &vk::Viewport) -> [vk::Rect2D; 2] {
    let right = narrowed.x + narrowed.width;
    [
        rect(full.x, narrowed.x - full.x, full.height),
        rect(right, full.x + full.width - right, full.height),
    ]
}

impl EngineBars {
    /// # Safety
    /// `device` must be live; `layout` and `video_fs` are the engine's video pipeline layout and
    /// fragment shader, and `target` the format of the pass the video is drawn in.
    pub unsafe fn new(
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        target: vk::Format,
        layout: vk::PipelineLayout,
        video_fs: &[u32],
    ) -> Result<Self, vk::Result> {
        let mut bars = EngineBars {
            blur: vk::Image::null(),
            blur_memory: vk::DeviceMemory::null(),
            blur_view: vk::ImageView::null(),
            blur_target_view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor_set: vk::DescriptorSet::null(),
            bars_layout: vk::PipelineLayout::null(),
            bars_pass: vk::RenderPass::null(),
            bars_pipeline: vk::Pipeline::null(),
            down_pass: vk::RenderPass::null(),
            down_framebuffer: vk::Framebuffer::null(),
            down_pipeline: vk::Pipeline::null(),
            ready: false,
        };
        // SAFETY: every handle is created on `device` and owned by `bars`.
        match unsafe { bars.create(device, memory, target, layout, video_fs) } {
            Ok(()) => Ok(bars),
            Err(e) => {
                // SAFETY: nothing has been recorded yet.
                unsafe { bars.destroy(device) };
                Err(e)
            }
        }
    }

    unsafe fn create(
        &mut self,
        device: &ash::Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        target: vk::Format,
        layout: vk::PipelineLayout,
        video_fs: &[u32],
    ) -> Result<(), vk::Result> {
        // SAFETY: plain object creation on a live device; see `new`.
        unsafe {
            self.blur = device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(BLUR_FORMAT)
                    .extent(vk::Extent3D {
                        width: BLUR_EXTENT.width,
                        height: BLUR_EXTENT.height,
                        depth: 1,
                    })
                    .mip_levels(BLUR_MIPS)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::SAMPLED,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let requirements = device.get_image_memory_requirements(self.blur);
            let type_index = memory_type(
                memory,
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            self.blur_memory = device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(type_index),
                None,
            )?;
            device.bind_image_memory(self.blur, self.blur_memory, 0)?;
            let view = |mips| {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(self.blur)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(BLUR_FORMAT)
                        .subresource_range(color_range(0, mips)),
                    None,
                )
            };
            self.blur_view = view(BLUR_MIPS)?;
            self.blur_target_view = view(1)?;
            self.sampler = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::MIRRORED_REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::MIRRORED_REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(BLUR_MIPS as f32),
                None,
            )?;

            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            self.set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: 1,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: 1,
                },
            ];
            self.descriptor_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?;
            self.descriptor_set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(std::slice::from_ref(&self.set_layout)),
            )?[0];
            let image_info = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: self.blur_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let sampler_info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            }];
            device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.descriptor_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.descriptor_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&sampler_info),
                ],
                &[],
            );
            let push = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                offset: 0,
                size: size_of::<Params>() as u32,
            }];
            self.bars_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&self.set_layout))
                    .push_constant_ranges(&push),
                None,
            )?;

            // Only has to be compatible with the engine's pass: same format, one sample.
            self.bars_pass = create_pass(
                device,
                &color_pass(
                    target,
                    vk::AttachmentLoadOp::LOAD,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                ),
            )?;
            self.bars_pipeline = pipeline(
                device,
                spirv::FILL_FS,
                c"fs",
                self.bars_layout,
                self.bars_pass,
            )?;

            self.down_pass = create_pass(
                device,
                &color_pass(
                    BLUR_FORMAT,
                    vk::AttachmentLoadOp::DONT_CARE,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ),
            )?;
            self.down_framebuffer = device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.down_pass)
                    .attachments(std::slice::from_ref(&self.blur_target_view))
                    .width(BLUR_EXTENT.width)
                    .height(BLUR_EXTENT.height)
                    .layers(1),
                None,
            )?;
            // The engine's own shader and layout, so its descriptor sets bind as they are.
            self.down_pipeline = pipeline(device, video_fs, c"main", layout, self.down_pass)?;
        }
        Ok(())
    }

    fn params(full: &vk::Viewport) -> Params {
        let lod = BLUR_LOD as u32;
        Params {
            uv_scale: uv_scale(full.width as u32, full.height as u32),
            texel: [
                1.0 / (BLUR_EXTENT.width >> lod).max(1) as f32,
                1.0 / (BLUR_EXTENT.height >> lod).max(1) as f32,
            ],
            lod: BLUR_LOD,
            dim: DIM,
            mode: SRGB_ENCODED,
            pad: 0,
        }
    }

    /// Paints the bars of `full` around `narrowed`, inside the engine's pass. Leaves our pipeline,
    /// descriptor set and scissor bound; the caller restores the engine's state.
    ///
    /// # Safety
    /// `cb` is recording the engine's video pass.
    pub unsafe fn record_bars(
        &self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
        full: &vk::Viewport,
        narrowed: &vk::Viewport,
    ) {
        let rects = bar_rects(full, narrowed);
        // SAFETY: see above; all handles belong to this object.
        unsafe {
            if !self.ready {
                let clear = vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: 0,
                    clear_value: vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 1.0],
                        },
                    },
                };
                let rects = rects.map(|rect| vk::ClearRect {
                    rect,
                    base_array_layer: 0,
                    layer_count: 1,
                });
                device.cmd_clear_attachments(cb, &[clear], &rects);
                return;
            }
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.bars_pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                self.bars_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            let params = Self::params(full);
            device.cmd_push_constants(
                cb,
                self.bars_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                std::slice::from_raw_parts((&raw const params).cast::<u8>(), size_of::<Params>()),
            );
            device.cmd_set_viewport(cb, 0, &[*full]);
            for rect in rects {
                device.cmd_set_scissor(cb, 0, &[rect]);
                device.cmd_draw(cb, 3, 1, 0, 0);
            }
        }
    }

    /// Refreshes the blur from the video the engine just drew, between the engine's passes.
    /// Leaves viewport, scissor and pipeline changed; the caller restores the engine's state.
    ///
    /// # Safety
    /// `cb` is recording the engine's command buffer outside a render pass, right after the pass
    /// that drew the video with `draw` bound.
    pub unsafe fn record_blur(
        &mut self,
        device: &ash::Device,
        cb: vk::CommandBuffer,
        draw: &EngineDraw,
    ) {
        let size = |mip: u32| {
            corner(
                (BLUR_EXTENT.width >> mip).max(1),
                (BLUR_EXTENT.height >> mip).max(1),
            )
        };
        use vk::AccessFlags as A;
        use vk::ImageLayout as L;
        use vk::PipelineStageFlags as S;
        // SAFETY: see above; all handles belong to this object or come from the engine's draw.
        unsafe {
            // Last frame's bars read the blur; mip 0 is rendered, the rest blitted.
            device.cmd_pipeline_barrier(
                cb,
                S::FRAGMENT_SHADER,
                S::COLOR_ATTACHMENT_OUTPUT | S::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        self.blur,
                        0,
                        1,
                        L::UNDEFINED,
                        L::COLOR_ATTACHMENT_OPTIMAL,
                        A::empty(),
                        A::COLOR_ATTACHMENT_WRITE,
                    ),
                    barrier(
                        self.blur,
                        1,
                        BLUR_MIPS - 1,
                        L::UNDEFINED,
                        L::TRANSFER_DST_OPTIMAL,
                        A::empty(),
                        A::TRANSFER_WRITE,
                    ),
                ],
            );
            device.cmd_begin_render_pass(
                cb,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.down_pass)
                    .framebuffer(self.down_framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: BLUR_EXTENT,
                    }),
                vk::SubpassContents::INLINE,
            );
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.down_pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                draw.layout,
                draw.first_set,
                draw.sets,
                draw.dynamic_offsets,
            );
            let (w, h) = (BLUR_EXTENT.width as f32, BLUR_EXTENT.height as f32);
            device.cmd_set_viewport(cb, 0, &[viewport(0.0, w, h)]);
            device.cmd_set_scissor(cb, 0, &[rect(0.0, w, h)]);
            device.cmd_draw(cb, 3, 1, 0, 0);
            device.cmd_end_render_pass(cb);

            device.cmd_pipeline_barrier(
                cb,
                S::COLOR_ATTACHMENT_OUTPUT,
                S::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    self.blur,
                    0,
                    1,
                    L::TRANSFER_SRC_OPTIMAL,
                    L::TRANSFER_SRC_OPTIMAL,
                    A::COLOR_ATTACHMENT_WRITE,
                    A::TRANSFER_READ,
                )],
            );
            for mip in 1..BLUR_MIPS {
                if mip > 1 {
                    device.cmd_pipeline_barrier(
                        cb,
                        S::TRANSFER,
                        S::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier(
                            self.blur,
                            mip - 1,
                            1,
                            L::TRANSFER_DST_OPTIMAL,
                            L::TRANSFER_SRC_OPTIMAL,
                            A::TRANSFER_WRITE,
                            A::TRANSFER_READ,
                        )],
                    );
                }
                let step = vk::ImageBlit {
                    src_subresource: layers(mip - 1),
                    src_offsets: [origin(), size(mip - 1)],
                    dst_subresource: layers(mip),
                    dst_offsets: [origin(), size(mip)],
                };
                device.cmd_blit_image(
                    cb,
                    self.blur,
                    L::TRANSFER_SRC_OPTIMAL,
                    self.blur,
                    L::TRANSFER_DST_OPTIMAL,
                    &[step],
                    vk::Filter::LINEAR,
                );
            }
            device.cmd_pipeline_barrier(
                cb,
                S::TRANSFER,
                S::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        self.blur,
                        0,
                        BLUR_MIPS - 1,
                        L::TRANSFER_SRC_OPTIMAL,
                        L::SHADER_READ_ONLY_OPTIMAL,
                        A::TRANSFER_READ,
                        A::SHADER_READ,
                    ),
                    barrier(
                        self.blur,
                        BLUR_MIPS - 1,
                        1,
                        L::TRANSFER_DST_OPTIMAL,
                        L::SHADER_READ_ONLY_OPTIMAL,
                        A::TRANSFER_WRITE,
                        A::SHADER_READ,
                    ),
                ],
            );
        }
        self.ready = true;
    }

    /// Called when a frame went by without the video: the blur is stale from now on.
    pub fn video_gone(&mut self) {
        self.ready = false;
    }

    /// # Safety
    /// No command buffer that uses this object may still be pending.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: null handles are ignored by Vulkan destroy calls.
        unsafe {
            device.destroy_pipeline(self.down_pipeline, None);
            device.destroy_framebuffer(self.down_framebuffer, None);
            device.destroy_render_pass(self.down_pass, None);
            device.destroy_pipeline(self.bars_pipeline, None);
            device.destroy_render_pass(self.bars_pass, None);
            device.destroy_pipeline_layout(self.bars_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.blur_target_view, None);
            device.destroy_image_view(self.blur_view, None);
            device.destroy_image(self.blur, None);
            device.free_memory(self.blur_memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_surround_the_narrowed_video() {
        let full = viewport(0.0, 3440.0, 1440.0);
        let narrowed = viewport(440.0, 2560.0, 1440.0);
        let [left, right] = bar_rects(&full, &narrowed);
        assert_eq!((left.offset.x, left.extent.width), (0, 440));
        assert_eq!((right.offset.x, right.extent.width), (3000, 440));
        assert_eq!(right.extent.height, 1440);
    }
}
