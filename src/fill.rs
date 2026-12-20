//! Blur fill: squeezes a stretched video frame back to 16:9 in the middle of the screen and paints
//! a blurred, dimmed copy of it over the side bars.

use ash::vk;

use crate::hud::VANILLA_ASPECT;

mod spirv {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

pub const BLUR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// The first blur level is half the video area; each further mip halves it again, so every
/// blit is a clean 2x box filter.
const BLUR_DOWNSCALE: u32 = 2;
const BLUR_MIPS: u32 = 6;
/// Mip sampled by the shader (160x90 at 1440p) with B-spline filtering and a 7x7 gaussian.
const BLUR_LOD: f32 = 3.0;
const DIM: f32 = 0.45;
/// Extra zoom so the blurred edges of the frame stay off screen.
const ZOOM: f32 = 1.08;

/// Where the game puts a 16:9 picture on this swapchain: the same truncation as 0x140bc475f.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bars {
    pub bar: u32,
    pub content: u32,
}

pub fn bars(width: u32, height: u32) -> Option<Bars> {
    let content = (VANILLA_ASPECT * height as f32) as u32;
    (content + 2 <= width).then(|| Bars {
        bar: (width - content) / 2,
        content,
    })
}

/// How the swapchain stores colour; matches `mode` in shaders/fill.wgsl.
pub fn transfer_mode(format: vk::Format, color_space: vk::ColorSpaceKHR) -> u32 {
    let srgb_format = matches!(
        format,
        vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB | vk::Format::A8B8G8R8_SRGB_PACK32
    );
    match color_space {
        vk::ColorSpaceKHR::HDR10_ST2084_EXT => 2,
        vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT => 0,
        _ if srgb_format => 0,
        _ => 1,
    }
}

/// Texture scale for a "cover" fit of the 16:9 frame over the whole screen.
pub fn uv_scale(width: u32, height: u32) -> [f32; 2] {
    let screen_aspect = width as f32 / height as f32;
    [1.0 / ZOOM, VANILLA_ASPECT / screen_aspect / ZOOM]
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    uv_scale: [f32; 2],
    texel: [f32; 2],
    lod: f32,
    dim: f32,
    mode: u32,
    pad: u32,
}

struct Frame {
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    done: vk::Semaphore,
}

pub struct Fill {
    images: Vec<vk::Image>,
    frames: Vec<Frame>,
    extent: vk::Extent2D,
    bars: Bars,
    params: Params,
    blur_extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    /// The frame at 16:9, full height, in the swapchain format.
    squeezed: vk::Image,
    squeezed_memory: vk::DeviceMemory,
    blur: vk::Image,
    blur_memory: vk::DeviceMemory,
    blur_view: vk::ImageView,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    command_pool: vk::CommandPool,
}

pub struct Target<'a> {
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub extent: vk::Extent2D,
    pub images: &'a [vk::Image],
    pub queue_family: u32,
    pub memory: &'a vk::PhysicalDeviceMemoryProperties,
}

fn memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        bits & (1 << i) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(flags)
    })
}

/// # Safety
/// `device` must be live; on success the caller owns both handles.
unsafe fn create_image(
    device: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    info: &vk::ImageCreateInfo,
) -> Result<(vk::Image, vk::DeviceMemory), vk::Result> {
    // SAFETY: plain object creation on a live device; failures destroy what was made.
    unsafe {
        let image = device.create_image(info, None)?;
        let requirements = device.get_image_memory_requirements(image);
        let memory = memory_type(
            props,
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
        .and_then(|type_index| {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(type_index),
                None,
            )
        });
        let memory = match memory {
            Ok(m) => m,
            Err(e) => {
                device.destroy_image(image, None);
                return Err(e);
            }
        };
        if let Err(e) = device.bind_image_memory(image, memory, 0) {
            device.destroy_image(image, None);
            device.free_memory(memory, None);
            return Err(e);
        }
        Ok((image, memory))
    }
}

fn color_range(mip: u32, count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: mip,
        level_count: count,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn layers(mip: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: mip,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn corner(x: u32, y: u32) -> vk::Offset3D {
    vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z: 1,
    }
}

fn origin() -> vk::Offset3D {
    vk::Offset3D { x: 0, y: 0, z: 0 }
}

impl Fill {
    /// # Safety
    /// `device` must be the live device that owns the swapchain images.
    pub unsafe fn new(device: &ash::Device, target: &Target) -> Result<Self, vk::Result> {
        let bars = bars(target.extent.width, target.extent.height)
            .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
        let blur_extent = vk::Extent2D {
            width: (bars.content / BLUR_DOWNSCALE).max(1 << BLUR_MIPS),
            height: (target.extent.height / BLUR_DOWNSCALE).max(1 << BLUR_MIPS),
        };
        let lod_width = (blur_extent.width >> BLUR_LOD as u32).max(1) as f32;
        let lod_height = (blur_extent.height >> BLUR_LOD as u32).max(1) as f32;
        let params = Params {
            uv_scale: uv_scale(target.extent.width, target.extent.height),
            texel: [1.0 / lod_width, 1.0 / lod_height],
            lod: BLUR_LOD,
            dim: DIM,
            mode: transfer_mode(target.format, target.color_space),
            pad: 0,
        };
        // Handles are created into `fill` one by one so a failure part-way can still be destroyed.
        let mut fill = Fill {
            images: target.images.to_vec(),
            frames: Vec::new(),
            extent: target.extent,
            bars,
            params,
            blur_extent,
            render_pass: vk::RenderPass::null(),
            squeezed: vk::Image::null(),
            squeezed_memory: vk::DeviceMemory::null(),
            blur: vk::Image::null(),
            blur_memory: vk::DeviceMemory::null(),
            blur_view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor_set: vk::DescriptorSet::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            command_pool: vk::CommandPool::null(),
        };
        // SAFETY: every handle below is created on `device` and owned by `fill`.
        match unsafe { fill.create(device, target) } {
            Ok(()) => Ok(fill),
            Err(e) => {
                // SAFETY: nothing has been submitted yet.
                unsafe { fill.destroy(device) };
                Err(e)
            }
        }
    }

    unsafe fn create(&mut self, device: &ash::Device, target: &Target) -> Result<(), vk::Result> {
        // SAFETY: plain object creation on a live device; see `new`.
        unsafe {
            let attachment = [vk::AttachmentDescription::default()
                .format(target.format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];
            let color_ref = [vk::AttachmentReference {
                attachment: 0,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            }];
            let subpass = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color_ref)];
            self.render_pass = device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachment)
                    .subpasses(&subpass),
                None,
            )?;

            let blur_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(BLUR_FORMAT)
                .extent(vk::Extent3D {
                    width: self.blur_extent.width,
                    height: self.blur_extent.height,
                    depth: 1,
                })
                .mip_levels(BLUR_MIPS)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(
                    vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED,
                )
                .initial_layout(vk::ImageLayout::UNDEFINED);
            (self.blur, self.blur_memory) = create_image(device, target.memory, &blur_info)?;
            let squeezed_info = blur_info
                .format(target.format)
                .extent(vk::Extent3D {
                    width: self.bars.content,
                    height: self.extent.height,
                    depth: 1,
                })
                .mip_levels(1)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
            (self.squeezed, self.squeezed_memory) =
                create_image(device, target.memory, &squeezed_info)?;
            self.blur_view = device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(self.blur)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(BLUR_FORMAT)
                    .subresource_range(color_range(0, BLUR_MIPS)),
                None,
            )?;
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
            let set = device.allocate_descriptor_sets(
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
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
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
            self.pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&self.set_layout))
                    .push_constant_ranges(&push),
                None,
            )?;
            self.pipeline = self.create_pipeline(device)?;
            self.descriptor_set = set;

            self.command_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(target.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            for &image in target.images {
                let view = device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(target.format)
                        .subresource_range(color_range(0, 1)),
                    None,
                )?;
                let framebuffer = device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.render_pass)
                        .attachments(std::slice::from_ref(&view))
                        .width(self.extent.width)
                        .height(self.extent.height)
                        .layers(1),
                    None,
                );
                let framebuffer = match framebuffer {
                    Ok(f) => f,
                    Err(e) => {
                        device.destroy_image_view(view, None);
                        return Err(e);
                    }
                };
                let command = device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[0];
                let fence = device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )?;
                let done = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                self.frames.push(Frame {
                    view,
                    framebuffer,
                    command,
                    fence,
                    done,
                });
            }
        }
        Ok(())
    }

    unsafe fn create_pipeline(&self, device: &ash::Device) -> Result<vk::Pipeline, vk::Result> {
        // SAFETY: shader modules are destroyed once the pipeline is built.
        unsafe {
            let vs = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(spirv::FILL_VS),
                None,
            )?;
            let fs = match device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(spirv::FILL_FS),
                None,
            ) {
                Ok(fs) => fs,
                Err(e) => {
                    device.destroy_shader_module(vs, None);
                    return Err(e);
                }
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs)
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fs)
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.pipeline_layout)
                .render_pass(self.render_pass)
                .subpass(0);
            let result = device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            device.destroy_shader_module(vs, None);
            device.destroy_shader_module(fs, None);
            result.map(|p| p[0]).map_err(|(_, e)| e)
        }
    }

    /// Records and submits the fill for `image_index`, waiting on `wait`. A `stretched` frame is
    /// squeezed to 16:9; otherwise the game already pillarboxed it.
    /// Returns the semaphore the present must wait on instead.
    ///
    /// # Safety
    /// `queue` must belong to the family this fill was created for, and the image must be the
    /// one about to be presented.
    pub unsafe fn submit(
        &self,
        device: &ash::Device,
        queue: vk::Queue,
        image_index: u32,
        wait: &[vk::Semaphore],
        stretched: bool,
    ) -> Result<vk::Semaphore, vk::Result> {
        let frame = self
            .frames
            .get(image_index as usize)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        let image = self.images[image_index as usize];
        // SAFETY: the fence guards reuse of this frame's command buffer.
        unsafe {
            device.wait_for_fences(&[frame.fence], true, u64::MAX)?;
            device.reset_fences(&[frame.fence])?;
            device.reset_command_buffer(frame.command, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                frame.command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.record(device, frame, image, stretched);
            device.end_command_buffer(frame.command)?;
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait.len()];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(wait)
                .wait_dst_stage_mask(&stages)
                .command_buffers(std::slice::from_ref(&frame.command))
                .signal_semaphores(std::slice::from_ref(&frame.done));
            device.queue_submit(queue, &[submit], frame.fence)?;
        }
        Ok(frame.done)
    }

    unsafe fn record(
        &self,
        device: &ash::Device,
        frame: &Frame,
        image: vk::Image,
        stretched: bool,
    ) {
        let cb = frame.command;
        let (width, height) = (self.extent.width, self.extent.height);
        let barrier = |image, mip, count, old, new, src_access, dst_access| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(color_range(mip, count))
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        };
        // SAFETY: recording into a command buffer that is not in flight (fence waited).
        unsafe {
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        image,
                        0,
                        1,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::MEMORY_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    ),
                    barrier(
                        self.squeezed,
                        0,
                        1,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                    barrier(
                        self.blur,
                        0,
                        BLUR_MIPS,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                ],
            );
            let squeeze = vk::ImageBlit {
                src_subresource: layers(0),
                src_offsets: if stretched {
                    [origin(), corner(width, height)]
                } else {
                    [
                        vk::Offset3D {
                            x: self.bars.bar as i32,
                            y: 0,
                            z: 0,
                        },
                        corner(self.bars.bar + self.bars.content, height),
                    ]
                },
                dst_subresource: layers(0),
                dst_offsets: [origin(), corner(self.bars.content, height)],
            };
            device.cmd_blit_image(
                cb,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.squeezed,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[squeeze],
                vk::Filter::LINEAR,
            );
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        self.squeezed,
                        0,
                        1,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    ),
                    barrier(
                        image,
                        0,
                        1,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                ],
            );
            device.cmd_copy_image(
                cb,
                self.squeezed,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::ImageCopy {
                    src_subresource: layers(0),
                    src_offset: origin(),
                    dst_subresource: layers(0),
                    dst_offset: vk::Offset3D {
                        x: self.bars.bar as i32,
                        y: 0,
                        z: 0,
                    },
                    extent: vk::Extent3D {
                        width: self.bars.content,
                        height,
                        depth: 1,
                    },
                }],
            );
            let video = vk::ImageBlit {
                src_subresource: layers(0),
                src_offsets: [origin(), corner(self.bars.content, height)],
                dst_subresource: layers(0),
                dst_offsets: [
                    origin(),
                    corner(self.blur_extent.width, self.blur_extent.height),
                ],
            };
            device.cmd_blit_image(
                cb,
                self.squeezed,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.blur,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[video],
                vk::Filter::LINEAR,
            );

            for mip in 1..BLUR_MIPS {
                device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        self.blur,
                        mip - 1,
                        1,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    )],
                );
                let size = |mip: u32| {
                    corner(
                        (self.blur_extent.width >> mip).max(1),
                        (self.blur_extent.height >> mip).max(1),
                    )
                };
                let step = vk::ImageBlit {
                    src_subresource: layers(mip - 1),
                    src_offsets: [origin(), size(mip - 1)],
                    dst_subresource: layers(mip),
                    dst_offsets: [origin(), size(mip)],
                };
                device.cmd_blit_image(
                    cb,
                    self.blur,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.blur,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[step],
                    vk::Filter::LINEAR,
                );
            }

            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[
                    barrier(
                        self.blur,
                        0,
                        BLUR_MIPS - 1,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    barrier(
                        self.blur,
                        BLUR_MIPS - 1,
                        1,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    barrier(
                        image,
                        0,
                        1,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    ),
                ],
            );

            device.cmd_begin_render_pass(
                cb,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(frame.framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: self.extent,
                    }),
                vk::SubpassContents::INLINE,
            );
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            let params = std::slice::from_raw_parts(
                (&raw const self.params).cast::<u8>(),
                size_of::<Params>(),
            );
            device.cmd_push_constants(
                cb,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                params,
            );
            device.cmd_set_viewport(
                cb,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            let right = self.bars.bar + self.bars.content;
            for (x, w) in [(0, self.bars.bar), (right, width - right)] {
                device.cmd_set_scissor(
                    cb,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: x as i32, y: 0 },
                        extent: vk::Extent2D { width: w, height },
                    }],
                );
                device.cmd_draw(cb, 3, 1, 0, 0);
            }
            device.cmd_end_render_pass(cb);
        }
    }

    /// # Safety
    /// No submission of this fill may still be pending.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: null handles are ignored by Vulkan destroy calls.
        unsafe {
            let fences: Vec<_> = self.frames.iter().map(|f| f.fence).collect();
            if !fences.is_empty() {
                let _ = device.wait_for_fences(&fences, true, u64::MAX);
            }
            for frame in self.frames.drain(..) {
                device.destroy_semaphore(frame.done, None);
                device.destroy_fence(frame.fence, None);
                device.destroy_framebuffer(frame.framebuffer, None);
                device.destroy_image_view(frame.view, None);
            }
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.blur_view, None);
            device.destroy_image(self.blur, None);
            device.free_memory(self.blur_memory, None);
            device.destroy_image(self.squeezed, None);
            device.free_memory(self.squeezed_memory, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_match_game_pillarbox() {
        assert_eq!(
            bars(3440, 1440),
            Some(Bars {
                bar: 440,
                content: 2560
            })
        );
        assert_eq!(
            bars(2560, 1080),
            Some(Bars {
                bar: 320,
                content: 1920
            })
        );
        assert_eq!(bars(1920, 1080), None);
    }

    #[test]
    fn picks_transfer_function() {
        use vk::{ColorSpaceKHR as C, Format as F};
        assert_eq!(transfer_mode(F::B8G8R8A8_SRGB, C::SRGB_NONLINEAR), 0);
        assert_eq!(transfer_mode(F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR), 1);
        assert_eq!(
            transfer_mode(F::A2B10G10R10_UNORM_PACK32, C::SRGB_NONLINEAR),
            1
        );
        assert_eq!(
            transfer_mode(F::A2B10G10R10_UNORM_PACK32, C::HDR10_ST2084_EXT),
            2
        );
        assert_eq!(
            transfer_mode(F::R16G16B16A16_SFLOAT, C::EXTENDED_SRGB_LINEAR_EXT),
            0
        );
    }

    #[test]
    fn cover_fit_shows_middle_band_of_video() {
        let [sx, sy] = uv_scale(3440, 1440);
        assert!((sx - 1.0 / ZOOM).abs() < 1e-6);
        assert!(sy < sx && sy > 0.6 / ZOOM);
    }
}
