//! Vulkan hooks (through the game's import table) that run the blur fill before present.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;

use crate::fill::{Fill, Target};

static REAL_CREATE_DEVICE: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY_DEVICE: AtomicUsize = AtomicUsize::new(0);
static REAL_GET_DEVICE_QUEUE: AtomicUsize = AtomicUsize::new(0);
static REAL_GET_DEVICE_PROC_ADDR: AtomicUsize = AtomicUsize::new(0);
static REAL_CREATE_SWAPCHAIN: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY_SWAPCHAIN: AtomicUsize = AtomicUsize::new(0);
static REAL_QUEUE_PRESENT: AtomicUsize = AtomicUsize::new(0);

struct Swapchain {
    format: vk::Format,
    color_space: vk::ColorSpaceKHR,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    /// Built on the first video frame; `Err` once creation failed, so it isn't retried.
    fill: Option<Result<Fill, ()>>,
}

struct DeviceState {
    device: ash::Device,
    physical: vk::PhysicalDevice,
    format_properties: vk::PFN_vkGetPhysicalDeviceFormatProperties,
    memory: vk::PhysicalDeviceMemoryProperties,
    queue_families: HashMap<vk::Queue, u32>,
    swapchains: HashMap<vk::SwapchainKHR, Swapchain>,
}

static STATE: Mutex<Option<DeviceState>> = Mutex::new(None);

impl DeviceState {
    fn supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        let mut props = vk::FormatProperties::default();
        // SAFETY: valid physical device and output struct.
        unsafe { (self.format_properties)(self.physical, format, &mut props) };
        props.optimal_tiling_features.contains(features)
    }

    /// The blits and the shader need these on the swapchain format and on RGBA16F.
    fn can_fill(&self, swapchain_format: vk::Format) -> bool {
        use vk::FormatFeatureFlags as F;
        self.supports(swapchain_format, F::BLIT_SRC | F::COLOR_ATTACHMENT)
            && self.supports(
                crate::fill::BLUR_FORMAT,
                F::BLIT_SRC | F::BLIT_DST | F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR,
            )
    }
}

fn state() -> std::sync::MutexGuard<'static, Option<DeviceState>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The game's device and its memory properties, once created.
pub fn device() -> Option<(ash::Device, vk::PhysicalDeviceMemoryProperties)> {
    state().as_ref().map(|st| (st.device.clone(), st.memory))
}

/// Resolves a loader export of vulkan-1.dll (already loaded as a game import).
fn loader_proc(name: &CStr) -> *const c_void {
    let module = unsafe { crate::sys::GetModuleHandleW(crate::sys::wide("vulkan-1.dll").as_ptr()) };
    if module.is_null() {
        return std::ptr::null();
    }
    // SAFETY: module is loaded and name is NUL-terminated.
    unsafe { crate::sys::GetProcAddress(module, name.as_ptr()) as *const c_void }
}

/// # Safety
/// `base` must be the mapped game image.
pub unsafe fn install(base: *mut u8) -> Result<(), String> {
    let hooks: [(&str, usize, &AtomicUsize); 7] = [
        (
            "vkCreateDevice",
            create_device as *const () as usize,
            &REAL_CREATE_DEVICE,
        ),
        (
            "vkDestroyDevice",
            destroy_device as *const () as usize,
            &REAL_DESTROY_DEVICE,
        ),
        (
            "vkGetDeviceQueue",
            get_device_queue as *const () as usize,
            &REAL_GET_DEVICE_QUEUE,
        ),
        (
            "vkGetDeviceProcAddr",
            get_device_proc_addr as *const () as usize,
            &REAL_GET_DEVICE_PROC_ADDR,
        ),
        (
            "vkCreateSwapchainKHR",
            create_swapchain as *const () as usize,
            &REAL_CREATE_SWAPCHAIN,
        ),
        (
            "vkDestroySwapchainKHR",
            destroy_swapchain as *const () as usize,
            &REAL_DESTROY_SWAPCHAIN,
        ),
        (
            "vkQueuePresentKHR",
            queue_present as *const () as usize,
            &REAL_QUEUE_PRESENT,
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

macro_rules! real {
    ($slot:ident, $ty:ty) => {
        // SAFETY: the slot holds the game's original import of this exact function.
        unsafe { std::mem::transmute::<usize, $ty>($slot.load(Ordering::Acquire)) }
    };
}

unsafe extern "system" fn create_device(
    physical: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo,
    allocator: *const vk::AllocationCallbacks,
    out: *mut vk::Device,
) -> vk::Result {
    let real = real!(REAL_CREATE_DEVICE, vk::PFN_vkCreateDevice);
    // SAFETY: arguments come straight from the game.
    let result = unsafe { real(physical, info, allocator, out) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    // SAFETY: `out` was just written by a successful vkCreateDevice.
    let device = unsafe { *out };
    let get_proc = real!(REAL_GET_DEVICE_PROC_ADDR, vk::PFN_vkGetDeviceProcAddr);
    let memory_props: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties> =
        // SAFETY: transmuting a loader export to its documented signature.
        unsafe { std::mem::transmute(loader_proc(c"vkGetPhysicalDeviceMemoryProperties")) };
    let format_properties: Option<vk::PFN_vkGetPhysicalDeviceFormatProperties> =
        // SAFETY: transmuting a loader export to its documented signature.
        unsafe { std::mem::transmute(loader_proc(c"vkGetPhysicalDeviceFormatProperties")) };
    let (Some(memory_props), Some(format_properties)) = (memory_props, format_properties) else {
        crate::log("blur fill disabled: Vulkan loader exports missing");
        return result;
    };
    let mut memory = vk::PhysicalDeviceMemoryProperties::default();
    // SAFETY: valid physical device and output struct.
    let ash_device = unsafe {
        memory_props(physical, &mut memory);
        ash::Device::load_with(
            |name| std::mem::transmute(get_proc(device, name.as_ptr())),
            device,
        )
    };
    *state() = Some(DeviceState {
        device: ash_device,
        physical,
        format_properties,
        memory,
        queue_families: HashMap::new(),
        swapchains: HashMap::new(),
    });
    result
}

unsafe extern "system" fn destroy_device(
    device: vk::Device,
    allocator: *const vk::AllocationCallbacks,
) {
    let mut guard = state();
    if let Some(mut st) = guard.take_if(|st| st.device.handle() == device) {
        // SAFETY: the game is destroying the device, so nothing of ours is in use after this.
        unsafe { crate::movie::destroy(&st.device) };
        for swap in st.swapchains.values_mut() {
            if let Some(Ok(fill)) = swap.fill.as_mut() {
                // SAFETY: the game is destroying the device, so nothing of ours is in use after this.
                unsafe { fill.destroy(&st.device) };
            }
        }
    }
    drop(guard);
    let real = real!(REAL_DESTROY_DEVICE, vk::PFN_vkDestroyDevice);
    // SAFETY: arguments come straight from the game.
    unsafe { real(device, allocator) };
}

unsafe extern "system" fn get_device_queue(
    device: vk::Device,
    family: u32,
    index: u32,
    out: *mut vk::Queue,
) {
    let real = real!(REAL_GET_DEVICE_QUEUE, vk::PFN_vkGetDeviceQueue);
    // SAFETY: arguments come straight from the game.
    unsafe { real(device, family, index, out) };
    if let Some(st) = state().as_mut().filter(|st| st.device.handle() == device) {
        // SAFETY: vkGetDeviceQueue always writes the queue.
        st.queue_families.insert(unsafe { *out }, family);
    }
}

unsafe extern "system" fn get_device_proc_addr(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    let real = real!(REAL_GET_DEVICE_PROC_ADDR, vk::PFN_vkGetDeviceProcAddr);
    // SAFETY: the game passes a NUL-terminated name.
    let hooked: Option<usize> = match unsafe { CStr::from_ptr(name) }.to_bytes() {
        b"vkQueuePresentKHR" => Some(queue_present as *const () as usize),
        b"vkCreateSwapchainKHR" => Some(create_swapchain as *const () as usize),
        b"vkDestroySwapchainKHR" => Some(destroy_swapchain as *const () as usize),
        b"vkGetDeviceQueue" => Some(get_device_queue as *const () as usize),
        b"vkDestroyDevice" => Some(destroy_device as *const () as usize),
        _ => None,
    };
    match hooked {
        // SAFETY: each hook has the signature of the function it replaces.
        Some(hook) => unsafe { std::mem::transmute::<usize, vk::PFN_vkVoidFunction>(hook) },
        // SAFETY: arguments come straight from the game.
        None => unsafe { real(device, name) },
    }
}

unsafe extern "system" fn create_swapchain(
    device: vk::Device,
    info: *const vk::SwapchainCreateInfoKHR,
    allocator: *const vk::AllocationCallbacks,
    out: *mut vk::SwapchainKHR,
) -> vk::Result {
    let real = real!(REAL_CREATE_SWAPCHAIN, vk::PFN_vkCreateSwapchainKHR);
    // SAFETY: the game passes a valid create info.
    let mut patched = unsafe { *info };
    // Blits read the swapchain image; drivers on Windows support this usage for swapchains.
    patched.image_usage |=
        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::COLOR_ATTACHMENT;
    // SAFETY: same create info with extra usage bits.
    let mut result = unsafe { real(device, &patched, allocator, out) };
    let usable = result == vk::Result::SUCCESS;
    if !usable {
        crate::log(&format!(
            "swapchain with TRANSFER_SRC failed ({result:?}), creating it unchanged"
        ));
        // SAFETY: the game's own create info.
        result = unsafe { real(device, info, allocator, out) };
        return result;
    }
    // SAFETY: `out` holds the new swapchain.
    let swapchain = unsafe { *out };
    let get_images: Option<vk::PFN_vkGetSwapchainImagesKHR> =
        // SAFETY: transmuting a loader export to its documented signature.
        unsafe { std::mem::transmute(loader_proc(c"vkGetSwapchainImagesKHR")) };
    let images = get_images.and_then(|get| {
        let mut count = 0;
        // SAFETY: standard two-call enumeration.
        unsafe {
            if get(device, swapchain, &mut count, std::ptr::null_mut()) != vk::Result::SUCCESS {
                return None;
            }
            let mut images = vec![vk::Image::null(); count as usize];
            (get(device, swapchain, &mut count, images.as_mut_ptr()) == vk::Result::SUCCESS)
                .then_some(images)
        }
    });
    crate::log(&format!(
        "swapchain {}x{} format {} color space {}, {} images",
        patched.image_extent.width,
        patched.image_extent.height,
        patched.image_format.as_raw(),
        patched.image_color_space.as_raw(),
        images.as_ref().map_or(0, Vec::len)
    ));
    if let (Some(images), Some(st)) = (
        images,
        state().as_mut().filter(|st| st.device.handle() == device),
    ) {
        st.swapchains.insert(
            swapchain,
            Swapchain {
                format: patched.image_format,
                color_space: patched.image_color_space,
                extent: patched.image_extent,
                images,
                fill: None,
            },
        );
    }
    result
}

unsafe extern "system" fn destroy_swapchain(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    allocator: *const vk::AllocationCallbacks,
) {
    if let Some(st) = state().as_mut().filter(|st| st.device.handle() == device)
        && let Some(mut swap) = st.swapchains.remove(&swapchain)
        && let Some(Ok(fill)) = swap.fill.as_mut()
    {
        // SAFETY: `destroy` waits for our own submissions first.
        unsafe { fill.destroy(&st.device) };
    }
    let real = real!(REAL_DESTROY_SWAPCHAIN, vk::PFN_vkDestroySwapchainKHR);
    // SAFETY: arguments come straight from the game.
    unsafe { real(device, swapchain, allocator) };
}

/// Runs the fill for a single-swapchain present; returns the semaphore to wait on instead.
fn fill_before_present(queue: vk::Queue, info: &vk::PresentInfoKHR) -> Option<vk::Semaphore> {
    if info.swapchain_count != 1 {
        return None;
    }
    let mut guard = state();
    let st = guard.as_mut()?;
    let family = *st.queue_families.get(&queue)?;
    // SAFETY: the present info arrays hold `swapchain_count` / `wait_semaphore_count` items.
    let (swapchain, index, wait) = unsafe {
        (
            *info.p_swapchains,
            *info.p_image_indices,
            std::slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize),
        )
    };
    let can_fill = st
        .swapchains
        .get(&swapchain)
        .is_some_and(|swap| st.can_fill(swap.format));
    let swap = st.swapchains.get_mut(&swapchain)?;
    if !can_fill {
        if swap.fill.is_none() {
            crate::log("blur fill unavailable: swapchain format can't be blitted");
            swap.fill = Some(Err(()));
        }
        return None;
    }
    let fill = swap.fill.get_or_insert_with(|| {
        let target = Target {
            format: swap.format,
            color_space: swap.color_space,
            extent: swap.extent,
            images: &swap.images,
            queue_family: family,
            memory: &st.memory,
        };
        // SAFETY: the device owns these swapchain images.
        unsafe { Fill::new(&st.device, &target) }
            .map_err(|e| crate::log(&format!("blur fill unavailable: {e:?}")))
    });
    let fill = fill.as_ref().ok()?;
    // SAFETY: the queue belongs to `family` and the image is the one being presented.
    match unsafe { fill.submit(&st.device, queue, index, wait) } {
        Ok(done) => Some(done),
        Err(e) => {
            crate::log(&format!("blur fill submit failed: {e:?}"));
            None
        }
    }
}

unsafe extern "system" fn queue_present(
    queue: vk::Queue,
    info: *const vk::PresentInfoKHR,
) -> vk::Result {
    let real = real!(REAL_QUEUE_PRESENT, vk::PFN_vkQueuePresentKHR);
    // SAFETY: the game passes a valid present info.
    let info_ref = unsafe { &*info };
    crate::movie::on_present();
    let replaced = crate::video::ui_playing()
        .then(|| fill_before_present(queue, info_ref))
        .flatten();
    match replaced {
        Some(done) => {
            let mut patched = *info_ref;
            patched.wait_semaphore_count = 1;
            patched.p_wait_semaphores = &done;
            // SAFETY: same present, now waiting on our fill instead of the game's semaphores.
            unsafe { real(queue, &patched) }
        }
        // SAFETY: arguments come straight from the game.
        None => unsafe { real(queue, info) },
    }
}
