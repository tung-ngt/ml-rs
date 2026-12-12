use crate::backend::device::Device;

#[derive(Copy, Clone, Default)]
pub struct CPUDevice {}
impl Device for CPUDevice {}
