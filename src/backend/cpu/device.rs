use crate::backend::device::Device;

#[derive(Copy, Clone, Default)]
pub struct ROCmDevice {}

impl Device for ROCmDevice {}
