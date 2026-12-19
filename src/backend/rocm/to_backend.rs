use crate::{
    backend::{
        cpu::{device::ROCmDevice, CPU},
        rocm::{storage::ROCmStorage, ROCm},
        to_backend::ToBackEnd,
    },
    tensor::temp::{datatype::DataType, Tensor},
};

impl ToBackEnd<ROCm> for CPU {
    fn to<const D: usize, T: DataType>(
        tensor: &Tensor<D, T, Self>,
        target_device: &ROCmDevice,
    ) -> Tensor<D, T, ROCm> {
        Tensor {
            storage: ROCmStorage { data: Vec::new() },
            device: *target_device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }
}
