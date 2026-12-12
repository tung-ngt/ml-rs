use crate::{
    backend::{
        cpu::{device::ROCmDevice, CPU},
        rocm::tensor::ROCmTensor,
        to_backend::ToBackEnd,
        Backend,
    },
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType},
        Tensor,
    },
};

pub mod device;
pub mod tensor;

pub struct ROCm {}
impl Backend for ROCm {
    type DeviceTensor<T>
        = ROCmTensor<T>
    where
        T: DataType;

    type Device = ROCmDevice;

    fn add<const D: usize, T: DataType>(
        _a_tensor: &Tensor<D, T, Self>,
        _b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self> {
        unimplemented!()
    }

    fn cast<const D: usize, InType, OutType>(
        _tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + FromDataType<InType>,
    {
        unimplemented!()
    }

    fn cast_lossy<const D: usize, InType, OutType>(
        _tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + LossyFromDataType<InType>,
    {
        unimplemented!()
    }
}

impl ToBackEnd<ROCm> for CPU {
    fn to<const D: usize, T: DataType>(
        tensor: &Tensor<D, T, Self>,
        target_device: &ROCmDevice,
    ) -> Tensor<D, T, ROCm> {
        Tensor {
            storage: ROCmTensor { data: Vec::new() },
            device: *target_device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }
}
