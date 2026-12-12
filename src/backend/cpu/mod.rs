use crate::{
    backend::{cpu::tensor::CPUTensor, rocm::device::CPUDevice, Backend},
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType},
        Tensor,
    },
};

pub mod device;
pub mod tensor;

pub struct CPU {}
impl Backend for CPU {
    type DeviceTensor<T>
        = CPUTensor<T>
    where
        T: DataType;

    type Device = CPUDevice;

    fn add<const D: usize, T>(
        _a_tensor: &Tensor<D, T, Self>,
        _b_tensor: &Tensor<D, T, Self>,
    ) -> Tensor<D, T, Self>
    where
        T: DataType,
    {
        unimplemented!()
    }

    fn cast<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + FromDataType<InType>,
    {
        let data = tensor
            .storage
            .data
            .iter()
            .copied()
            .map(FromDataType::from)
            .collect();

        Tensor {
            storage: CPUTensor { data },
            device: tensor.device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }

    fn cast_lossy<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + LossyFromDataType<InType>,
    {
        let data = tensor
            .storage
            .data
            .iter()
            .copied()
            .map(LossyFromDataType::lossy_from)
            .collect();

        Tensor {
            storage: CPUTensor { data },
            device: tensor.device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }
}
