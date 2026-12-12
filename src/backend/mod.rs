use crate::{
    backend::{device::Device, device_tensor::DeviceTensor},
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType},
        Tensor,
    },
};

pub mod cpu;
pub mod device;
pub mod device_tensor;
pub mod rocm;
pub mod to_backend;

pub trait Backend
where
    Self: Sized,
{
    type DeviceTensor<T>: DeviceTensor<T>
    where
        T: DataType;

    type Device: Device;

    fn add<const D: usize, T>(a_tensor: &Tensor<D, T, Self>, b_tensor: &Tensor<D, T, Self>)
    where
        T: DataType;

    fn cast<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType,
        OutType: FromDataType<InType>;

    fn cast_lossy<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType,
        OutType: LossyFromDataType<InType>;
}
