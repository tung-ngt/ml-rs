use crate::{
    backend::{device::Device, storage::Storage},
    tensor::temp::datatype::DataType,
};

pub mod cpu;
pub mod device;
pub mod rocm;
pub mod storage;
pub mod tensor;
pub mod to_backend;

pub trait Backend
where
    Self: Sized,
{
    type Storage<T>: Storage<T>
    where
        T: DataType;

    type Device: Device;
}
