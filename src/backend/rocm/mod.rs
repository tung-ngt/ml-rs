use crate::{
    backend::{cpu::device::ROCmDevice, rocm::storage::ROCmStorage, Backend},
    tensor::datatype::DataType,
};

pub mod device;
pub mod storage;
pub mod tensor;
pub mod to_backend;

#[derive(Clone)]
pub struct ROCm {}
impl Backend for ROCm {
    type Storage<T>
        = ROCmStorage<T>
    where
        T: DataType;

    type Device = ROCmDevice;
}
