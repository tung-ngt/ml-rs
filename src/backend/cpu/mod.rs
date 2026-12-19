use crate::{
    backend::{cpu::storage::CPUStorage, rocm::device::CPUDevice, Backend},
    tensor::temp::datatype::DataType,
};

pub mod device;
pub mod tensor;

pub mod storage;

pub struct CPU {}
impl Backend for CPU {
    type Storage<T>
        = CPUStorage<T>
    where
        T: DataType;

    type Device = CPUDevice;
}
