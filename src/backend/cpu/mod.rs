use crate::{
    backend::{cpu::storage::CPUStorage, rocm::device::CPUDevice, Backend},
    tensor::datatype::DataType,
};

pub mod device;
pub mod nn;
pub mod storage;
pub mod tensor;

#[derive(Clone, Default)]
pub struct CPU;
impl Backend for CPU {
    type Storage<T>
        = CPUStorage<T>
    where
        T: DataType;

    type Device = CPUDevice;
}
