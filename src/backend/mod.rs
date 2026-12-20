use crate::{
    backend::{
        device::Device,
        storage::Storage,
        tensor::{
            casting::Casting, conv::Conv, math_ops::MathOps, pad::Pad, pooling::Pooling,
            reshape::Reshape, reverse::Reverse, shuffle::Shuffle, stack::Stack,
            subtensor::SubTensor, upsample::Upsample,
        },
    },
    tensor::datatype::DataType,
};

pub mod cpu;
pub mod device;
pub mod nn;
pub mod rocm;
pub mod storage;
pub mod tensor;
pub mod to_backend;

pub trait Backend
where
    Self: Sized + Clone,
{
    type Storage<T>: Storage<T>
    where
        T: DataType;

    type Device: Device;
}

pub trait AllOpsBackend:
    Casting
    + Conv
    + MathOps
    + Pad
    + Reshape
    + Reverse
    + Shuffle
    + Stack
    + SubTensor
    + Upsample
    + Pooling
{
}
