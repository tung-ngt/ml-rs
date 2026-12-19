use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait ToBackEnd<TargetBackend>
where
    TargetBackend: Backend,
    Self: Backend,
{
    fn to<const D: usize, T: DataType>(
        tensor: &Tensor<D, T, Self>,
        target_device: &TargetBackend::Device,
    ) -> Tensor<D, T, TargetBackend>;
}
