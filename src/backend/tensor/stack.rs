use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait Stack
where
    Self: Backend,
{
    fn stack<const IN_D: usize, const OUT_D: usize, T>(
        tensors: &[Tensor<IN_D, T, Self>],
    ) -> Tensor<OUT_D, T, Self>
    where
        T: DataType;
}
