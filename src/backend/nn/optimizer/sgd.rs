use crate::{
    backend::Backend,
    tensor::{datatype::DataType, Tensor},
};

pub trait SGDBackend
where
    Self: Backend,
{
    fn step<const WEIGHT_D: usize, T>(
        weights: &mut Tensor<WEIGHT_D, T, Self>,
        grad: &Tensor<WEIGHT_D, T, Self>,
        l2_penalty: T,
        learning_rate: T,
    ) where
        T: DataType;
}
