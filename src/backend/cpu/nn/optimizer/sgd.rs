use crate::{
    backend::{cpu::CPU, nn::optimizer::sgd::SGDBackend},
    tensor::{datatype::DataType, Tensor},
};

impl SGDBackend for CPU {
    fn step<const WEIGHT_D: usize, T>(
        weights: &mut Tensor<WEIGHT_D, T, Self>,
        grad: &Tensor<WEIGHT_D, T, Self>,
        l2_penalty: T,
        learning_rate: T,
    ) where
        T: DataType,
    {
        *weights = &weights.scale(T::ONE - l2_penalty) - &grad.scale(learning_rate);
    }
}
