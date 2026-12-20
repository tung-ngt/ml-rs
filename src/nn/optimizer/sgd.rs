use crate::backend::nn::optimizer::sgd::SGDBackend;
use crate::nn::Optimizer;
use crate::tensor::datatype::{DataType, LossyFromDataType};
use crate::tensor::Tensor;

pub struct SGD {
    learning_rate: f32,
    l2_penalty: f32,
}

impl SGD {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            l2_penalty: 1e-7,
        }
    }

    pub fn with_l2_penalty(learning_rate: f32, l2_penalty: f32) -> Self {
        Self {
            learning_rate,
            l2_penalty,
        }
    }
}

impl<B> Optimizer<B> for SGD
where
    B: SGDBackend,
{
    fn step<const WEIGHT_D: usize, T>(
        &mut self,
        weights: &mut Tensor<WEIGHT_D, T, B>,
        grad: &Tensor<WEIGHT_D, T, B>,
    ) where
        T: DataType + LossyFromDataType<f32>,
    {
        B::step(
            weights,
            grad,
            T::lossy_from(self.l2_penalty),
            T::lossy_from(self.learning_rate),
        );
    }
}
