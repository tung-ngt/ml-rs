use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait Pooling
where
    Self: Backend,
{
    fn max_pool2d<T>(
        batch_inputs: &Tensor<4, T, Self>,
        kernel_size: (usize, usize),
        strides: (usize, usize),
        dilations: (usize, usize),
    ) -> (Tensor<4, T, Self>, Tensor<4, usize, Self>)
    where
        T: DataType;
}
