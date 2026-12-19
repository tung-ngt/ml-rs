use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait Upsample
where
    Self: Backend,
{
    #![allow(non_snake_case)]
    fn dilate2d<T>(
        batch_inputs: &Tensor<4, T, Self>,
        dilations: (usize, usize),
    ) -> Tensor<4, T, Self>
    where
        T: DataType;
}
