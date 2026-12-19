use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait Conv
where
    Self: Backend,
{
    fn conv2d<T>(
        batch_images: &Tensor<4, T, Self>,
        kernels: &Tensor<4, T, Self>,
        strides: (usize, usize),
    ) -> Tensor<4, T, Self>
    where
        T: DataType;
}
