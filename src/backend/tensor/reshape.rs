use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait Reshape
where
    Self: Backend,
{
    fn flatten<const IN_D: usize, const OUT_D: usize, T>(
        tensor: &Tensor<IN_D, T, Self>,
        start: Option<usize>,
        stop: Option<usize>,
    ) -> Tensor<OUT_D, T, Self>
    where
        T: DataType;

    fn reshape<const IN_D: usize, const OUT_D: usize, T>(
        tensor: &Tensor<IN_D, T, Self>,
        new_shape: &[usize; OUT_D],
    ) -> Tensor<OUT_D, T, Self>
    where
        T: DataType;
}
