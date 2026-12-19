use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait Reverse
where
    Self: Backend,
{
    fn reverse<const D: usize, T>(
        tensor: &Tensor<D, T, Self>,
        reverse_dims: &[usize],
    ) -> Tensor<D, T, Self>
    where
        T: DataType;

    fn reverse_all<const D: usize, T>(tensor: &Tensor<D, T, Self>) -> Tensor<D, T, Self>
    where
        T: DataType;
}
