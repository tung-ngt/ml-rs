use crate::{
    backend::Backend,
    tensor::temp::{datatype::DataType, Tensor},
};

pub trait Shuffle
where
    Self: Backend,
{
    fn shuffle_batch<const D: usize, T>(
        batch: &Tensor<D, T, Self>,
        shuffled_index: &[usize],
    ) -> Tensor<D, T, Self>
    where
        T: DataType;
}
